// src/hyper/arch/qwen4/experts/stage_ring.hpp - the prompt's expert staging ring.
//
// WHAT THIS REPLACES.  The read stages each layer's uncached experts into one buffer, then the host joins
// the copy before the layer runs (Engine::stage_read_next()).  On WDDM a pageable copy blocks the calling
// thread, so that join is the prompt's serialised PCIe.  This ring copies from pinned memory on a stream
// that is not the compute stream, and the consumer enqueues a wait on the slot's copy-done event instead:
// a late arrival costs one stream wait on the card, never a host stall.
//
// THE RING.  STAGE slots (kStageRingSlots).  Group g is copied into slot g % STAGE, and the copy for the
// group `kStageRingLookahead` ahead is issued while group g is consumed.  A slot is reused only after the
// group that held it was consumed, and the copy stream waits on that slot's free event before the DMA, so
// the invariant that proves no deadlock is: lookahead < STAGE, therefore the group that occupied slot s
// (g - STAGE) was consumed before the group that issues the reuse (g - lookahead), and consume() recorded
// the slot's free event first.  Slot k's event is always signalled before slot k is reused.
//
// NO HOST SYNC.  Nothing here synchronises the host.  StageRingGpu has no blocking call; host_sync() exists
// only so a fake can count one and fail if a caller ever adds it.  A group that has not landed when its
// consumer reaches it is waited for on the compute stream (compute_wait), which is the GPU wait this file
// exists to make the only wait.
//
// PIN FIRST.  An unpinned source is copied into the slot's pinned buffer before the DMA; the DMA therefore
// never runs from pageable memory.  The pin step is the one host memcpy the ring allows, and it is the copy
// the path already paid, moved off the critical path.
//
// Host only: no CUDA header, no device type, no global state.  Engine::stage_ring_group() (stage.cpp) is the
// CUDA backend this is wired to; the host test drives a fake one.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hyper {

/// STAGE: the pinned slots the prompt's expert copies rotate through.  Three lets two copies be in flight
/// while the third is being consumed.
inline constexpr int kStageRingSlots = 3;
/// How many groups ahead the copy is issued.  Must stay below kStageRingSlots: that is the no-deadlock
/// invariant stated above, and the static_assert below refuses a ring that would need the slot it is
/// about to fill.
inline constexpr int kStageRingLookahead = 2;
static_assert(kStageRingLookahead > 0, "the ring's whole point is a copy ahead of the consumer");
static_assert(kStageRingLookahead < kStageRingSlots,
              "a lookahead at or past STAGE would reuse the slot the consumer has not released yet");

/// HYPER_QWEN4_STAGE_RING=1 arms the ring.  Unset or 0 is the old path, byte for byte.  Read on each call so
/// a host test can move the arm without a second process; one getenv a group is far below one DMA.
inline bool stage_ring_arm_enabled() {
    const char* v = std::getenv("HYPER_QWEN4_STAGE_RING");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

/// One piece of a group's staged layout: `bytes` bytes landing at `dst_offset` inside the slot.  The consumer
/// reads a group at `base + j*step` and its downs at `base + down_at + j*d_bytes`, so a group is a list of these,
/// one a tensor run of one expert, plus one zero fill for the tail after the downs.  `pinned` is true when `src`
/// is already page-locked (the DMA reads it directly); false gathers it through the slot's pinned buffer first,
/// which is also the only way to land bytes the mapping cannot be trusted for.  A `src` of nullptr zero-fills.
struct StageRingPiece {
    std::size_t dst_offset = 0;
    const void* src = nullptr;
    std::size_t bytes = 0;
    bool pinned = false;
};

/// One group's expert bytes.  Either one contiguous copy from `src` (`pieces` null), or the group's piece list
/// in `pieces[0 .. count-1]`.  `dst_base` and `slice` bind the group to memory the engine already owns - the
/// staging slice the layer reads - instead of the ring's own slot; the copy stream then waits that slice's free
/// event (`slice`) and the consumer records it, so the ring needs no free event of its own.  Both are unset for
/// the private-slot path.
struct StageRingCopy {
    const void* src = nullptr;
    std::size_t bytes = 0;
    bool pinned = false;
    const StageRingPiece* pieces = nullptr;
    int count = 0;
    void* dst_base = nullptr;
    int slice = -1;
};

/// The GPU actions the ring asks for, one method per enqueue.  None of them blocks the host.  The CUDA
/// backend is CudaStageRing in stage.cpp; the host test supplies a fake that records every call.
class StageRingGpu {
public:
    virtual ~StageRingGpu() = default;
    /// Copy stream: wait until the slot's previous consumer released it (its free event).
    virtual void copy_wait_free(int slot) = 0;
    /// Copy stream: copy `pinned` bytes into the slot's device base.
    virtual void copy_dma(int slot, const void* pinned, std::size_t bytes) = 0;
    /// Copy stream: copy `bytes` into the slot's device base at `offset`.  A backend that keeps one contiguous
    /// slot forward this to copy_dma() and is correct only for offset 0; the CUDA backend lands the offset.
    virtual void copy_dma_at(int slot, std::size_t offset, const void* pinned, std::size_t bytes) {
        (void) slot;
        (void) offset;
        copy_dma(slot, pinned, bytes);
    }
    /// Copy stream: the memory this slot's next group lands in, and the engine slice whose free event it waits
    /// (-1: the ring's own slot and its own free event).  Called by the ring before copy_wait_free().
    virtual void copy_bind(int slot, void* dst_base, int slice) {
        (void) slot;
        (void) dst_base;
        (void) slice;
    }
    /// Copy stream: record the slot's copy-done event.
    virtual void copy_done(int slot) = 0;
    /// Compute stream: wait until the slot's copy-done event is signalled.  This is the only wait a late
    /// group pays, and it is on the card.
    virtual void compute_wait(int slot) = 0;
    /// Compute stream: record the slot's free event, after the consumer has read it.
    virtual void compute_release(int slot) = 0;
    /// Never called by the ring.  A fake counts it so a host sync added later fails the test.
    virtual void host_sync() = 0;
};

/// Counters a test or a log can read.  host_syncs stays 0 through every path.
struct StageRingCounters {
    long long issued = 0;
    long long consumed = 0;
    long long bounced = 0;
    long long dma = 0;
    long long pieces = 0;         ///< piece DMAs issued, one a tensor run of one expert
    long long host_syncs = 0;
    long long early_reuse = 0;   ///< a slot was asked for while its previous group was not released
    long long missing = 0;       ///< the consumer reached a group that was never issued
};

class StageRing {
public:
    /// Bind the ring to a backend and its pinned buffers.  `pinned[s]` is slot s's page-locked buffer of at
    /// least `slot_bytes`.  Clears the ring but touches no GPU work.
    void reset(StageRingGpu* gpu, std::uint8_t* const* pinned, std::size_t slot_bytes) {
        gpu_ = gpu;
        pinned_ = pinned;
        slot_bytes_ = slot_bytes;
        groups_ = 0;
        begun_ = false;
        counters_ = {};
        for (int s = 0; s < kStageRingSlots; ++s) {
            group_[s] = -1;
            released_[s] = true;   // nothing has been copied into the slot yet
        }
    }

    /// Start a chunk of `groups` groups.  Issues nothing; prologue() or issue() does.
    void start(int groups) {
        groups_ = groups < 0 ? 0 : groups;
        for (int s = 0; s < kStageRingSlots; ++s) {
            group_[s] = -1;
            released_[s] = true;
        }
        begun_ = true;
    }

    /// Which slot group g uses, and which group a consumer of g must issue next.
    static int slot_of(int group) { return group % kStageRingSlots; }
    static int issue_target(int group) { return group + kStageRingLookahead; }
    static int prologue_count(int groups) { return std::min(kStageRingLookahead, groups); }

    /// Issue the groups that must be in flight before the first consume: 0 .. prologue_count(groups) - 1.
    /// `copies` is the whole chunk's array, indexed by group.
    void prologue(int groups, const StageRingCopy* copies) {
        const int n = prologue_count(groups);
        for (int g = 0; g < n; ++g) issue(g, copies[g]);
    }

    /// Issue group g's copy into slot g % STAGE.  A slot still holding an unreleased group is refused and
    /// counted: the ring never overwrites bytes a consumer has not released.  Returns true when the copy was
    /// enqueued.  A group with `pieces` set lands each piece at its offset; one without is a one-piece list.
    bool issue(int group, const StageRingCopy& copy) {
        if (!begun_ || group < 0 || group >= groups_ || gpu_ == nullptr || pinned_ == nullptr) return false;
        if (copy.pieces != nullptr) {
            if (copy.count < 0) return false;
            return issue_pieces(group, copy);
        }
        const StageRingPiece one{0, copy.src, copy.bytes, copy.pinned};
        StageRingCopy wrapped;
        wrapped.pieces = &one;
        wrapped.count = 1;
        wrapped.dst_base = copy.dst_base;
        wrapped.slice = copy.slice;
        return issue_pieces(group, wrapped);
    }

    /// Issue a group whose layout is a list: every piece lands at its own offset inside the slot, and every
    /// unpinned piece is gathered through the slot's pinned buffer at that offset before the DMA, so no DMA
    /// ever reads pageable memory.  One copy-done event per group, after the last piece.
    bool issue_pieces(int group, const StageRingCopy& copy) {
        if (!begun_ || group < 0 || group >= groups_ || gpu_ == nullptr || pinned_ == nullptr) return false;
        if (copy.pieces == nullptr || copy.count <= 0) return false;
        for (int i = 0; i < copy.count; ++i) {
            const StageRingPiece& p = copy.pieces[i];
            if (p.bytes == 0 || p.dst_offset > slot_bytes_ || p.bytes > slot_bytes_ - p.dst_offset) return false;
        }
        const int s = slot_of(group);
        if (group_[s] == group) return false;   // already there
        if (group_[s] >= 0 && !released_[s]) {
            ++counters_.early_reuse;
            return false;
        }
        // A bound group lands in the engine's slice, so the copy is ordered by that slice's free event even on
        // the slot's first use: the slice may still hold an earlier layer the card has not finished reading.
        // The bind comes first, so the wait below is the event of the slice this group lands in.
        gpu_->copy_bind(s, copy.dst_base, copy.slice);
        if (group_[s] >= 0 || copy.dst_base != nullptr) gpu_->copy_wait_free(s);
        for (int i = 0; i < copy.count; ++i) {
            const StageRingPiece& p = copy.pieces[i];
            const void* from = p.src;
            if (!p.pinned) {
                uint8_t* at = pinned_[s] + p.dst_offset;
                if (p.src != nullptr) std::memcpy(at, p.src, p.bytes);
                else std::memset(at, 0, p.bytes);   // the tail after the downs
                from = at;
                ++counters_.bounced;
            }
            gpu_->copy_dma_at(s, p.dst_offset, from, p.bytes);
            ++counters_.pieces;
        }
        gpu_->copy_done(s);
        ++counters_.dma;
        ++counters_.issued;
        group_[s] = group;
        released_[s] = false;
        return true;
    }

    /// The consumer is about to read group g.  Wait the compute stream on that slot's copy-done event (the
    /// only wait a late group pays), then record the slot free.  Returns the slot, or -1 when g was never
    /// issued.  Never synchronises the host.
    int consume(int group) {
        if (!begun_ || group < 0 || group >= groups_ || gpu_ == nullptr) return -1;
        const int s = slot_of(group);
        if (group_[s] != group) {
            ++counters_.missing;
            return -1;
        }
        if (!released_[s]) {
            gpu_->compute_wait(s);
            gpu_->compute_release(s);
            released_[s] = true;
            ++counters_.consumed;
        }
        return s;
    }

    bool begun() const { return begun_; }
    int groups() const { return groups_; }
    int slot_group(int slot) const {
        return slot >= 0 && slot < kStageRingSlots ? group_[slot] : -1;
    }
    bool slot_released(int slot) const {
        return slot >= 0 && slot < kStageRingSlots ? released_[slot] : true;
    }
    const StageRingCounters& counters() const { return counters_; }

    /// The state a host test can assert: every slot holds a group inside the chunk, a held group is not
    /// released, and no two slots hold the same group.
    bool valid() const {
        for (int i = 0; i < kStageRingSlots; ++i) {
            if (group_[i] < 0) continue;
            if (group_[i] >= groups_) return false;
            for (int j = i + 1; j < kStageRingSlots; ++j)
                if (group_[j] == group_[i]) return false;
        }
        return true;
    }

private:
    StageRingGpu* gpu_ = nullptr;
    std::uint8_t* const* pinned_ = nullptr;
    std::size_t slot_bytes_ = 0;
    int groups_ = 0;
    bool begun_ = false;
    int group_[kStageRingSlots] = {-1, -1, -1};
    bool released_[kStageRingSlots] = {true, true, true};
    StageRingCounters counters_{};
};

}  // namespace hyper
