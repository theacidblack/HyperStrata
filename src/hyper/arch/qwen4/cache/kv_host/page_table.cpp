// src/hyper/arch/qwen4/cache/kv_host/page_table.cpp - the host KV tier's residency bookkeeping.
//
// Pure logic: no device, no copy, no allocation after the constructor.  The per-block table is a
// dense array indexed by block id (ids in [0, max_blocks)); the slot pool is a small array of Slot
// records.  BlockState.slot is the only block -> slot link, kept in step with Slot.block so the two
// never disagree.  Res is the authority for where a block's bytes live; a slot is the VRAM detail.
#include "page_table.hpp"

#include <cstddef>

namespace hyper {
namespace kv_host {

PageTable::PageTable(int slots, int max_blocks)
    : slots_(slots < 1 ? 1 : slots),
      max_blocks_(max_blocks < 1 ? 1 : max_blocks),
      occupied_(0),
      block_(static_cast<std::size_t>(max_blocks < 1 ? 1 : max_blocks)),
      slot_(static_cast<std::size_t>(slots < 1 ? 1 : slots)),
      in_use_(static_cast<std::size_t>(slots < 1 ? 1 : slots), 0),
      hits_(0),
      host_hits_(0),
      cold_hits_(0),
      misses_(0),
      evictions_(0),
      overflow_(0),
      began_epoch_(0),
      begun_(false) {}

void PageTable::reset() {
    for (int b = 0; b < max_blocks_; ++b) block_[b] = BlockState{};
    for (int s = 0; s < slots_; ++s) {
        slot_[s] = Slot{};
        in_use_[s] = 0;
    }
    occupied_ = 0;
    hits_ = host_hits_ = cold_hits_ = misses_ = 0;
    evictions_ = overflow_ = 0;
    began_epoch_ = 0;
    begun_ = false;
}

int PageTable::begin_call(const int* blocks, int n, unsigned long long epoch) {
    if (begun_ && began_epoch_ == epoch) return hits_;  // idempotent: the call was already scored
    begun_ = true;
    began_epoch_ = epoch;
    hits_ = host_hits_ = cold_hits_ = misses_ = 0;
    evictions_ = overflow_ = 0;
    for (int s = 0; s < slots_; ++s) in_use_[s] = 0;

    if (!blocks || n <= 0) return 0;

    for (int k = 0; k < n; ++k) {
        const int block = blocks[k];

        bool duplicate = false;
        for (int j = 0; j < k; ++j) {
            if (blocks[j] == block) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;

        if (block < 0 || block >= max_blocks_) {
            ++misses_;  // an id outside the table cannot be resident
            continue;
        }

        BlockState& st = block_[block];
        st.epoch = epoch;
        ++st.visits;

        // Each distinct in-range block lands in exactly one bucket, so the sum equals the selection.
        // A VRAM hit needs both the authority (Res::Vram) and a live slot; Ram/Nvme are host tiers
        // and are never a VRAM hit.  Res::Vram with no slot is a contradiction the API cannot
        // produce; it is treated as a miss rather than silently recounted.
        if (st.slot >= 0) slot_[st.slot].ref = true;  // it holds a slot: keep it warm

        if (st.res == Res::Vram && st.slot >= 0) {
            ++hits_;
        } else if (st.res == Res::Ram) {
            ++host_hits_;
        } else if (st.res == Res::Nvme) {
            ++cold_hits_;
        } else {
            ++misses_;
        }
    }
    return hits_;
}

int PageTable::claim(int block, unsigned long long epoch) {
    if (block < 0 || block >= max_blocks_) {
        ++overflow_;  // refused: never a wrong answer
        return -1;
    }

    BlockState& st = block_[block];
    if (st.slot >= 0) {  // already holds a slot; refresh and pin, no eviction
        st.epoch = epoch;
        slot_[st.slot].epoch = epoch;
        slot_[st.slot].ref = true;
        in_use_[st.slot] = 1;
        return st.slot;
    }

    for (int i = 0; i < slots_; ++i) {
        if (slot_[i].block < 0) {
            slot_[i].block = block;
            slot_[i].epoch = epoch;
            slot_[i].ref = true;
            in_use_[i] = 1;
            st.slot = i;
            st.epoch = epoch;
            ++occupied_;
            return i;  // Res is unchanged: the caller copies, then sets Res::Vram
        }
    }

    const int v = victim();
    if (v < 0) {
        ++overflow_;
        return -1;
    }

    // Evict the victim's block: it loses its VRAM copy.  A Vram block falls back to Ram (its host
    // bytes still exist); a block already at Ram/Nvme keeps that tier.
    const int old = slot_[v].block;
    if (old >= 0 && old < max_blocks_) {
        BlockState& ost = block_[old];
        ost.slot = -1;
        if (ost.res == Res::Vram) ost.res = Res::Ram;
    }
    ++evictions_;

    slot_[v].block = block;
    slot_[v].epoch = epoch;
    slot_[v].ref = true;
    in_use_[v] = 1;
    st.slot = v;
    st.epoch = epoch;
    return v;  // Res is unchanged: the caller copies, then sets Res::Vram
}

void PageTable::mark_in_use(int block) {
    if (block < 0 || block >= max_blocks_) return;
    const int s = block_[block].slot;
    if (s < 0) return;
    in_use_[s] = 1;
    slot_[s].ref = true;
}

void PageTable::end_call() {
    // The CLOCK sweep.  A slot used this call had its reference bit set; the sweep clears it, which
    // is the second chance: the block stays resident through this sweep and becomes evictable for a
    // later claim.  A slot whose bit was already clear simply stays evictable.  Nothing is evicted
    // here; the next claim that finds no free slot and no protected victim spends the oldest one.
    for (int s = 0; s < slots_; ++s) {
        slot_[s].ref = false;
        in_use_[s] = 0;
    }
    // The idempotency window closes with the call: the next begin_call scores afresh.
    begun_ = false;
}

Res PageTable::residence(int block) const {
    if (block < 0 || block >= max_blocks_) return Res::Missing;
    return block_[block].res;
}

void PageTable::set_residence(int block, Res r) {
    if (block < 0 || block >= max_blocks_) return;  // out of range: no-op, never an out-of-bounds write
    BlockState& st = block_[block];
    // A block demoted off VRAM cannot keep a slot; free it so the two views stay in step.
    if (r != Res::Vram && st.slot >= 0) {
        const int s = st.slot;
        slot_[s] = Slot{};
        in_use_[s] = 0;
        st.slot = -1;
        if (occupied_ > 0) --occupied_;
    }
    st.res = r;
}

bool PageTable::resident(int block) const {
    return block >= 0 && block < max_blocks_ && block_[block].slot >= 0;
}

int PageTable::slot_of(int block) const {
    if (block < 0 || block >= max_blocks_) return -1;
    return block_[block].slot;
}

int PageTable::block_at(int slot) const {
    if (slot < 0 || slot >= slots_) return -1;
    return slot_[slot].block;
}

int PageTable::hits() const { return hits_; }
int PageTable::host_hits() const { return host_hits_; }
int PageTable::cold_hits() const { return cold_hits_; }
int PageTable::misses() const { return misses_; }
int PageTable::evictions() const { return evictions_; }
int PageTable::overflow() const { return overflow_; }
int PageTable::slots() const { return slots_; }
int PageTable::max_blocks() const { return max_blocks_; }
int PageTable::occupied() const { return occupied_; }

int PageTable::victim() const {
    int best = -1;
    unsigned long long best_epoch = 0;
    for (int s = 0; s < slots_; ++s) {
        if (slot_[s].block < 0) continue;
        if (in_use_[s]) continue;     // pinned this call
        if (slot_[s].ref) continue;   // touched this call, never a victim
        if (best < 0 || slot_[s].epoch < best_epoch) {
            best = s;
            best_epoch = slot_[s].epoch;
        }
    }
    return best;
}

}  // namespace kv_host
}  // namespace hyper
