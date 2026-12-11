// src/hyper/arch/qwen35/cache/kv_host/page_table.cpp - the host KV tier's residency bookkeeping.
// Native copy of qwen4's page_table.cpp plus claim_ring (Qwen3.6's ring, blueprint §6).
//
// Pure logic: no device, no copy, no allocation after the constructor.  The per-block table is a
// dense array indexed by block id (ids in [0, max_blocks)); the slot pool is a small array of Slot
// records.  BlockState.slot is the only block -> slot link, kept in step with Slot.block so the two
// never disagree.  Res is the authority for where a block's bytes live; a slot is the VRAM detail.
#include "page_table.hpp"

#include <algorithm>
#include <cstddef>

namespace hyper {
namespace kv_host {

PageTable::PageTable(int slots, int max_blocks, int seqs)
    : slots_(slots < 1 ? 1 : slots),
      max_blocks_(max_blocks < 1 ? 1 : max_blocks),
      seqs_(seqs < 1 ? 1 : seqs),
      occupied_(0),
      block_(static_cast<std::size_t>(max_blocks < 1 ? 1 : max_blocks) *
             static_cast<std::size_t>(seqs < 1 ? 1 : seqs)),
      slot_(static_cast<std::size_t>(slots < 1 ? 1 : slots)),
      in_use_(static_cast<std::size_t>(slots < 1 ? 1 : slots), 0),
      pin_(static_cast<std::size_t>(slots < 1 ? 1 : slots), 0u),
      seen_(static_cast<std::size_t>(max_blocks < 1 ? 1 : max_blocks) *
                static_cast<std::size_t>(seqs < 1 ? 1 : seqs),
            0u),
      tick_(0),
      hits_(0),
      host_hits_(0),
      cold_hits_(0),
      misses_(0),
      evictions_(0),
      overflow_(0),
      began_epoch_(0),
      begun_(false) {}

void PageTable::reset() {
    for (std::size_t b = 0; b < block_.size(); ++b) block_[b] = BlockState{};
    for (int s = 0; s < slots_; ++s) {
        slot_[s] = Slot{};
        in_use_[s] = 0;
        pin_[s] = 0;
    }
    std::fill(seen_.begin(), seen_.end(), 0u);
    tick_ = 0;
    occupied_ = 0;
    hits_ = host_hits_ = cold_hits_ = misses_ = 0;
    evictions_ = overflow_ = 0;
    began_epoch_ = 0;
    begun_ = false;
}

int PageTable::begin_call(const int* blocks, int n, unsigned long long epoch, int seq) {
    if (begun_ && began_epoch_ == epoch) return hits_;  // idempotent: the call was already scored
    begun_ = true;
    began_epoch_ = epoch;
    hits_ = host_hits_ = cold_hits_ = misses_ = 0;
    evictions_ = overflow_ = 0;
    for (int s = 0; s < slots_; ++s) in_use_[s] = 0;

    if (!blocks || n <= 0) return 0;

    // A sequence outside the table cannot be resident: every block is a miss, never an out-of-bounds
    // write.  This is a refused shape, not a normal path, so it keeps the plain duplicate rule.
    const bool seq_ok = seq >= 0 && seq < seqs_;
    if (!seq_ok) {
        for (int k = 0; k < n; ++k) {
            bool duplicate = false;
            for (int j = 0; j < k; ++j) {
                if (blocks[j] == blocks[k]) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) ++misses_;
        }
        return hits_;
    }

    new_pass();  // this selection's duplicate pass; resolve() takes another pass of its own
    for (int k = 0; k < n; ++k) {
        const int block = blocks[k];

        // An id outside the table is not stamped (seen_ indexes in-range ids only).  It cannot be
        // resident, so it is counted once and its duplicate rule stays the linear check it always
        // had; a QSA selection never produces one.
        if (block < 0 || block >= max_blocks_) {
            bool duplicate = false;
            for (int j = 0; j < k; ++j) {
                if (blocks[j] == block) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            ++misses_;
            continue;
        }
        if (!first_seen(block, seq)) continue;

        BlockState& st = block_[at(block, seq)];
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

int PageTable::claim(int block, unsigned long long epoch, int seq) {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) {
        ++overflow_;  // refused: never a wrong answer
        return -1;
    }

    BlockState& st = block_[at(block, seq)];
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
            slot_[i].seq = seq;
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
    // bytes still exist); a block already at Ram/Nvme keeps that tier.  The victim's state is the row
    // of its own (sequence, block), so a slot handed over from sequence t to sequence s demotes t's
    // block, never s's.
    const int old = slot_[v].block;
    const int old_seq = slot_[v].seq;
    if (old >= 0 && old < max_blocks_ && old_seq >= 0 && old_seq < seqs_) {
        BlockState& ost = block_[at(old, old_seq)];
        ost.slot = -1;
        if (ost.res == Res::Vram) ost.res = Res::Ram;
    }
    ++evictions_;

    slot_[v].block = block;
    slot_[v].seq = seq;
    slot_[v].epoch = epoch;
    slot_[v].ref = true;
    in_use_[v] = 1;
    st.slot = v;
    st.epoch = epoch;
    return v;  // Res is unchanged: the caller copies, then sets Res::Vram
}

int PageTable::claim_ring(int block, int want, unsigned long long epoch, int seq) {
    if (block < 0 || block >= max_blocks_ || want < 0 || want >= slots_ || seq < 0 || seq >= seqs_) {
        ++overflow_;  // refused: never a wrong answer
        return -1;
    }
    BlockState& st = block_[at(block, seq)];
    if (st.slot == want) {
        st.epoch = epoch;
        slot_[want].epoch = epoch;
        slot_[want].ref = true;
        in_use_[want] = 1;
        return want;
    }
    if (st.slot >= 0) {  // holds a different slot: free it first (the ring owns one slot a block)
        slot_[st.slot] = Slot{};
        in_use_[st.slot] = 0;
        st.slot = -1;
        if (occupied_ > 0) --occupied_;
    }
    if (in_use_[want] || pin_[want] != 0) {
        ++overflow_;  // the ring slot is protected this call: refuse, never steal it
        return -1;
    }
    const int old = slot_[want].block;
    const int old_seq = slot_[want].seq;
    if (old >= 0) {
        if (old >= max_blocks_ || old_seq < 0 || old_seq >= seqs_) {
            ++overflow_;
            return -1;
        }
        BlockState& ost = block_[at(old, old_seq)];
        ost.slot = -1;
        if (ost.res == Res::Vram) ost.res = Res::Ram;  // its host bytes still exist
        ++evictions_;
    } else {
        ++occupied_;
    }
    slot_[want].block = block;
    slot_[want].seq = seq;
    slot_[want].epoch = epoch;
    slot_[want].ref = true;
    in_use_[want] = 1;
    st.slot = want;
    st.epoch = epoch;
    return want;  // Res unchanged: the caller copies, then set_residence(Vram)
}

int PageTable::place_ring(int block, int want, unsigned long long epoch, int seq) {
    const int got = claim_ring(block, want, epoch, seq);
    if (got == want) block_[at(block, seq)].res = Res::Vram;  // written here: resident now
    return got;
}

void PageTable::mark_in_use(int block, int seq) {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) return;
    const int s = block_[at(block, seq)].slot;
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

int PageTable::pin(int block, int seq) {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) return -1;
    const int s = block_[at(block, seq)].slot;
    if (s < 0 || s >= slots_) return -1;
    ++pin_[s];
    // A held slot is also a used slot: it keeps its reference bit so the CLOCK sweep cannot make it
    // a candidate in the same call either.  Pinning without this would let the sweep clear the bit and
    // the next begin_call's claim pick it the moment the pin is released.
    slot_[s].ref = true;
    return s;
}

void PageTable::unpin(int block, int seq) {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) return;
    const int s = block_[at(block, seq)].slot;
    if (s < 0 || s >= slots_) return;
    if (pin_[s] > 0) --pin_[s];
}

int PageTable::pinned(int slot) const {
    if (slot < 0 || slot >= slots_) return 0;
    return static_cast<int>(pin_[slot]);
}

void PageTable::new_pass() {
    if (++tick_ == 0) {
        std::fill(seen_.begin(), seen_.end(), 0u);
        ++tick_;
    }
}

bool PageTable::first_seen(int block, int seq) {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) return false;
    unsigned int& mark = seen_[at(block, seq)];
    if (mark == tick_) return false;
    mark = tick_;
    return true;
}

Res PageTable::residence(int block, int seq) const {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) return Res::Missing;
    return block_[at(block, seq)].res;
}

void PageTable::set_residence(int block, Res r, int seq) {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_)
        return;  // out of range: no-op, never an out-of-bounds write
    BlockState& st = block_[at(block, seq)];
    // A block demoted off VRAM cannot keep a slot; free it so the two views stay in step.
    if (r != Res::Vram && st.slot >= 0) {
        // A pinned slot is a hold the caller has not released (K1 slice 2).  An explicit demotion may
        // not free it under the reader: leave the residency as it was and let the caller release first.
        if (pin_[st.slot] > 0) return;
        const int s = st.slot;
        slot_[s] = Slot{};
        in_use_[s] = 0;
        st.slot = -1;
        if (occupied_ > 0) --occupied_;
    }
    st.res = r;
}

bool PageTable::resident(int block, int seq) const {
    return block >= 0 && block < max_blocks_ && seq >= 0 && seq < seqs_ &&
           block_[at(block, seq)].slot >= 0;
}

int PageTable::slot_of(int block, int seq) const {
    if (block < 0 || block >= max_blocks_ || seq < 0 || seq >= seqs_) return -1;
    return block_[at(block, seq)].slot;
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
int PageTable::seqs() const { return seqs_; }
int PageTable::occupied() const { return occupied_; }

// Global oldest (epoch, slot): not partitioned by sequence, so a hot sequence can evict a cold one's
// blocks.  Named, not changed: per-sequence fairness needs a slab quota per sequence (page_table.hpp).
int PageTable::victim() const {
    int best = -1;
    unsigned long long best_epoch = 0;
    for (int s = 0; s < slots_; ++s) {
        if (slot_[s].block < 0) continue;
        if (in_use_[s]) continue;     // pinned this call
        if (pin_[s] != 0) continue;   // held across the call by resolve()'s pin (K1 slice 2)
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
