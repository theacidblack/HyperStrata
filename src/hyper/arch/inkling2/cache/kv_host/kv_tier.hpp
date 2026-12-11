// src/hyper/arch/inkling2/cache/kv_host/kv_tier.hpp - Inkling2's host KV tier conductor (3-tier
// blueprint docs/kv-cache-3tier-blueprint-2026-12-11.md; Strata BasinKV reverse-engineered, Qwen4's
// host tier copied and tailored - never shared code).
//
// Inkling2's attention is DENSE over every position a full slot holds (no selection), so the
// tier runs as Strata's RING mode: block b maps to slab slot b % slots_per_layer always, and a
// chunked decode attend streams chunk after chunk through the slab, gathering each block from the
// authoritative host arena. The page table still says where every block lives (Res + CLOCK), but
// the ring makes the victim choice deterministic and the gather a plain window copy.
//
// GEOMETRY LAW: `layers` here is SLOTS, not physical layers - the 8 full-attention slots
// (slot_of, inkling2.hpp). A per-layer copy would index 24 layers and halve the cache; the
// looped core runs 48 applications over 24 layers, and a slot's KV is its own.
//
// Geometry: kBlockRows = 1024 positions (fdec's split size), block = pos / 1024. One slot holds
// one block of every used plane. Planes: q4_0 = 4 (kq, ks, vq, vs), q8_0 = 4 (kc, ks, vc, vs),
// fp16 = 2 (keys, vals) - plane_block[p] is one block of plane p, sized from the format's row
// bytes at open().
//
// Laws (blueprint §5-7): append writes the host arena ALWAYS (authoritative) and the slab only
// if the block is ring-resident; nothing anywhere invalidates. Overflow (a chunk wider than the
// slab) is refused by name at open(), never answered wrongly. Host-only bookkeeping: no CUDA in
// this class; the engine owns every device byte and copy.
#ifndef KV_HOST_KV_TIER_HPP
#define KV_HOST_KV_TIER_HPP

#include "arena.hpp"
#include "page_table.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hyper {
namespace kv_host {

/// One block is this many positions: the 1,024-row chunk a chunked decode attend consumes whole, so one slab slot is exactly one
/// split.
inline constexpr int kBlockRows = 1024;

/// HYPER_INKLING2_KV_TIER: 1 arms the 3-tier KV (slab + host arena). Unset/empty/0 keeps today's
/// VRAM-resident cache byte for byte. Read once per process.
inline bool kv_tier_armed();

struct Config {
    int max_blocks = 0;        ///< ceil(max_context / kBlockRows)
    size_t plane_block[4] = {};///< bytes of one block (kBlockRows rows) per plane
    int layers = 0;            ///< independent (arena set, page table) pairs
    int slots_per_layer = 0;   ///< VRAM slab slots per layer (the ring size)
    int max_rows = 0;          ///< positions the arena covers
    int planes = 4;            ///< 4 for q4_0/q8_0, 2 for fp16
    int max_sequences = 1;     ///< sequences, each with its own arenas/quota

    size_t slot_bytes() const {
        size_t total = 0;
        for (int p = 0; p < planes; ++p) total += plane_block[p];
        return total;
    }
    /// Host bytes: max_sequences * layers * max_blocks * slot_bytes().
    size_t host_bytes() const {
        return (size_t) max_sequences * (size_t) layers * (size_t) max_blocks * slot_bytes();
    }
    /// VRAM slab bytes: layers * slots_per_layer * slot_bytes().
    size_t vram_bytes() const {
        return (size_t) layers * (size_t) slots_per_layer * slot_bytes();
    }
};

/// Cumulative across calls (page table buckets).
struct Stats {
    unsigned long long hits = 0, host_hits = 0, misses = 0, evictions = 0, overflow = 0, claimed = 0;
};

class KvTierInk {
public:
    KvTierInk() = default;
    KvTierInk(const KvTierInk&) = delete;
    KvTierInk& operator=(const KvTierInk&) = delete;

    bool on() const { return on_; }
    int layers() const { return cfg_.layers; }
    int slots_per_layer() const { return cfg_.slots_per_layer; }
    int max_blocks() const { return cfg_.max_blocks; }
    int max_rows() const { return cfg_.max_rows; }
    int max_sequences() const { return cfg_.max_sequences; }
    int slots_per_sequence() const { return cfg_.max_sequences > 0 ? cfg_.slots_per_layer / cfg_.max_sequences : 0; }
    size_t host_bytes() const { return cfg_.host_bytes(); }
    size_t vram_bytes() const { return cfg_.vram_bytes(); }
    Stats stats() const { return stats_; }

    /// Size every arena and page table once. A bad config (slab smaller than one chunk: the ring
    /// cannot hold a single fdec split) is refused by name and leaves the tier off.
    bool open(const Config& c, std::string& err);
    void close();

    Arena& arena(int layer, int plane, int seq = 0);
    PageTable& page_table(int layer, int seq = 0);

    /// Write n rows starting at pos into seq's host planes, always. Returns false (nothing
    /// written) on a bad layer/seq/position. A row whose block is ring-resident also reports
    /// its slab row in `out` (slot* kBlockRows + row) for the copy stage.
    bool append(int layer, int64_t pos, int n, const void* planes_h[4], int planes,
                std::vector<int>& out_slab_rows, int seq = 0);

    /// The ring claim for block `block` in seq's quota: slot = base + block % quota (Strata's
    /// static ring table). Marks the block in-use this call. Returns the absolute slot, or -1
    /// (counted overflow) when the block is outside the table.
    int ring_claim(int layer, int block, unsigned long long epoch, int seq = 0);

    /// True when `block` already holds its ring slot (no gather needed).
    bool ring_resident(int layer, int block, int seq = 0) const;

    /// After the gather copy lands: the block is VRAM-resident.
    void mark_resident(int layer, int block, int seq = 0);

    /// Fresh-write placement for the store path: claim the block's ring slot AND mark it
    /// VRAM-resident atomically (the store writes the bytes itself, no copy follows). Returns
    /// the absolute slot, or -1 (counted overflow) when the ring slot is protected this call.
    int place_ring(int layer, int block, unsigned long long epoch, int seq = 0);

    /// The absolute slot base of seq's contiguous slab range (seq * quota).
    int seq_slot_base(int seq) const { return seq * slots_per_sequence(); }

    /// The absolute slab slot a block holds in seq's quota, or -1. The store path reads it after
    /// place_ring() to address the segment's rows in the slab (slot * kBlockRows + row_in_block).
    int slot_of(int layer, int block, int seq = 0) const {
        if (!on_ || layer < 0 || layer >= cfg_.layers || seq < 0 || seq >= cfg_.max_sequences ||
            block < 0 || block >= cfg_.max_blocks)
            return -1;
        const int local = const_cast<PageTable&>(tables_[(size_t) seq * (size_t) cfg_.layers + (size_t) layer])
                              .slot_of(block, 0);
        return local < 0 ? -1 : seq * slots_per_sequence() + local;
    }

    /// Session boundary: every block Missing, slots free. Host bytes are left (stale by law -
    /// nothing reads a Missing block).
    void reset(int seq = 0);

private:
    Config cfg_{};
    bool on_ = false;
    std::vector<Arena> arenas_;        ///< (seq * layers + layer) * planes + plane
    std::vector<PageTable> tables_;    ///< seq * layers + layer, one quota-sized table a sequence
    Stats stats_{};
    unsigned long long epoch_ = 0;
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_KV_TIER_HPP
