// src/hyper/arch/qwen4/cache/kv_host/kv_tier.hpp - the host KV tier's conductor.
//
// The page table says WHERE a block lives; the arena holds its bytes.  This class owns both for
// every layer, and runs the two pieces of work a step needs: write the new KV rows into host
// memory (always, the host is authoritative), and place the blocks a QSA selection names into the
// small VRAM slab, mapping each position to the slab row that holds it.
//
// It is host-only: no CUDA, no device pointer, no kernel.  The engine owns every device byte and
// every copy; this class only decides and records.  append() hands the copy stage the slab
// address of each resident row, and resolve() hands it the block -> slot claims of a selection.
//
// Geometry: a block holds four positions (block = pos / 4, row = pos % 4), so one row of plane p
// is plane_block[p] / 4.  A slab row address is slot * 4 + row_in_block, the value row_slot holds
// (-1 when the block is not in the slab) and the value append() reports in Claim::slot.
//
// Sequences: every entry point takes a sequence id last, defaulting to 0.  A block is keyed by
// (sequence, block), and each sequence owns its own host arenas, its own row-slot table and its own
// page table per layer.  The one VRAM slab is partitioned into one contiguous slot range a sequence:
// base = seq * (slots_per_layer / max_sequences), quota = slots_per_layer / max_sequences.  A
// sequence's own page table only ever sees its quota, so its claim can never hand out or evict a slot
// outside its range; every slot index the tier reports is absolute (base + local slot), so the device
// still reads one flat pool and needs no arithmetic of its own.  With one sequence (seq 0) the base is
// 0 and the quota is every slot: identical indices, identical eviction order, identical bytes.
#ifndef KV_HOST_KV_TIER_HPP
#define KV_HOST_KV_TIER_HPP

#include "arena.hpp"
#include "page_table.hpp"
#include "prefetch.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hyper {
namespace kv_host {

/// The row table is read by the sparse attention kernels on the card, so the engine hands KvTier an
/// allocator for page-locked, device-mapped memory (cudaHostAlloc, installed at load).  A host-only build
/// (the test) leaves it unset and gets a plain heap table, which never reaches a device.  Install it once,
/// before the first open(); it is not swapped while a table exists.
struct RowSlotAlloc {
    void* (*alloc)(std::size_t bytes) = nullptr;
    void (*release)(void* p) = nullptr;
};
void set_row_slot_alloc(RowSlotAlloc alloc);

// One tier's shape.  max_blocks is the dense block id space per layer; plane_block[p] is one
// block of plane p (four rows), p = 0 kq, 1 ks, 2 vq, 3 vs; layers is how many independent
// (arena set, page table) pairs; slots_per_layer is the VRAM hot slab; max_rows is the position
// range row_slot tracks.  The planes have different row sizes, so each is sized on its own.
// planes is 4 for q4_0 (kq, ks, vq, vs) or 2 for f16 (keys, vals); only the first `planes`
// entries of plane_block are used, and the trailing ones may be 0.
struct Config {
    int max_blocks;
    size_t plane_block[4];
    int layers;
    int slots_per_layer;
    int max_rows;
    int planes = 4;
    // How many sequences may run over the tier.  Each sequence gets its own host arenas, row-slot
    // table and page table (the slab is one pool partitioned into one contiguous range a sequence),
    // so host_bytes() scales by this and vram_bytes() does not.  Default 1 is the single-sequence
    // tier: exactly the old size, slots and bytes.
    int max_sequences = 1;
    // One slab slot holds one block of every used plane.
    size_t slot_bytes() const {
        size_t total = 0;
        for (int p = 0; p < planes; ++p) total += plane_block[p];
        return total;
    }
};

// One row a copy stage must move: the host block and its slab row address (slot * 4 + row).
struct Claim {
    int block;
    int slot;
};

// K1 slice 2: the staging ring's depth.  Two stages is the double buffer the pipeline needs: while
// attention reads stage s, the next chunk's gather writes stage s^1, and stage s is only reused by
// the chunk after next.  The stage partition is taken out of the sequence's own slab quota (never a
// second pool), so the bound is arithmetic: one stage may hold (quota / kStagingStages) blocks and
// the armed chunk width is chosen from that half.  With the arm off the depth is 1 and the chunk
// width, the slot indices and every byte are the old ones.
inline constexpr int kStagingStages = 2;

// Cumulative across calls.  hits/host_hits/misses/evictions/overflow are the page table's
// selection buckets; claimed counts the blocks actually placed in the slab.
struct Stats {
    int hits, host_hits, misses, evictions, overflow, claimed;
};

// Which model call a resolve serves, and how many rows it covers.  A caller that knows both passes
// them; the defaults keep every existing resolve() call site compiling unchanged (it prints
// "unknown" and a token count of 0 until the caller is wired, which lives outside this pair).
enum class CallKind { Prompt = 0, Decode = 1, Unknown = 2 };

class KvTier {
public:
    // The three records also live at namespace scope; these names let a caller spell either form.
    using Config = kv_host::Config;
    using Claim = kv_host::Claim;
    using Stats = kv_host::Stats;

    KvTier() = default;

    bool on() const;  // layers > 0

    // Size every arena and page table once.  A bad config is refused by name and leaves the tier
    // as it was (off when it was off).
    bool open(const Config& c, std::string& err);

    // Drop every buffer and return to the off state.
    void close();

    int layers() const;
    int slots_per_layer() const;
    int max_blocks() const;
    int max_rows() const;
    int max_sequences() const;
    // slots_per_layer / max_sequences: the contiguous slab range one sequence owns.  A sequence's
    // page table is built on this count, so it can neither hand out nor evict another sequence's slot.
    int slots_per_sequence() const;

    // max_sequences * layers * max_blocks * slot_bytes(): the authoritative host bytes.
    size_t host_bytes() const;
    // layers * slots_per_layer * slot_bytes(): the engine's VRAM slab size (one pool, shared).
    size_t vram_bytes() const;

    // plane: 0 = kq, 1 = ks, 2 = vq, 3 = vs.  An off tier or a bad index returns an empty arena.
    // seq selects the sequence's own arena; it defaults to 0, the single-sequence tier.
    Arena& arena(int layer, int plane, int seq = 0);
    // seq's page table.  Each sequence owns one table a layer built on its own quota, so its victim
    // choice stays inside its own slab range.  The default seq 0 is the single-sequence table.
    PageTable& page_table(int layer, int seq = 0);
    // seq's row table: max_rows ints, -1 = absent; nullptr when off or out of range.
    int32_t* row_slot(int layer, int seq = 0);

    // Write n rows into sequence `seq`'s host planes (block = pos / 4, row = pos % 4), always.  For
    // every row of a block that holds a slab slot, append (block, slab row) to `out`.  false on a bad
    // layer, sequence, position or plane; nothing is written when any row is refused.  seq defaults
    // to 0 so the single-sequence call sites keep their exact bytes and slot order.
    bool append(int layer, int64_t pos, int n, const void* kq, const void* ks,
                const void* vq, const void* vs, std::vector<Claim>& out, int seq = 0);

    // One QSA row: begin_call over sel, then claim every absent block.  `sel` is authoritative: it names
    // every block this call maps, complete or the trailing incomplete one.  Fills row_slot_h[pos] for all
    // four positions of every block it reports as resident (freshly claimed or already held), bounded by
    // max_rows, and -1 for a block that overflowed.  tf/tl are the trailing-block hint only and are not
    // consulted; a caller may pass 0.  end_call() runs before return.  Returns the blocks claimed.
    //
    // THIS CALL IS HOST CODE AND CANNOT BE CAPTURED IN A CUDA GRAPH (T65).  It is a page-table walk over
    // std::vector (PageTable::claim, page_table.cpp:93-144) and it writes the host row-slot table
    // (fill_block_rows, kv_tier.cpp:36-43); it enqueues no kernel.  A capture is a recording of stream
    // work, so there is nothing here to record.  Dragging it in would also break three capture laws:
    // the caller builds std::vector scratch per call (attend.cpp:240-241), a capture may not allocate;
    // the caller throws on an overflow or a bad claim (attend.cpp:266-270), and a capture has no host
    // exception path; and the device consumers read row_slot_h, which was a plain heap array until
    // 2026-12-09 (it is page-locked and mapped now, RowSlotTable below).
    //
    // The selection runs on the host and writes row_slot_h, which the attention kernels read on the card.
    // (a) and (b) still hold the capture back: the page table and the slot pool are std::vector host walks,
    // and the selection is not a fixed-width device buffer.  (c) holds now: the row table is page-locked and
    // mapped (RowSlotTable), so a card read of row_slot_h is a real UVA access, not a pageable pointer.
    // seq keys every block claim: it is sequence seq's blocks that become resident in the slab and
    // sequence seq's row table that row_slot_h must point at (row_slot(layer, seq)).  seq defaults to
    // 0, which is bit-identical to the single-sequence tier.
    int resolve(int layer, const int32_t* sel, int n_sel, int32_t tf, int32_t tl,
                unsigned long long epoch, int32_t* row_slot_h, Claim* out, int out_cap,
                CallKind kind = CallKind::Unknown, int tokens = 0, int seq = 0);

    // --- K1 slice 2: the staging hold ------------------------------------------------------------
    // Hold the slab slots of every in-range block in `blocks` on sequence `seq`'s table for `layer`.
    // This is the staging pipeline's allocator half: a chunk's blocks stay out of the victim choice
    // until its stage is reused, so the next chunk's resolve cannot evict them.  Returns how many
    // slots were held (0 when the tier is off or every block holds no slot).  unpin() releases the
    // same list; the two are symmetric and an unbalanced unpin is a no-op.  Both are pure host
    // bookkeeping: no device work and no allocation, which is why they may run on the attention path.
    //
    // Prefix retention is the same call, not a second mechanism: the conversation checkpoint is the
    // turn boundary the server already knows (runtime/cli/serve.cpp:263, printed as RESUME at
    // serve.cpp:852), so a session load pins every block below that position and a follow-up turn
    // reads its prefix from the slab instead of refetching it.  The engine owns WHERE that boundary
    // is; this class owns only the hold.  A pinned prefix is bounded by the sequence's quota and is
    // released by the same unpin() when the session is replaced.
    int pin(int layer, const int32_t* blocks, int n, int seq = 0);
    void unpin(int layer, const int32_t* blocks, int n, int seq = 0);

    Stats stats() const;

    // The lookahead prefetch scheduler for (layer, seq), or nullptr when the arm is off
    // (HYPER_QWEN4_KV_PREFETCH) or the indices are out of range.  Built in open() only when the arm is armed,
    // so the default path allocates nothing.  It is pure host bookkeeping (prefetch.hpp): it decides which
    // QSA-selected blocks to prefetch, in what order, and reports a block needed before its prefetch landed.
    // The staging capacity is the sequence's slab quota, the small VRAM window a block is copied into.
    PrefetchScheduler* prefetch_scheduler(int layer, int seq = 0);

private:
    Config cfg_{};
    bool on_ = false;
    std::vector<Arena> arenas_;                 // (seq * layers + layer) * 4 + plane
    std::vector<PageTable> tables_;             // seq * layers + layer, one quota-sized table a sequence a layer
    // One layer's row table: max_rows ints of slot * 4 + row_in_block, -1 = absent.  It is page-locked and
    // mapped (cudaHostAlloc(..., cudaHostAllocMapped)), because the sparse attention kernels read it on the
    // card to translate a position into its slab row.  A plain heap array there is a pageable pointer the
    // device cannot dereference: that faulted the flash kernel on 2026-12-09 with an illegal memory access.
    struct RowSlotTable {
        int32_t* p = nullptr;
        std::size_t n = 0;
        RowSlotTable() = default;
        RowSlotTable(const RowSlotTable&) = delete;
        RowSlotTable& operator=(const RowSlotTable&) = delete;
        RowSlotTable(RowSlotTable&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
        RowSlotTable& operator=(RowSlotTable&& o) noexcept {
            if (this != &o) { close(); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
            return *this;
        }
        ~RowSlotTable() { close(); }
        bool open(std::size_t count);
        void close();
    };
    std::vector<RowSlotTable> row_slot_;        // seq * layers + layer, one max_rows table a sequence a layer
    // seq * layers + layer, one lookahead scheduler a sequence a layer.  Empty unless the prefetch arm is on.
    std::vector<PrefetchScheduler> prefetchers_;
    Stats stats_{};
    // HYPER_KV_TIER_LOG=1 accumulators: resolve() is per layer per row, so the line is rate-limited.
    long long log_vram_ = 0;
    long long log_host_ = 0;
    unsigned long long log_h2d_ = 0;
    double log_us_ = 0.0;
    unsigned long long log_resolves_ = 0;
    std::chrono::steady_clock::time_point log_at_{};
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_KV_TIER_HPP
