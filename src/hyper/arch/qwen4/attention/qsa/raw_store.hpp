// src/hyper/arch/qwen4/attention/qsa/raw_store.hpp - the Qwen4 indexer's three-tier raw key store.
//
// The raw per-token indexer key is written once and read once: when a block of `ratio` (4) raw rows is
// pooled, the pool reads those rows and never needs them again.  That read pattern lets the store keep
// only a short window in VRAM and push everything older outward:
//
//   VRAM   a per-layer ring of the newest `ring_rows` rows (at least one QSA window).  Cheap to write,
//          read every few tokens by the pool.
//   RAM    a pinned host arena of `page_rows`-row blocks per layer, fed by ring evictions.  The warm
//          tier; read back by the pool after a ring wrap and by a conversation restore.
//   NVMe   a cold spill of whole arena pages, through a `PageIo` the engine backs with cache/disk.  Only
//          a restore or a late pool reaches it.
//
// Nothing here knows about CUDA: the "VRAM" ring is a host buffer with the same row layout the engine
// copies to the card, so the store and its test run without a device.  A row that no tier holds is
// reported as Missing by name; a fetch of one fails by name rather than returning stale bytes.
//
// A raw key is single-use, so a page whose rows have all been pooled is dropped in place: the store does
// not pay a disk write for bytes no one will read.  `drop_pooled` is what tells it that; `pooled_through`
// is the query the pool makes before deciding it can let a page go.
//
// One backing file serves every layer, so a PageIo page id is allocated store-wide, never per layer: two
// layers that spill their own page 0 must land on two different pages of the file.  The allocator hands
// out ids densely from zero and recycles an id only after the page that held it is retired, so the whole
// file stays inside the NVMe budget instead of one layer's share overwriting another's.
//
// A raw key belongs to a (sequence, layer, position), never to a layer alone: two sequences decode the
// same layer at overlapping positions, and a shared ring would let the later append overwrite rows the
// earlier sequence has not pooled yet.  Each sequence therefore gets its own ring window, arena pages
// and counters, opened on first use and sized from the same config.  The layout keeps sequence 0 at the
// layer's own offsets, so the single-sequence bytes and page ids are exactly what they were.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <vector>

namespace hyper::qwen4 {

/// Where one raw row lives, or that no tier holds it.
enum class RawTier : int { kVram = 0, kRam = 1, kNvme = 2, kMissing = 3 };

/// The tier's name, for a refusal or a report line.
const char* raw_tier_name(RawTier tier);

/// The abstract backing for the cold spill: a page is written and read by its own id.  The engine passes
/// a cache/disk adapter; the host test passes a memory-backed one.  A write or a read that fails returns
/// false and the store reports the fetch as missing rather than serving short bytes.
class PageIo {
public:
    virtual ~PageIo() = default;
    virtual bool write_page(int64_t page, const void* src, std::size_t bytes) = 0;
    virtual bool read_page(int64_t page, void* dst, std::size_t bytes) = 0;
};

/// The store's shape.  `ring_rows` is the VRAM window one layer, `page_rows` is one arena block and one
/// spill page, `n_ctx` is the rows one layer holds.  `ram_bytes` and `nvme_bytes` are store-wide budgets;
/// each layer gets an equal share.  A row is `key_bytes` wide.
struct RawStoreConfig {
    int layers = 0;
    int64_t key_bytes = 0;
    int ring_rows = 0;
    int page_rows = 0;
    int64_t ram_bytes = 0;
    int64_t nvme_bytes = 0;
    int64_t n_ctx = 0;
};

/// Rows held per tier and the store's traffic, summed over every layer.
struct RawStats {
    int64_t ring_rows = 0;     ///< rows the VRAM rings hold
    int64_t ram_rows = 0;      ///< rows the host arenas hold
    int64_t nvme_rows = 0;     ///< rows the cold spill holds
    int64_t missing_rows = 0;  ///< appended rows no tier could keep
    int64_t spills = 0;        ///< pages written to PageIo
    int64_t fetches = 0;       ///< successful fetch() calls
    int64_t drops = 0;         ///< rows freed by drop_pooled (and by spill-time pooling)
};

class RawStore {
public:
    RawStore() = default;
    RawStore(const RawStore&) = delete;
    RawStore& operator=(const RawStore&) = delete;

    /// Size the three tiers and take `io` for the cold spill (null is allowed when nvme_bytes is 0).
    /// A bad shape is refused by name: layers, key_bytes, ring_rows, page_rows, n_ctx, nvme_budget,
    /// page_io.  `nvme_budget` refuses a cold budget that cannot hold one page for each layer that may
    /// spill (an arena exists and the context reaches past it), because the spill would silently lose
    /// rows that no tier could hold.
    bool init(const RawStoreConfig& cfg, PageIo* io, const char** why = nullptr);

    /// Append `n` consecutive rows starting at `pos` for `layer` of `seq`, in append order (pos == next_pos).
    /// A sequence owns its own row counter, its own ring window and its own arena pages, so two sequences
    /// appending the same position to the same layer never write over each other's bytes.  `seq` 0 is the
    /// addressing every caller had before the sequence dimension existed: its ring slice, arena slice and
    /// counters are the layer's own, so the bytes and the page ids are unchanged.  A sequence past the ones
    /// already open is opened on first use and sized from the same config, so a run that never binds a
    /// second sequence allocates nothing extra.
    /// The ring wraps; each evicted row moves to the host arena, and a full arena spills its oldest
    /// whole page to NVMe.  A row whose block was already pooled is dropped instead of moved.  False by
    /// name: layer, sequence, pos_order, range, capacity, not_init.
    bool append(int layer, int64_t pos, int n, const void* src, const char** why = nullptr, int seq = 0);

    /// The exact bytes of rows [first_row, last_row] in `layer` of `seq`, inclusive.  A ring range and a
    /// range in one arena page are returned in place; anything else is assembled in the store's staging
    /// buffer.  The pointer stays valid until the next fetch or append.  False by name: layer, sequence,
    /// range, missing.
    bool fetch(int layer, int64_t first_row, int64_t last_row, const void** out,
               const char** why = nullptr, int seq = 0);

    /// Where one row of `seq` lives right now.
    RawTier tier_of(int layer, int64_t row, int seq = 0) const;

    /// True once the row's block has been pooled and may be dropped.
    bool pooled_through(int layer, int64_t row, int seq = 0) const;

    /// Mark every row through `through_row` pooled and free the pages that are entirely inside that
    /// range.  A page with any unpooled row is kept.  Returns the rows freed.
    int64_t drop_pooled(int layer, int64_t through_row, int seq = 0);

    /// Rows appended for one layer of one sequence.
    int64_t next_pos(int layer, int seq = 0) const;

    /// Rows held per tier and the traffic counters, summed over every layer.
    RawStats stats() const;

private:
    struct Layer {
        int64_t next = 0;
        int64_t pooled_mark = -1;
        std::vector<int64_t> page_id;      // arena slot -> logical page id resident, -1 empty
        std::map<int64_t, int64_t> nvme;   // logical page id -> PageIo page id (store-wide)
        std::deque<int64_t> nvme_order;    // logical pages in spill order, oldest at the front
    };

    bool valid_layer(int layer) const { return layer >= 0 && layer < cfg_.layers; }
    // One flat slot a (seq, layer): the seq-0 slice starts at the layer's own index, so a store that never
    // opens a second sequence addresses exactly the bytes it addressed before the sequence dimension.
    int64_t slot_of(int seq, int layer) const { return (int64_t) seq * cfg_.layers + layer; }
    bool valid_slot(int seq, int layer) const { return seq >= 0 && seq < n_seq_ && valid_layer(layer); }
    // Give `seq` its own rings, arenas and counters, appended after the sequences already open.  Sized from
    // the same config as the first, so its rows can never land in another sequence's ring.
    bool open_seq(int seq);
    int64_t ring_start(const Layer& l) const;
    void spill_page(int64_t slot, const void* page_src, int64_t page);
    void evict_row(int64_t slot, int64_t row);
    void drop_counted(int64_t rows);
    int64_t take_page_id();
    void free_page_id(int64_t id);

    RawStoreConfig cfg_;
    PageIo* io_ = nullptr;
    std::vector<Layer> layers_;         // n_seq_ * layers, one Layer a (seq, layer) slot
    int n_seq_ = 1;                     // sequences the store has been addressed with
    std::vector<std::uint8_t> ring_;    // n_seq_ * layers * ring_rows * key_bytes
    std::vector<std::uint8_t> arena_;   // n_seq_ * layers * arena_pages * page_rows * key_bytes
    std::vector<std::uint8_t> cold_;    // one page, read back from NVMe
    std::vector<std::uint8_t> staging_; // a fetch that is not contiguous
    int64_t ring_stride_ = 0;
    int64_t page_bytes_ = 0;
    int arena_pages_ = 0;      // arena pages one layer
    int64_t nvme_capacity_ = 0;  // NVMe pages one layer
    int64_t nvme_total_pages_ = 0;  // NVMe pages the whole store may use: layers * nvme_capacity_
    int64_t nvme_alloc_ = 0;         // next never-used PageIo page id
    std::set<int64_t> nvme_free_;    // PageIo page ids retired and not yet reused
    RawStats stats_;
};

}  // namespace hyper::qwen4
