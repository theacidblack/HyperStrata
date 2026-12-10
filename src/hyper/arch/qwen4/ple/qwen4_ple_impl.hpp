// src/hyper/arch/qwen4/ple/qwen4_ple_impl.hpp - internal, private to the PLE reader split.  This is NOT
// a public header: the single public surface stays qwen4_ple.hpp.  It exists only so the streaming
// reader (reader/), the table/row glue (block/) and the prefetch ring (prefetch/) can compile the one
// PleTable::Impl type whose state they share.  The bodies live in those three translation units; no
// logic lives here.  Only declarations and the plain data members are in this file.
#pragma once

#include "qwen4_ple.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#endif

namespace hyper::qwen4 {

inline constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;  ///< row ids are below 2^31, so this is a safe sentinel
inline constexpr int kCacheWays = 8;
inline constexpr size_t kSlotBytes = 2 * kPlePageBytes;  ///< one read is a page; two are allowed, never more

/// The open-time structural check every open must pass.  `production` adds the FACTS comparison, which
/// only sets a note: a different but valid table still loads.  Defined in block/qwen4_ple_block.cpp.
bool ple_validate_meta(PleTableMeta& m, bool production, std::string& err);

struct PleTable::Impl {
    /// One page request's dependency: which row byte comes from where.  A normal row has one, a row that
    /// crosses a page boundary has two.
    struct Dep {
        uint64_t page;      ///< the absolute file page the slice starts on
        uint32_t row;       ///< destination row in the current gather
        uint16_t page_off;  ///< byte within that page
        uint16_t row_off;   ///< byte within one row
        uint16_t len;       ///< bytes to copy
    };

    /// A unique 4096-byte page and the deps that consume it.
    struct PageGroup {
        uint64_t page;
        uint32_t first;
        uint32_t count;
    };

    PleTableMeta meta = PleTableMeta::facts();
    std::string path;
    bool opened = false;
    bool logged = false;
    uint64_t file_size = 0;
    Stats stats;

    int64_t row0() const { return meta.file_offset(); }
    int64_t stride() const { return meta.stride(); }
    size_t entry_bytes() const { return 4 + (size_t) stride(); }

    // --- cache: 8-way set associative, key + raw row, round-robin per set
    int nsets = 0;
    std::vector<uint32_t> keys;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> rr;
    size_t cache_budget_used = 0;

    // --- I/O
    void* buf_mem = nullptr;      // kPlePagesInFlight * kSlotBytes, page aligned, one block
    bool mapped = false;          // rows come from map_base (the OS file cache), not positioned reads
    bool want_map = kPleMmapDefault;  // HYPER_PLE_MMAP, read once at open
    bool prefetch = true;         // HYPER_PLE_PREFETCH: queue a gather's pages before copying them
    PlePrefetchRing ring;         // HYPER_PLE_PREFETCH_ADAPT: the adaptive depth and cold-page admission
    const uint8_t* map_base = nullptr;  // whole-file read-only view when mapped
    std::string map_note;         // why a requested mapping fell back to positioned reads
    std::vector<uint64_t> req_off;
    std::vector<uint32_t> req_len;

    // --- prefault_async(): a small pool faults queued pages in prompt order while the read computes
    std::mutex pf_m;
    std::condition_variable pf_cv;
    std::vector<uint64_t> pf_pages;
    size_t pf_next = 0;
    bool pf_quit = false;
    std::vector<std::thread> pf_pool;
    // --- prefault_tokens_async(): the same pool hashes token blocks in prompt order, so the caller does no
    // hashing or page-list build before the layer loop.  Appending is safe while the pool runs: a block's
    // tokens are copied under pf_m before they are hashed.
    std::vector<int32_t> pf_tokens;
    size_t pf_tok_next = 0;
    bool pf_tok_on = false;
    size_t pf_tok_outstanding = 0;  // blocks assigned to a worker and not yet finished
    size_t pf_page_outstanding = 0;
    bool pf_log = false;          // HYPER_QWEN4_PROFILE: print the pool's wall once both queues drain
    std::chrono::steady_clock::time_point pf_t0;
    uint64_t pf_tokens_done = 0;
    uint64_t pf_pages_seen = 0;
    // --- warm_rows_async(): the same pool fills the row cache for a decode token's rows, so the layer-1
    // gather is a hit.  A flat row-id queue, served 64 at a time, after the token and page queues.
    std::vector<uint32_t> pf_warm_rows;
    size_t pf_warm_next = 0;
    bool pf_warm_on = false;
    size_t pf_warm_outstanding = 0;

    /// Every unique page a row list names, in the order first needed (a straddling row names two).
    void page_list(const uint32_t* rows, size_t n, std::vector<uint64_t>& pages);

    void touch_page(uint64_t page) const;

    /// Opt-in HYPER_PLE_RAM: advise and touch the table extent into the OS file cache. Read-only and
    /// evictable; this is not a private/locked/VRAM copy and does not fill the bounded row cache.
    void warm_all_mapped(uint64_t offset, uint64_t bytes, int threads);

    void pf_worker();

    /// Copies rows [0, n) out of the file view into the row cache, empty slots only.  Pool thread only.
    bool warm_block(const uint32_t* rows, size_t n);

    /// Inserts a row into an empty slot of its set; false when the row is already warm or the set is full.
    bool warm_put(uint32_t row, const uint8_t* src);

    void pf_stop();

    // --- D3 issue()/collect(): the split read.  Structure only, taken from basalt
    // (artifacts/engines/basalt/src/include/basalt/ngram/ple_reader.hpp: the issue/collect split and the
    // keep-alive comment; src/ngram/ple_reader.cpp: the worker and the row cache; and
    // src/models/qwen4exp/decode/layer.cpp:1608-1630: issue at the sampler, collect before layer 1).
    // Their table is 320,001,536 rows of 90 bytes for a 160-wide head; ours is 160,003,584 rows of 72 bytes
    // for a 128-wide head.  We take the shape, never a number.  One token in flight per table: a second
    // issue() before collect() is refused by name.
    bool split_armed = false;        // HYPER_QWEN4_PLE_SPLIT: on unless =0, read once at open; off is the blocking gather
    bool latency_armed = false;      // HYPER_QWEN4_PLE_LATENCY: on unless =0, read once at open; off issues no warm
    bool split_outstanding = false;  // an issue() with no collect() yet
    bool split_pending = false;      // that issue named a non-empty row list still owed to collect()
    std::vector<uint32_t> split_rows;   // the rows issue() was handed
    std::vector<float> split_decoded;   // the flag-off arm: issue() gathers here, collect() copies out
    int keepalive_ms = 0;               // HYPER_PLE_KEEPALIVE_MS, 0 disabled (the default)
    bool keepalive_ok = true;           // a failed keep-alive read disables itself, never the caller
    std::chrono::steady_clock::time_point keepalive_last;  // last PLE read (issue or keep-alive)

    /// One batched page prefetch over the unique pages `rows` name, mapped arm only (prefetch/).
    void prefetch_row_pages(const uint32_t* rows, size_t n);
    /// One 4 KiB page read so an idle drive does not spin down.  False means the arm disabled itself.
    bool keepalive_read();

    // --- ahead(): pages already submitted, reaped by the next gather (or close)
    std::vector<uint32_t> ahead_rows;
    bool ahead_inflight = false;
    int ahead_submitted = 0;      ///< completions actually issued; finish_ahead waits for exactly these
    bool io_lost = false;         ///< the stream is untrusted (a deadline, or a failed reopen); no batches run
    int fault_mode = 0;           ///< HYPER_QWEN4_PLE_FAULT, read once at open: 0 off, 1 once, 2 permanent
    bool fault_pending = false;   ///< the test fault is armed after open (never during the probe)
    std::string last_error;       ///< why the last gather_raw()/ahead() failed; empty after a success

    /// A batch wait's deadline.  A positioned read that has not landed in this long is a lost completion,
    /// not a slow disk: an unbounded wait is what turned one bad decode token into a 300 s engine silence,
    /// where the server killed the engine and had nothing to report.  A timeout names the byte offset,
    /// marks the completion stream lost and fails the batch, so the caller recovers on a fresh port.
    static constexpr unsigned kIoDeadlineMs = 8000;

    // --- scratch reused across gathers (grows to the largest gather, then never again)
    std::vector<uint8_t> stage;
    std::vector<uint8_t> pending;
    std::vector<Dep> deps;
    std::vector<PageGroup> pages;
    std::vector<uint8_t> raw_decode;

#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    HANDLE map_file = INVALID_HANDLE_VALUE;
    HANDLE map_obj = nullptr;
    std::wstring wpath;
    struct Slot {
        OVERLAPPED ov;  // must be first: a completion's OVERLAPPED* converts back to the Slot*
        uint32_t len;
    };
    std::vector<Slot> slots;

    bool open_map(std::string& err);
    void close_map();

    bool open_file(const std::string& path, bool unbuffered, std::string& err);
    void close_file();

    bool read_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err);
    int submit_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err);
    bool wait_batch(int count, std::string& err);
#else
    int fd = -1;

    bool open_map(std::string& err);
    void close_map();

    int submit_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err);
    bool wait_batch(int, std::string&);

    bool open_file(const std::string& path, bool direct, std::string& err);
    void close_file();

    bool read_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err);
#endif

    /// Abandons the read handle and its completion port.
    void abandon_stream();

    /// Reopens the same file buffered into a fresh queue after a lost completion.
    bool recover_stream(std::string& err);

    /// The test hook (HYPER_QWEN4_PLE_FAULT).
    bool fault_fires();

    /// One 4 KiB positioned read used at open to settle the completion stream.
    bool probe(std::string& err);

    void cache_init(size_t budget_bytes);

    /// The set a row lands in: a multiplicative mix, then the modulo.
    size_t set_of(uint32_t row) const;

    bool cache_get(uint32_t row, uint8_t* dst) const;

    void cache_put(uint32_t row, const uint8_t* src);

    /// Fills `deps` and `pages` from `rows`, copies cache hits into `stage`, and marks the misses.
    void build_requests(const uint32_t* rows, int n);

    /// The absolute aligned offset and 4096-byte length for pages [begin, end), into req_off/req_len.
    void fill_requests(size_t begin, size_t end);

    /// Copies pages [begin, end) from the I/O slab into stage, and cache_puts each row once complete.
    void copy_pages(size_t begin, size_t end, const uint32_t* rows);

    /// Queues the OS reads for pages [begin, end) in as few calls as the platform allows.
    void prefetch_pages(size_t begin, size_t end);

    /// The mapped twin of copy_pages().
    void copy_pages_mapped(size_t begin, size_t end, const uint32_t* rows);

    /// Reads pages [begin, end) in one bounded batch and copies them.
    bool fetch_pages_sync(size_t begin, size_t end, const uint32_t* rows, std::string& err);

    /// Reaps an ahead() batch into the row cache.
    bool finish_ahead(std::string& err);
};

}  // namespace hyper::qwen4
