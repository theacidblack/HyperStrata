// src/hyper/arch/qwen4/ple/qwen4_ple.hpp - Qwen4's PLE n-gram table: the 64-bit n-gram hash, the per-token row lookup,
// the row dequantiser, and a row reader with a bounded row cache.  The default backing is a read-only file
// mapping served by the OS page cache; HYPER_PLE_MMAP=0 selects the unbuffered positioned reads as a control.
// Header-only geometry; the reader lives in qwen4_ple.cpp.
//
// The element format is DERIVED from the tensor the file declares: the GGML type id gives the block
// geometry, and `head_dim` (the tensor's ne0) gives the stride.  72 bytes and IQ4_NL are only the FACTS
// file's values, used as defaults and logged; nothing refuses a file for choosing another decodable
// format.  The decoded formats are F32, F16, BF16, F8_E4M3, Q4_0, Q5_0, Q5_1, Q8_0 and IQ4_NL.  A
// ternary block type (TQ1_0, TQ2_0) is refused by name; any other type is refused by its number and name.
// The width is NOT free: this unit gathers 128 values a row, so a table whose `head_dim` is not 128 is
// refused at open rather than gathered at the wrong width.  `n_head` must be `(ngram - 1) * heads_per_ngram`.
//
// HOW TO WIRE:
// 1. At load, build PleTableMeta from the tensor's own GGUF fields (shape, type, absolute file offset,
//    head_dim) plus the ple.* metadata (multipliers, heads_per_ngram, ngram_size, offsets, vocabs, EOS),
//    then call PleTable::open(path, meta, 256 MiB, err).
// 2. Decode: after sampling token t, rows_for_context(tok, pos, rows) once, then gather(rows, n_head, emb),
//    where emb is n_head*head_dim floats, head-slowest (bigram heads 0..7, then trigram heads 8..15).
// 3. Prefill: prefault_tokens_async(ids, n) once per read, before the first layer; it hashes and faults in
//    prompt order.  rows_for_context per position over the ubatch's ids, then gather over the whole row list;
//    pages dedupe.
// 4. Never copy the table whole into private RAM or VRAM; the bounded row-cache default is 608 MiB.
//    The default backing is the OS file cache over a read-only mapping.  HYPER_PLE_RAM=1 is the opt-in
//    RAM preload: it advises and touches the mapping so the OS file cache stages the table on machines
//    with spare RAM, but those pages stay evictable and are never a process-private/VRAM copy.  The
//    unbuffered positioned-read arm (HYPER_PLE_MMAP=0) measured ~6 ms a 4 KiB page here and stalled
//    decode; the mapping reads at ~0.3 ms a page because the page cache and readahead absorb touches.
// 5. One thread owns the table; gather() is not thread safe and must run on the compute thread.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hyper::qwen4 {

// ---------------------------------------------------------------------------------------------- geometry
// Defaults from FACTS.md for THIS file.  They are expectations, never gates: every field below is set
// from the file at load, and a different but structurally valid layout loads with a log line.
inline constexpr int kPleHeadDim = 128;      ///< values in one row (embedding_length_per_layer_input)
inline constexpr int kPleNgram = 3;          ///< bigram + trigram
inline constexpr int kPleHeadsPerNgram = 8;  ///< ple.heads_per_ngram
inline constexpr int kPleHeads = (kPleNgram - 1) * kPleHeadsPerNgram;  ///< 16
inline constexpr int kPleMaxHeads = 64;      ///< the most heads one table may declare
inline constexpr int kPleMaxNgram = 8;       ///< the longest n-gram one table may declare
inline constexpr int64_t kPleRows = 160003584;      ///< per_layer_token_embd.weight's second dimension
inline constexpr int64_t kPleHeadRowsSum = 160003086;  ///< rows the 16 heads can address; 498 are padding
inline constexpr int64_t kPleFileOffset = 192;      ///< real byte 0 of row 0 in shard 2 (data_start 192 + 0)
inline constexpr int32_t kPleEos = 248044;          ///< ple.eos_token_id; also the cut marker
inline constexpr int32_t kPleImage = 248056;        ///< ple.image_token_id; stands in for an image position
inline constexpr size_t kPlePageBytes = 4096;       ///< the physical sector on this NVMe, and the read unit
/// The rows the unit's PLE block works at once.  The unit sizes every PLE scratch buffer from this, so a
/// chunk is one fixed set of launches, and its gathered row list is kPleChunkRows * n_head ids.  It lives
/// here so the constant and the reader's queue bound, which must cover the chunk, are checked together.
/// 512 (2026-12-10 prefill redesign, PENDING A/B): a 1024-row prompt call took 4 chunk transitions, each
/// a gather call, a slot-event sync and a launch set; it takes 2 now.  The scratch scales with the
/// constant (about 90 MiB of VRAM at 512 against 45 at 256), taken before the expert cache fills, so
/// the cache share pays for it at high runner counts rather than the read failing.
inline constexpr int kPleChunkRows = 512;
/// Bounded queue: the most positioned reads this reader issues at once, and the I/O slab's slots.
/// One chunk gathers 16 rows a position, 8192 ids, and a row can straddle a page, so the worst case is
/// 8192 + 1.75% (about 8336) and not 8192.  The bound covers that worst case with the next chunk's
/// ahead() in flight beside it, so ahead() issues asynchronously instead of falling to the blocking
/// path that made a 32-row prompt read wait a batch at a time.  16384 x 8192 bytes = 128 MiB of slab.
inline constexpr int kPlePagesInFlight = 16384;
/// The row cache's default budget.  A set is eight rows of 76 bytes and the set index is mixed and taken
/// modulo the set count, so the budget is not rounded: 608 MiB buys 2^20 sets, and a smaller machine can
/// ask for any other size through HYPER_QWEN4_PLE_CACHE_MB.  A 16k conversation touches about 170k
/// distinct rows and ten 4 KiB pages a token, so 2M rows turn the steady state into hits.
inline constexpr size_t kPleDefaultCacheBytes = size_t(608) << 20;  ///< documented default; see PleTable
/// The default backing: the OS page cache over a read-only mapping.  The positioned-read arm measured
/// ~6 ms a 4 KiB page here (it misses the completion deadline repeatedly and stalls decode); the mapping
/// measured ~0.3 ms a page.  HYPER_PLE_MMAP=0 selects the positioned reads as a control.
inline constexpr bool kPleMmapDefault = true;
/// The early-issue arm: on by default (2026-12-10), a call's ahead() batch starts at the top of the forward
/// (before the embed and layer 0) instead of at layer 0's head, so the pool reads while the previous call's
/// card work drains and the embed uploads.  HYPER_QWEN4_PLE_EARLY_ISSUE=0 is the control: today's issue
/// point byte for byte; the gathers, the reap and the read-it-myself fallback are the same either way, and
/// it never adds a second batch in flight.
inline constexpr bool kPleEarlyIssueDefault = true;
inline constexpr int kPleMaxRowBytes = 4096;        ///< a row must fit one page; two are read when it straddles
inline constexpr int kPleRowBytes = 72;             ///< the FACTS file's stride: 128 values, IQ4_NL blocks
/// HYPER_QWEN4_PLE_CACHE_ROWS: the row-count form of the row-cache budget (Poly main #625 cb9df96,
/// `STRATA_PLE_CACHE_ROWS`; no number was stated upstream).  Unset, zero or negative keeps the passed
/// budget byte-for-byte (`kPleDefaultCacheBytes`, or --ple-cache-mb / HYPER_QWEN4_PLE_CACHE_MB).  When
/// N > 0 the reader's one cache bound site (open_impl -> cache_init in ple/reader/qwen4_ple_reader.cpp)
/// converts N rows at the loaded table's stride and clamps the result to today's default budget:
/// `ple_cache_bytes_for_rows` never returns more than `kPleDefaultCacheBytes`.  That clamp is the
/// existing allocation ceiling - cache_init allocates keys/raw/rr sized by the budget, and this arm
/// allocates nothing itself - so the arm can shrink the cache, and grow it only up to the allocation
/// today's default already makes.  It touches neither bound that is fixed-size scratch: the
/// positioned-read I/O slab stays `kPlePagesInFlight` slots (alloc_page_aligned(kPlePagesInFlight *
/// kSlotBytes) in the reader), and the block chunk stays `kPleChunkRows`.  The streaming invariant is
/// unchanged: at most the clamped rows are ever copied out of the mapping into the row cache, and the
/// table is never resident.
/// cache_init rounds the budget down to whole 8-way sets, so realised entries are <= the requested
/// rows (equal at the FACTS stride and default budget, where 608 MiB buys exactly 2^20 sets).
inline constexpr size_t kPleCacheEntryBytesFacts = 4 + (size_t) kPleRowBytes;  ///< key + one raw row (Impl::entry_bytes)
inline constexpr size_t kPleDefaultCacheRows = kPleDefaultCacheBytes / kPleCacheEntryBytesFacts;  ///< 8388608 at the FACTS stride
/// The clamped byte budget for `rows` cache rows at `stride` bytes a row, or 0 when the arm is off
/// (`rows <= 0`) or the stride is invalid (`stride <= 0`); 0 means the caller keeps its passed budget.
/// Clamped to `kPleDefaultCacheBytes` before the multiply, so no overflow and no growth past today's
/// default allocation is possible.  Pure host arithmetic, no allocation, no I/O.
inline size_t ple_cache_bytes_for_rows(int64_t rows, int64_t stride) {
    if (rows <= 0 || stride <= 0) return 0;
    const size_t entry = 4 + (size_t) stride;
    const size_t max_rows = kPleDefaultCacheBytes / entry;
    const size_t want = (size_t) rows;
    return (want < max_rows ? want : max_rows) * entry;
}

/// ple.layer_multipliers, in order: index 0 multiplies the newest token.  FACTS defaults.
inline constexpr uint64_t kPleMultipliers[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};

/// ple.head_offsets.  They are the running sum of head_vocab_sizes, not independent data.
inline constexpr int64_t kPleHeadOffsets[kPleHeads] = {
    0,         10000019,  20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
    80000960,  90001183,  100001412, 110001659, 120001912, 130002173, 140002444, 150002747};

/// ple.head_vocab_sizes.  Each is a prime, so the hash's `%` is not a mask.
inline constexpr int64_t kPleHeadVocabs[kPleHeads] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};

// ---------------------------------------------------------------------------------------------- formats
/// The GGML tensor type ids this reader knows.  The numbers are ggml's public enum, repeated here so this
/// module stays free of ggml.h (as its self-contained reader contract requires).
enum PleType : int {
    kPleF32 = 0,
    kPleF16 = 1,
    kPleQ4_0 = 2,
    kPleQ5_0 = 6,
    kPleQ5_1 = 7,
    kPleQ8_0 = 8,
    kPleIQ4_NL = 20,
    kPleBF16 = 30,
    kPleTQ1_0 = 34,
    kPleTQ2_0 = 35,
    kPleF8_E4M3 = 36,
};

const char* ple_type_name(int type);
/// The values one block holds, and its bytes.  0 for a type this reader does not decode.
int ple_block_values(int type);
int ple_block_bytes(int type);
/// Refuses a ternary block type and any unknown one, naming the type id and, when `tensor_name` is given,
/// the tensor it was read from.  Empty string on success.
std::string ple_type_refusal(int type, const char* tensor_name = nullptr);
/// The stride of one row of `dim` values in `type`, or 0 when dim is not a whole number of blocks.
int64_t ple_row_bytes_for(int type, int64_t dim);
/// Decodes one row of `dim` values.  False when the type is unknown or dim is not whole blocks.
bool ple_dequant_row(int type, const uint8_t* row, int dim, float* out);

// --------------------------------------------------------------------------------------------------- meta
/// Everything the reader and the hash need from the GGUF, with the FACTS file's values as the defaults.
/// `data_start` plus `tensor_offset` is the absolute byte of row 0.  `type` and `head_dim` decide the row
/// stride; a nonzero `row_bytes` overrides the derived stride for a caller that read it from the tensor.
struct PleTableMeta {
    int64_t data_start = kPleFileOffset;  ///< 192: the data section starts 192 bytes into shard 2
    int64_t tensor_offset = 0;            ///< 0: per_layer_token_embd is the first tensor in the data section
    int64_t rows = kPleRows;              ///< 160003584
    int head_dim = kPleHeadDim;           ///< 128
    int n_head = kPleHeads;               ///< 16
    int ngram = kPleNgram;                ///< 3
    int heads_per_ngram = kPleHeadsPerNgram;  ///< 8
    int32_t eos = kPleEos;                ///< 248044
    int type = kPleIQ4_NL;                ///< the tensor's GGML type id
    int64_t row_bytes = 0;                ///< 0: derive from type and head_dim
    std::string tensor_name = "per_layer_token_embd.weight";  ///< named in a type or stride refusal
    uint64_t mult[kPleMaxNgram] = {kPleMultipliers[0], kPleMultipliers[1], kPleMultipliers[2]};
    int64_t head_offset[kPleMaxHeads] = {};  ///< must equal the running sum of head_vocab
    int64_t head_vocab[kPleMaxHeads] = {};   ///< filled by facts()
    /// A human line when the file differs from the FACTS shape but is structurally valid; empty otherwise.
    std::string note;

    /// Fills head_offset/head_vocab from the FACTS arrays, so a default-constructed meta is the owner's table.
    PleTableMeta();

    /// The FACTS table: offsets, vocabs and multipliers from the owner's file.
    static PleTableMeta facts();

    /// Real byte offset of row 0; data_start + tensor_offset.
    int64_t file_offset() const { return data_start + tensor_offset; }
    /// The stride of one row in bytes, from `row_bytes` when set, else from type and head_dim.
    int64_t stride() const { return row_bytes > 0 ? row_bytes : ple_row_bytes_for(type, head_dim); }
};

// --------------------------------------------------------------------------------------------------- hash
/// The n-gram hash: mixed = ctx[0]*m[0] ^ ctx[1]*m[1] (and ^ ctx[2]*m[2] for the trigram).  Every product
/// wraps modulo 2^64, which is intended; the first term is an assignment, the rest are XORed in.
uint64_t ple_hash(const int64_t* ctx, const uint64_t* mult, int n);

/// The `meta.n_head` row ids for one token and its predecessors.  Passing a predecessor below 0 means
/// "absent" (start of a sequence); it is replaced by EOS.  The EOS cut propagates forward: an EOS at t-1
/// makes both t-1 and t-2 EOS, because the cut is evaluated before the value is stored.  The token's own
/// EOS id does not cut its own context.  Out is head-slowest: bigram heads first, then the trigram.
void ple_rows_for_context(const PleTableMeta& meta, int32_t tok, int32_t prev1, int32_t prev2, uint32_t* out);

/// The unique 4 KiB pages `rows` name, in the order the gather first needs them: a page that recurs keeps
/// its first position, and a straddling row names two pages.  The prompt prefault walks this list, so the
/// pages of the first batch are touched first.  A sort would put the earliest-needed page wherever its
/// number fell; this is the order the gather's own row list implies.  Pure host code, no I/O.
void ple_first_touch_pages(const PleTableMeta& meta, const uint32_t* rows, size_t n,
                           std::vector<uint64_t>& pages);

// --------------------------------------------------------------------------------------- prefetch ring
/// The adaptive prefetch ring (HYPER_PLE_PREFETCH_ADAPT).  Off unless armed: unset (or "0") leaves the
/// shipped fixed ring, which queues every page a decode token names.  When armed it caps how many pages the
/// ring issues for one token and refuses a page that just missed twice in a row.  It keeps only its own depth,
/// token clock and cold ring; the accuracy it follows is the reader's own cache_hits/cache_misses, never a
/// second counter set.  Pure host state, one thread owns it, and nothing here can fail a gather.
class PlePrefetchRing {
public:
    static constexpr int kMinDepth = 1;
    static constexpr int kMaxDepth = 8;
    static constexpr int kRefreshTokens = 256;  ///< the depth is recomputed at most once per this many tokens
    static constexpr int kColdTokens = 32;      ///< a page cold after two misses stays out this long
    static constexpr int kColdSlots = 32;       ///< the small ring of cold pages

    PlePrefetchRing();

    /// True when HYPER_PLE_PREFETCH_ADAPT was set at construction (read once).
    bool armed() const { return armed_; }
    /// The current page depth, 1..8.  Only meaningful while armed; disarmed keeps the shipped fixed path.
    int depth() const { return depth_; }
    /// The ring's own token clock, advanced by observe().
    int64_t clock() const { return clock_; }
    /// True when the request is running out: fewer remaining tokens than the ring holds (depth).
    bool draining() const { return remaining_ >= 0 && remaining_ < depth_; }
    /// Whether the ring should issue a prefetch at all right now.
    bool wants() const { return armed_ && depth_ > 0 && !draining(); }

    /// Records one window: the pages one token names, and the reader's own hit/miss counters.  The depth is
    /// recomputed from accuracy = hits/(hits+misses) at most once per kRefreshTokens tokens of progress.
    void observe(uint64_t hits, uint64_t misses, int pages_per_token, int64_t tokens_done);

    /// Admission for one page at the ring's clock: false while the page is cold.
    bool admit(uint64_t page) const;
    /// Records one page's outcome at the ring's clock: a hit clears it; a second miss in a row makes it cold.
    void note_page(uint64_t page, bool hit);

    /// The request's remaining tokens; fewer than the ring holds stops new prefetches.
    void note_remaining(int64_t n);

private:
    struct Cold {
        uint64_t page = 0;
        int miss = 0;       ///< consecutive misses; 0 marks an empty slot
        int64_t until = 0;  ///< the token clock a cold page may return
    };
    bool armed_ = false;
    bool have_ = false;                ///< a depth has been computed at least once
    int depth_ = kMaxDepth;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    int64_t clock_ = 0;
    int64_t last_refresh_ = 0;
    int64_t remaining_ = -1;           ///< -1: unknown, never drains
    Cold cold_[kColdSlots];
    int cold_next_ = 0;
};

// ------------------------------------------------------------------------------------------------- decode
/// The FACTS file's row: IQ4_NL, `head_dim` values in 18-byte blocks.  Kept for a direct IQ4_NL test.
void ple_decode_iq4_nl_row(const uint8_t row[kPleRowBytes], float out[kPleHeadDim]);

// ------------------------------------------------------------------------------------------------- reader
/// A self-contained row reader for the table.  It never reads the file whole and never copies it into RAM:
/// either the OS file cache over a read-only mapping (opt-in; rows are copied out of the view, and a
/// miss is a page fault the kernel can satisfy from RAM or from the device and can evict) or, with
/// HYPER_PLE_MMAP=0, one 4096-byte positioned read (two when the row straddles a page) per missing row,
/// through an I/O completion port on Windows (FILE_FLAG_NO_BUFFERING | OVERLAPPED | RANDOM_ACCESS) and a
/// plain pread on other systems (O_DIRECT first, buffered pread as the fallback).  In the positioned path
/// every read length is a multiple of 4096 and every buffer is page aligned, and up to kPlePagesInFlight
/// pages are submitted before the first is awaited, so one gather's rows do not serialise; ahead() extends
/// that over the next call.  A batch that misses its deadline closes the port, reopens the file buffered
/// into a fresh, empty queue, and is retried once; last_error() carries the reason a read failed.
///
/// In the mapped path a miss is a demand page fault, one at a time unless the gather's pages are queued
/// first; the reader does that with one batched PrefetchVirtualMemory (Windows) or MADV_WILLNEED (Linux)
/// before it copies, so a cold gather waits on a batch instead of a page.  HYPER_PLE_PREFETCH=0 is the
/// control arm and returns the same bytes through the serial fault path.  A prompt read queues the pages of
/// the whole token span with prefault_tokens_async(): the pool hashes 64-token blocks in prompt order and
/// faults each block's unique pages in the order the gather will first need them, so the layer loop starts
/// before the hashing and the first batch's pages are the first touched.
///
/// Cache: raw rows, keyed by the global row id, 8-way set associative with round-robin replacement and no
/// allocation on the read path.  The byte budget is exact and provable: cache_bytes() <= the budget passed
/// to open().  A 4 KiB page is touched once per gather call even when several rows share it.  Invalid rows
/// (a hash bug) are zeroed, counted, and never touch the file.
///
/// Not thread safe: one thread owns a PleTable and calls gather().
class PleTable {
public:
    struct Stats {
        uint64_t bytes_read = 0;    ///< bytes of the table this reader touched (a multiple of 4096)
        uint64_t page_reads = 0;    ///< pages touched: positioned reads issued, or mapped pages copied
        uint64_t cache_hits = 0;    ///< rows served from the row cache
        uint64_t cache_misses = 0;  ///< rows read from the mapping or the device (or zeroed when out of range)
        uint64_t straddles = 0;     ///< rows that crossed a 4096-byte boundary
        uint64_t out_of_range = 0;  ///< rows rejected at runtime (zeroed; logged once by the caller)
        uint64_t prefetch_calls = 0; ///< batched OS prefetch calls issued for mapped misses (HYPER_PLE_PREFETCH)
        uint64_t prefault_pages = 0; ///< pages a prefault touched; per 64-token block on the token form
        uint64_t prefault_tokens = 0; ///< token ids handed to prefault_tokens_async() (mapped backing only)
        uint64_t prefault_first_page = 0; ///< first page the token prefault touched (0 is also a valid page id)
    };

    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// Opens the shard at `path` and checks the table structurally: a decodable type, the 128-value width
    /// this unit gathers, `n_head == (ngram - 1) * heads_per_ngram`, a row that fits one page, a positive
    /// row count, the running-sum head offsets, every head ending at or before `rows`, and the table fitting
    /// its file from row 0.  A mismatch is refused with `err` naming the value found.  When the format or
    /// row count differs from FACTS but is valid, meta.note says so.  `cache_bytes` is rounded down to whole
    /// 8-way sets; 0 disables the cache.
    ///
    /// The backing is the OS page cache over a read-only mapping unless HYPER_PLE_MMAP=0; a mapping the
    /// volume refuses falls back to positioned reads and says so on the log line.  Nothing is ever resident.
    bool open(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err);

    /// open() without the FACTS note, for the synthetic host test.
    bool open_synthetic(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err);

    void close();
    bool is_open() const;
    /// True when rows come from the file mapping (the default); false on the HYPER_PLE_MMAP=0 positioned path.
    bool is_mapped() const;
    const PleTableMeta& meta() const;

    /// The `meta.n_head` row ids for the token at `pos` in `token_ids` (predecessors from the same array;
    /// pos 0 uses EOS for both).  False when pos >= n.
    bool rows_for_token(const int32_t* token_ids, size_t n, size_t pos, uint32_t* out) const;

    /// Decode convenience: explicit token and its two predecessors (below 0 means absent).
    void rows_for_context(int32_t tok, int32_t prev1, int32_t prev2, uint32_t* out) const;

    /// Gathers `n` rows as decoded rows: out[h*head_dim + d], head-slowest, n*head_dim floats.  Rows sharing
    /// a page are read once.  Returns false on an I/O error (stats still count what was read); an out-of-range
    /// row is zeroed and counted, not an error.
    bool gather(const uint32_t* rows, int n, float* out);

    /// The same gather without the decode: n contiguous `stride()`-byte rows, ready for a byte comparison.
    bool gather_raw(const uint32_t* rows, int n, uint8_t* out);

    /// Pre-issues the reads for `rows` on the same object.  On the positioned path it returns without waiting
    /// and the next gather()/gather_raw() reaps the batch into the row cache first, so its own read call
    /// usually finds cache hits; a previous call is drained before a new one and a batch wider than the queue
    /// is read in bounded chunks.  On the mapping it touches the rows now, which faults them into the OS
    /// cache and the row cache.  The cache policy and byte budget are unchanged either way.
    bool ahead(const uint32_t* rows, int n);

    // ------------------------------------------------------------------------------- D3 split read
    // structure from basalt (artifacts/engines/basalt/src/include/basalt/ngram/ple_reader.hpp, the
    // issue/collect split; src/ngram/ple_reader.cpp; src/models/qwen4exp/decode/layer.cpp:1608-1630, issue at
    // the sampler and collect before layer 1).  The rows a token needs are 16 scattered reads that depend on
    // the token, so the only window to hide them is the embedding and layer 0: issue when the token id is
    // known, collect right before the block that consumes the rows.  Their table is 320,001,536 rows of 90
    // bytes for a 160-wide head; ours is 160,003,584 rows of 72 bytes for a 128-wide head.  Shape only.

    /// True when HYPER_QWEN4_PLE_SPLIT was read at open and is not 0/off/no.  It is on by default.  With the split
    /// off, issue()/collect() still work: the old blocking gather runs at issue() and collect() only copies the
    /// floats out, so a caller pays the same read, in the same order, for the same bytes as today.
    bool split_enabled() const;

    /// True when HYPER_QWEN4_PLE_LATENCY was read at open and is not 0/off/no.  It is on by default.  Off is
    /// today's path exactly: the prompt
    /// prefault touches pages and leaves the row cache to the compute thread's gather.  On, the prefault
    /// pool also fills the row cache for each 256-token block it hashes ("warm"), so the layer-1 gather
    /// reads warm rows instead of paying a serial demand fault a page on the compute thread; the prompt
    /// chunk loop in the unit warms the chunk after next one iteration early for the same reason.  It
    /// changes no bytes and no result: warm only fills empty cache slots and the gather still reads
    /// whatever it does not find.  Read once here so no read path touches the environment.
    bool latency_armed() const;

    /// ISSUE: submit the read for `rows` without waiting.  Mapped backing: a page-prefetch hint over the rows'
    /// unique pages (PrefetchVirtualMemory / MADV_WILLNEED); nothing is copied and nothing becomes resident.
    /// Positioned backing: ahead() submits the read batch and returns.  One token in flight per table: a second
    /// issue() before collect() is refused with a named error in last_error() and by returning false.  With the
    /// flag off the blocking gather runs here instead (today's path).
    bool issue(const uint32_t* rows, int n);

    /// COLLECT: wait for and copy out the decoded rows issue() was given, n*head_dim floats, head-slowest.
    /// Mapped backing: copies from the OS file cache, so the wait the split removed is not paid again here.
    /// Positioned backing: gather() reaps the submitted batch first.  Refused with a named error when no issue
    /// is outstanding.  False on an I/O error, as gather().
    bool collect(float* out);

    /// The armed keep-alive interval in ms (0 = disabled).  Read for the test and the report only.
    int keepalive_ms() const;

    /// Faults the pages of `rows` in now, `threads` at a time, on the mapped backing, without copying a byte
    /// and without putting a row in the cache: a prompt pass asks for the whole call's pages once so its
    /// chunks find them resident instead of paying a demand fault a page on this thread.  `threads` <= 1
    /// stays serial.  A no-op on the positioned path (its ahead() already submits a batch) and on a row out of
    /// range.  Advisory: never fails, and never changes what gather() returns.
    void prefault(const uint32_t* rows, size_t n, int threads);

    /// The same, on a small worker pool, returning at once: a prompt read calls it once for the whole token
    /// span, so the pages of later chunks fault in while the earlier ones compute.  The queue is in prompt
    /// order and close() drains it.  A no-op on the positioned path; advisory, like prefault().
    void prefault_async(const uint32_t* rows, size_t n);

    /// The prompt form of prefault_async(): it copies the token ids and returns, and the pool hashes each
    /// 64-token block itself, in prompt order, then faults that block's unique pages.  The caller does no
    /// hashing and no page-list build before the layer loop starts.  Same backing rules and control arm as
    /// prefault_async(); a no-op on the positioned path.  The first block is the first batch's tokens, so
    /// its pages are the first touched.
    void prefault_tokens_async(const int32_t* tokens, size_t n);

    /// Fills the ROW cache for `rows` on the prefault pool, so the next gather(rows) is a pure row-cache
    /// hit instead of a cold page-fault chain on the compute thread.  prefault_async() only touches the
    /// pages; the row cache was filled solely by the gather itself, and the layer-1 gather is the first
    /// caller of a decode token's rows, so it paid ~9-10 page touches (0.3-0.6 ms) a token.
    ///
    /// Safe by construction, and off the compute thread's path: the pool copies each row out of the view
    /// and publishes it only into an EMPTY slot of the 8-way set.  It never evicts a row the current token
    /// needs (a full set is left alone), it never takes a lock the gather takes, and a duplicate is
    /// skipped.  Mapped backing only; the positioned path already batches through ahead().  Advisory:
    /// nothing here can change what gather() returns.  HYPER_PLE_WARM_ROWS=0 is the control arm (today's
    /// behaviour exactly), and HYPER_PLE_PREFAULT=0 keeps it off with the page prefetch it rides on.
    void warm_rows_async(const uint32_t* rows, size_t n);

    /// Blocks until every page queued by prefault_async() or prefault_tokens_async() has been touched, and
    /// every row warm_rows_async() queued has been inserted.  close() calls it.
    void prefault_wait();

    /// The adaptive ring's cancel: the request's remaining tokens.  When fewer remain than the ring holds,
    /// no new decode prefetch is issued (a no-op unless HYPER_PLE_PREFETCH_ADAPT is armed).  Advisory.
    void note_remaining(int64_t n);

    /// The configured bound on positioned reads in flight at once (one page each).
    static constexpr int queue_depth() { return kPlePagesInFlight; }

    const Stats& stats() const;
    void reset_stats();
    /// Why the last gather_raw()/ahead() failed, empty after a success.  Names the lost completion stream,
    /// the byte offset of a failed read, or the reopen error after a recovery could not be made.
    const std::string& last_error() const;

    /// "ple: table streamed from disk, <rows> rows x <dim> <type>, <GiB> GiB, cache <MiB> MiB, mapped,
    /// OS page cache" on the mapped arm (the default), or "... no mapping" on the HYPER_PLE_MMAP=0 positioned
    /// path: the reader's opened geometry, never a constant.  Empty when the table is closed.
    std::string open_line() const;
    /// Prints open_line() once, when HYPER_SUBSYSTEM_LOG is on.  open() calls it for a production table.
    void log_open() const;

    /// The exact byte budget the cache holds (rounds the requested budget down; never exceeds it).
    size_t cache_bytes() const;
    /// Number of cache slots: key (4) + one raw row.
    size_t cache_entries() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;

    /// The one open path; `production` selects the FACTS note.
    bool open_impl(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, bool production,
                   std::string& err);
};

/// The table a production open() left open, or nullptr when the family has none (the host's request summary).
const PleTable* ple_live_table();

/// The PLE shard's place in the memory ledger, in the census's own units: its row count, its MiB, and
/// whether any of it is pinned.  The table is streamed from a read-only mapping and is never resident,
/// so `pinned` is false by construction; the flag is carried so a caller that ever pins the mapping
/// reports it instead of a constant.  Pure host text, no I/O, no clock: one line per load, never a token.
std::string ple_shard_line(const PleTableMeta& m, bool pinned);

/// One request's PLE line from the reader's own counters: pages touched, the bytes they cost, bytes a token
/// and the cache hit share.  Empty when the request read no row, so a family without a table says nothing.
std::string ple_request_line(const PleTable& table, const PleTable::Stats& before, int64_t tokens);

/// One "PLE io" window: the reader's counters over the tokens one printed window names.  Every field is a
/// delta from the previous window, so hits, misses, page_reads and B/token describe the same span.
struct PleWindow {
    uint64_t tokens = 0;
    uint64_t bytes = 0;
    uint64_t page_reads = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
};

/// The per-window delta of two Stats snapshots.  The caller keeps the snapshot the last printed line left and
/// passes it here, so the counters and the byte count share one window boundary.
PleWindow ple_window_delta(const PleTable::Stats& now, const PleTable::Stats& before, uint64_t tokens);

/// The per-window "PLE io:" line from a window's own delta (never cumulative counters, never a request wall).
std::string ple_io_line(const PleWindow& w);

/// Whether the per-window "PLE io" line is due.  A prompt read prints one line a call (n >= 32 rows); a decode
/// step prints one line each 64 tokens.  The old form fired on every call with n > 1, which under MTP is every
/// verify pass (n = 2..4), so an answer wrote a line a token into the log from inside the hot loop.  Host-only
/// and inline so the test pins the rule without a card.
inline bool ple_io_line_due(uint64_t tokens, int n) { return tokens >= 64 || n >= 32; }

}  // namespace hyper::qwen4
