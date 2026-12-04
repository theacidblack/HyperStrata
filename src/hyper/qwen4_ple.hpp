// src/hyper/qwen4_ple.hpp - Qwen4's PLE n-gram table: the 64-bit n-gram hash, the per-token row lookup,
// the row dequantiser, and an unbuffered NVMe row reader with a bounded row cache.  Header-only geometry;
// the reader lives in qwen4_ple.cpp.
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
// 3. Prefill: rows_for_context per position over the ubatch's ids, then gather over the whole row list;
//    pages dedupe.
// 4. Never map the tensor and never read it whole; 256 MiB is the cache default.
// 5. One thread owns the table; gather() is not thread safe and must run on the compute thread.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "subsystem_log.hpp"

namespace strata::poly::qwen4 {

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
inline constexpr int kPlePagesInFlight = 256;       ///< bounded queue: the most positioned reads this reader issues at once
inline constexpr size_t kPleDefaultCacheBytes = size_t(256) << 20;  ///< documented default; see PleTable
inline constexpr bool kPleUsesFileMapping = false;  ///< the reader has no mapping call anywhere
inline constexpr int kPleMaxRowBytes = 4096;        ///< a row must fit one page; two are read when it straddles
inline constexpr int kPleRowBytes = 72;             ///< the FACTS file's stride: 128 values, IQ4_NL blocks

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
/// Refuses a ternary block type and any unknown one, naming it.  Empty string on success.
std::string ple_type_refusal(int type);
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

// ------------------------------------------------------------------------------------------------- decode
/// The FACTS file's row: IQ4_NL, `head_dim` values in 18-byte blocks.  Kept for a direct IQ4_NL test.
void ple_decode_iq4_nl_row(const uint8_t row[kPleRowBytes], float out[kPleHeadDim]);

// ------------------------------------------------------------------------------------------------- reader
/// A self-contained, positioned, unbuffered row reader for the table.  It never maps the file and never
/// reads it whole: one 4096-byte page (two when the row straddles a page) per missing row, through an I/O
/// completion port on Windows (FILE_FLAG_NO_BUFFERING | OVERLAPPED | RANDOM_ACCESS) and a plain pread on
/// other systems (O_DIRECT first, buffered pread as the fallback).  Every read length is a multiple of 4096
/// and every buffer is page aligned.  Up to kPlePagesInFlight pages are submitted before the first is
/// awaited, so one gather's rows do not serialise; ahead() extends that over the next call.
///
/// Cache: raw rows, keyed by the global row id, 8-way set associative with round-robin replacement and no
/// allocation on the read path.  The byte budget is exact and provable: cache_bytes() <= the budget passed
/// to open(), and stats().bytes_read counts every byte requested from the device, so "streamed, not loaded"
/// can be asserted from outside.  A 4 KiB page is fetched once per gather call even when several rows share
/// it.  Invalid rows (a hash bug) are zeroed, counted, and never touch the file.
///
/// Not thread safe: one thread owns a PleTable and calls gather().
class PleTable {
public:
    struct Stats {
        uint64_t bytes_read = 0;    ///< bytes requested from the device (always a multiple of 4096)
        uint64_t page_reads = 0;    ///< positioned reads issued
        uint64_t cache_hits = 0;    ///< rows served from the row cache
        uint64_t cache_misses = 0;  ///< rows read from the device (or zeroed when out of range)
        uint64_t straddles = 0;     ///< rows that crossed a 4096-byte boundary
        uint64_t out_of_range = 0;  ///< rows rejected at runtime (zeroed; logged once by the caller)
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
    bool open(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err);

    /// open() without the FACTS note, for the synthetic host test.
    bool open_synthetic(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err);

    void close();
    bool is_open() const;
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

    /// Pre-issues the positioned reads for `rows` on the same object and returns without waiting.  The next
    /// gather()/gather_raw() reaps them into the row cache first, so its own read call usually finds cache
    /// hits.  A previous call is drained before a new one; a batch wider than the queue is read in bounded
    /// chunks.  The cache policy and byte budget are unchanged, so a full cache evicts by the same rule.
    bool ahead(const uint32_t* rows, int n);

    /// The configured bound on positioned reads in flight at once (one page each).
    static constexpr int queue_depth() { return kPlePagesInFlight; }

    const Stats& stats() const;
    void reset_stats();

    /// "ple: table streamed from disk, <rows> rows x <dim> <type>, <GiB> GiB, cache <MiB> MiB, no mapping":
    /// the reader's opened geometry, never a constant.  Empty when the table is closed.
    std::string open_line() const;
    /// Prints open_line() once, when STRATA_SUBSYSTEM_LOG is on.  open() calls it for a production table.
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

/// One request's PLE line from the reader's own counters: page reads, the bytes they cost, ms a token and
/// the cache hit share.  Empty when the request read no row, so a family without a table says nothing.
std::string ple_request_line(const PleTable& table, const PleTable::Stats& before, int64_t tokens, double ms);

}  // namespace strata::poly::qwen4
