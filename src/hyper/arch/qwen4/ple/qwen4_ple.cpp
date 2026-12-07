// src/hyper/arch/qwen4/ple/qwen4_ple.cpp - see qwen4_ple.hpp.  The hash, the row dequantiser, and the table reader with a
// bounded cache.  The default backing is the OS page cache over a read-only mapping; with
// HYPER_PLE_MMAP=0 the reader issues unbuffered 4 KiB positioned reads instead.  A prompt read hands the
// token ids to a small pool (prefault_tokens_async), which hashes 64-token blocks in prompt order and faults
// their unique pages in the order the gather will first need them; prefault()/prefault_async() are the
// row-list forms, and HYPER_PLE_PREFAULT=0 is the serial control.  The mapped gather otherwise pays a demand
// fault a page, one at a time, on the compute thread.  It never reads the table
// whole and never allocates on a cache miss; the only per-call growth is scratch sized to the largest gather
// seen so far.
//
// A batch whose completion does not arrive within kIoDeadlineMs is not a slow disk: the completion port's
// queue can no longer be trusted, so the reader closes the handle and the port (which discards every
// outstanding completion), reopens the same file buffered into a fresh, empty port, and retries that batch
// once.  The stream is trusted again after the reopen because the old queue is gone; there is no stale
// completion to reap later.  If the retry fails too, the port is abandoned again and the failure is kept in
// last_error() with the byte offset or the lost-stream reason, so the caller can name it.
//
// The record layout is the tensor's own: `meta.type` selects the block geometry and `meta.stride()` the
// bytes a row.  The FACTS 72-byte IQ4_NL row is the default, not a gate.
#include "qwen4_ple.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_set>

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
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hyper::qwen4 {

namespace {

constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;  ///< row ids are below 2^31, so this is a safe sentinel
constexpr int kCacheWays = 8;
constexpr size_t kSlotBytes = 2 * kPlePageBytes;        ///< one read is a page; two are allowed, never more

/// IQ4_NL's 16 signed codes.  Low nibble of qs[j] is element j, high nibble is element j+16.
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// Exact fp16 bits -> f32, including the subnormals (a quant scale may land there).  Local copy: this
/// module is self-contained and must not depend on the inherited PLE reader or its kernel headers.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++s;
            }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

/// Exact bf16 bits -> f32.
float bf16_to_f32(uint16_t h) {
    const uint32_t out = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

/// E4M3FN (as ggml's F8_E4M3 carries): 1 sign, 4 exponent bits biased 7, 3 mantissa bits.  The all-ones
/// exponent with a nonzero mantissa is NaN.  A byte of 0x7F/0xFF is the only NaN the format has.
float f8_e4m3_to_f32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.f : 1.f;
    const int ex = (b >> 3) & 0x0F;
    const int man = b & 0x07;
    if (ex == 0) return sign * (float) man * (1.f / 1024.f);  // subnormal: man * 2^-9
    if (ex == 0x0F) return man == 7 ? NAN : sign * (1.f + (float) man * (1.f / 8.f)) * 256.f;
    const float m = 1.f + (float) man * (1.f / 8.f);
    return sign * m * std::ldexp(1.f, ex - 7);
}

uint16_t read_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

bool host_is_little_endian() {
    const uint16_t probe = 1;
    unsigned char first = 0;
    std::memcpy(&first, &probe, 1);
    return first == 1;
}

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

#if defined(_WIN32)
/// kernel32's PrefetchVirtualMemory (Windows 8+), looked up by name so a build against an older
/// SDK still compiles.  One call queues the reads for a batch of pages, so the faults that follow
/// overlap instead of paying the device's latency once each.
struct MemRange {
    void* VirtualAddress;
    SIZE_T NumberOfBytes;
};
using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, MemRange*, ULONG);
PrefetchFn prefetch_virtual_memory() {
    static const PrefetchFn fn = [] {
        HMODULE k = GetModuleHandleW(L"kernel32.dll");
        if (k == nullptr) return (PrefetchFn) nullptr;
        FARPROC p = GetProcAddress(k, "PrefetchVirtualMemory");
        PrefetchFn out = nullptr;
        // The SDK's prototype for this entry point is gated on _WIN32_WINNT; the address is the same
        // function on every Windows that has it, so copy the pointer rather than reinterpret it (C4191).
        static_assert(sizeof(out) == sizeof(p), "a Win32 function pointer is the size of FARPROC");
        std::memcpy(&out, &p, sizeof out);
        return out;
    }();
    return fn;
}
#endif

}  // namespace

// -------------------------------------------------------------------------------------------------- formats
const char* ple_type_name(int type) {
    switch (type) {
        case kPleF32: return "F32";
        case kPleF16: return "F16";
        case kPleQ4_0: return "Q4_0";
        case kPleQ5_0: return "Q5_0";
        case kPleQ5_1: return "Q5_1";
        case kPleQ8_0: return "Q8_0";
        case kPleIQ4_NL: return "IQ4_NL";
        case kPleBF16: return "BF16";
        case kPleTQ1_0: return "TQ1_0";
        case kPleTQ2_0: return "TQ2_0";
        case kPleF8_E4M3: return "F8_E4M3";
        default: return "unknown";
    }
}

int ple_block_values(int type) {
    switch (type) {
        case kPleF32:
        case kPleF16:
        case kPleBF16:
        case kPleF8_E4M3: return 1;
        case kPleQ4_0:
        case kPleQ5_0:
        case kPleQ5_1:
        case kPleQ8_0:
        case kPleIQ4_NL: return 32;
        default: return 0;
    }
}

int ple_block_bytes(int type) {
    switch (type) {
        case kPleF32: return 4;
        case kPleF16: return 2;
        case kPleBF16: return 2;
        case kPleF8_E4M3: return 1;
        case kPleQ4_0: return 18;
        case kPleQ5_0: return 22;
        case kPleQ5_1: return 24;
        case kPleQ8_0: return 34;
        case kPleIQ4_NL: return 18;
        default: return 0;
    }
}

std::string ple_type_refusal(int type) {
    if (type == kPleTQ1_0 || type == kPleTQ2_0) {
        return std::string("qwen4 ple: tensor type ") + std::to_string(type) + " (" + ple_type_name(type) +
               ") is a ternary block type; the engine refuses ternary rows and cannot serve this table";
    }
    if (ple_block_values(type) == 0) {
        return std::string("qwen4 ple: tensor type ") + std::to_string(type) + " (" + ple_type_name(type) +
               ") is not a row format this reader decodes (F32 F16 BF16 F8_E4M3 Q4_0 Q5_0 Q5_1 Q8_0 IQ4_NL)";
    }
    return {};
}

int64_t ple_row_bytes_for(int type, int64_t dim) {
    const int bv = ple_block_values(type);
    if (bv <= 0 || dim <= 0 || dim % bv != 0) return 0;
    return dim / bv * (int64_t) ple_block_bytes(type);
}

bool ple_dequant_row(int type, const uint8_t* row, int dim, float* out) {
    const int bv = ple_block_values(type);
    if (bv <= 0 || row == nullptr || out == nullptr || dim <= 0 || dim % bv != 0) return false;
    if (type == kPleF32) {
        std::memcpy(out, row, (size_t) dim * 4);
        return true;
    }
    const int blocks = dim / bv;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + (size_t) b * (size_t) ple_block_bytes(type);
        float* o = out + (size_t) b * (size_t) bv;
        switch (type) {
            case kPleF16:
                o[0] = f16_to_f32(read_u16(blk));
                break;
            case kPleBF16:
                o[0] = bf16_to_f32(read_u16(blk));
                break;
            case kPleF8_E4M3:
                o[0] = f8_e4m3_to_f32(blk[0]);
                break;
            case kPleQ8_0: {
                const float d = f16_to_f32(read_u16(blk));
                const int8_t* qs = (const int8_t*) (blk + 2);
                for (int j = 0; j < 32; ++j) o[j] = (float) qs[j] * d;
                break;
            }
            case kPleQ4_0: {
                const float d = f16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    o[j] = (float) ((int) (qs[j] & 0x0F) - 8) * d;
                    o[j + 16] = (float) ((int) (qs[j] >> 4) - 8) * d;
                }
                break;
            }
            case kPleQ5_0: {
                const float d = f16_to_f32(read_u16(blk));
                const uint8_t* qh = blk + 2;
                const uint8_t* qs = blk + 6;
                const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                                   ((uint32_t) qh[3] << 24);
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
                    const int x1 = (int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
                    o[j] = (float) (x0 - 16) * d;
                    o[j + 16] = (float) (x1 - 16) * d;
                }
                break;
            }
            case kPleQ5_1: {
                const float d = f16_to_f32(read_u16(blk));
                const float m = f16_to_f32(read_u16(blk + 2));
                const uint8_t* qh = blk + 4;
                const uint8_t* qs = blk + 8;
                const uint32_t h = (uint32_t) qh[0] | ((uint32_t) qh[1] << 8) | ((uint32_t) qh[2] << 16) |
                                   ((uint32_t) qh[3] << 24);
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int) (qs[j] & 0x0F) | (int) (((h >> j) & 1u) << 4);
                    const int x1 = (int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
                    o[j] = (float) x0 * d + m;
                    o[j + 16] = (float) x1 * d + m;
                }
                break;
            }
            case kPleIQ4_NL: {
                const float d = f16_to_f32(read_u16(blk));
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    o[j] = d * (float) kIq4Nl[qs[j] & 0x0F];
                    o[j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
                }
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

// --------------------------------------------------------------------------------------------------- hash
uint64_t ple_hash(const int64_t* ctx, const uint64_t* mult, int n) {
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ple_rows_for_context(const PleTableMeta& meta, int32_t tok, int32_t prev1, int32_t prev2, uint32_t* out) {
    int64_t ctx[kPleMaxNgram];
    ctx[0] = tok;
    const int32_t prev[2] = {prev1, prev2};
    bool cut = false;
    for (int s = 1; s < meta.ngram; ++s) {
        // Both the value and the cut are evaluated against the same predecessor, and the cut is evaluated
        // first, so an EOS at t-1 replaces t-1 AND t-2 with EOS.  Store, then cut, is one token too much.
        const int32_t p = cut ? -1 : (s <= 2 ? prev[s - 1] : -1);
        cut = cut || p < 0 || p == meta.eos;
        ctx[s] = cut ? meta.eos : p;
    }
    for (int n = 2; n <= meta.ngram; ++n) {
        const uint64_t mixed = ple_hash(ctx, meta.mult, n);
        const int base = (n - 2) * meta.heads_per_ngram;
        for (int g = 0; g < meta.heads_per_ngram; ++g) {
            const int h = base + g;
            if (h >= meta.n_head) break;
            const int64_t v = meta.head_vocab[h] > 0 ? meta.head_vocab[h] : 1;
            out[h] = (uint32_t) ((int64_t) (mixed % (uint64_t) v) + meta.head_offset[h]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ pages
void ple_first_touch_pages(const PleTableMeta& meta, const uint32_t* rows, size_t n,
                           std::vector<uint64_t>& pages) {
    pages.clear();
    if (rows == nullptr || n == 0) return;
    const int64_t stride = meta.stride(), row0 = meta.file_offset();
    const uint64_t row_count = (uint64_t) meta.rows;
    pages.reserve(n);
    // Dedupe while keeping the first position a page appeared: the gather walks the rows in this same
    // order, so the earliest-needed pages are the first the pool touches.  A sort would lose that order.
    std::unordered_set<uint64_t> seen;
    seen.reserve(n * 2 + 1);
    const auto add = [&](uint64_t page) {
        if (seen.insert(page).second) pages.push_back(page);
    };
    for (size_t i = 0; i < n; ++i) {
        const uint64_t r = rows[i];
        if (r >= row_count) continue;   // gather() zeroes it; there is nothing to read
        const uint64_t off = (uint64_t) (row0 + (int64_t) r * stride);
        const uint64_t first = off / (uint64_t) kPlePageBytes;
        const uint64_t last = (off + (uint64_t) stride - 1) / (uint64_t) kPlePageBytes;
        add(first);
        if (last != first) add(last);
    }
}

// ------------------------------------------------------------------------------------------------- decode
void ple_decode_iq4_nl_row(const uint8_t row[kPleRowBytes], float out[kPleHeadDim]) {    ple_dequant_row(kPleIQ4_NL, row, kPleHeadDim, out);
}

// --------------------------------------------------------------------------------------------------- meta
PleTableMeta::PleTableMeta() {
    for (int i = 0; i < kPleHeads; ++i) {
        head_offset[i] = kPleHeadOffsets[i];
        head_vocab[i] = kPleHeadVocabs[i];
    }
    for (int i = kPleHeads; i < kPleMaxHeads; ++i) {
        head_offset[i] = 0;
        head_vocab[i] = 0;
    }
}

PleTableMeta PleTableMeta::facts() { return PleTableMeta(); }

namespace {

/// Structural checks every open must pass.  `production` adds the FACTS comparison, which only sets a note:
/// a different but valid table still loads.  Each refusal names the field and the value found.
bool validate_meta(PleTableMeta& m, bool production, std::string& err) {
    const std::string type_err = ple_type_refusal(m.type);
    if (!type_err.empty()) {
        err = type_err;
        return false;
    }
    if (m.head_dim <= 0) {
        err = "qwen4 ple: head width " + std::to_string(m.head_dim) + " is not positive";
        return false;
    }
    if (m.head_dim != kPleHeadDim) {
        err = "qwen4 ple: head width " + std::to_string(m.head_dim) + " is not the " +
              std::to_string(kPleHeadDim) + " values this unit gathers";
        return false;
    }
    const int64_t stride = m.stride();
    if (stride <= 0) {
        err = "qwen4 ple: a row of " + std::to_string(m.head_dim) + " values in " + ple_type_name(m.type) +
              " is not a whole number of blocks";
        return false;
    }
    if (stride > kPleMaxRowBytes) {
        err = "qwen4 ple: a row is " + std::to_string(stride) + " bytes in " + ple_type_name(m.type) +
              ", past the " + std::to_string(kPleMaxRowBytes) + "-byte page this reader serves";
        return false;
    }
    if (m.n_head < 1 || m.n_head > kPleMaxHeads) {
        err = "qwen4 ple: " + std::to_string(m.n_head) + " heads, not 1 to " + std::to_string(kPleMaxHeads);
        return false;
    }
    if (m.ngram < 2 || m.ngram > kPleMaxNgram) {
        err = "qwen4 ple: n-gram size " + std::to_string(m.ngram) + " is not 2 to " +
              std::to_string(kPleMaxNgram);
        return false;
    }
    if (m.heads_per_ngram < 1 || (int64_t) (m.ngram - 1) * m.heads_per_ngram != m.n_head) {
        const int64_t expected = (int64_t) (m.ngram - 1) * m.heads_per_ngram;
        err = "qwen4 ple: " + std::to_string(m.n_head) + " heads declared, but " +
              std::to_string(m.ngram) + " n-grams of " + std::to_string(m.heads_per_ngram) + " heads is " +
              std::to_string(expected);
        return false;
    }
    if (m.rows <= 0) {
        err = "qwen4 ple: table row count " + std::to_string(m.rows) + " is not positive";
        return false;
    }
    if (m.eos < 0) {
        err = "qwen4 ple: EOS token id " + std::to_string(m.eos) + " is negative";
        return false;
    }
    for (int i = 0; i < m.ngram; ++i) {
        if (m.mult[i] == 0) {
            err = "qwen4 ple: layer multiplier " + std::to_string(i) + " is zero";
            return false;
        }
    }
    int64_t running = 0;
    for (int h = 0; h < m.n_head; ++h) {
        if (m.head_vocab[h] <= 0) {
            err = "qwen4 ple: head " + std::to_string(h) + " vocab size " + std::to_string(m.head_vocab[h]) +
                  " is not positive";
            return false;
        }
        if (m.head_offset[h] != running) {
            err = "qwen4 ple: head_offset[" + std::to_string(h) + "] is " + std::to_string(m.head_offset[h]) +
                  ", not the running sum " + std::to_string(running);
            return false;
        }
        running += m.head_vocab[h];
        if (running > m.rows) {
            err = "qwen4 ple: head " + std::to_string(h) + " ends at row " + std::to_string(running) +
                  ", past the table's " + std::to_string(m.rows) + " rows";
            return false;
        }
    }
    if (m.rows > (std::numeric_limits<int64_t>::max() - m.file_offset()) / stride) {
        err = "qwen4 ple: " + std::to_string(m.rows) + " rows of " + std::to_string(stride) +
              " bytes overflow the file offset";
        return false;
    }
    if (production) {
        // The FACTS shape is only an expectation.  A valid table of another shape loads, and the note is
        // what the caller logs.  Nothing here refuses on a literal.
        std::string& note = m.note;
        note.clear();
        auto differ = [&](const std::string& what) {
            if (!note.empty()) note += "; ";
            note += what;
        };
        if (m.rows != kPleRows) differ("table rows " + std::to_string(m.rows) + " (FACTS " + std::to_string(kPleRows) + ")");
        if (m.type != kPleIQ4_NL) differ(std::string("row type ") + ple_type_name(m.type) + " (FACTS IQ4_NL)");
        if (stride != kPleRowBytes) differ("row stride " + std::to_string(stride) + " bytes (FACTS 72)");
        if (m.n_head != kPleHeads) differ(std::to_string(m.n_head) + " heads (FACTS 16)");
    }
    return true;
}

void* alloc_page_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, kPlePageBytes, bytes) == 0 ? p : nullptr;
#endif
}

void free_page_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

}  // namespace

// The one production table this process opened, for the host's per-request summary.  Synthetic opens stay out.
static PleTable* g_live_table = nullptr;

// -------------------------------------------------------------------------------------------------- reader
struct PleTable::Impl {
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

    /// Every unique page a row list names, in the order first needed (a straddling row names two).
    void page_list(const uint32_t* rows, size_t n, std::vector<uint64_t>& pages) {
        ple_first_touch_pages(meta, rows, n, pages);
    }

    void touch_page(uint64_t page) const {
        (void) *(const volatile uint8_t*) (map_base + page * (uint64_t) kPlePageBytes);
    }

    void pf_worker() {
        std::vector<int32_t> block;       // this block's token ids, copied under the lock
        std::vector<uint32_t> rows;       // this block's row ids
        std::vector<uint64_t> pages;      // this block's unique pages, first touch first
        for (;;) {
            bool tokens = false;
            size_t a = 0, b = 0;
            size_t tok_start = 0;
            {
                std::unique_lock<std::mutex> lk(pf_m);
                pf_cv.wait(lk, [&] {
                    return pf_quit || (pf_tok_on && pf_tok_next < pf_tokens.size()) || pf_next < pf_pages.size();
                });
                if (pf_quit) return;
                if (pf_tok_on && pf_tok_next < pf_tokens.size()) {
                    tokens = true;
                    a = pf_tok_next;
                    tok_start = a;
                    b = std::min(pf_tokens.size(), a + 64);
                    pf_tok_next = b;
                    ++pf_tok_outstanding;
                    // Two predecessors steer the first rows of the block; copy them too, under the lock, so
                    // an append by a later request can never move the vector while this block is hashed.
                    const size_t from = a >= 2 ? a - 2 : 0;
                    block.assign(pf_tokens.begin() + (std::ptrdiff_t) from,
                                 pf_tokens.begin() + (std::ptrdiff_t) b);
                    a -= from;
                    b -= from;
                } else {
                    a = pf_next;
                    b = std::min(pf_pages.size(), a + 64);
                    pf_next = b;
                    ++pf_page_outstanding;
                }
            }
            uint64_t touched = 0;
            uint64_t first_page = 0;
            bool have_first = false;
            if (tokens) {
                const size_t count = b - a;
                const int nhead = meta.n_head;
                rows.resize(count * (size_t) nhead);
                for (size_t i = 0; i < count; ++i) {
                    const size_t t = a + i;
                    const int32_t tok = block[t];
                    const int32_t p1 = t >= 1 ? block[t - 1] : -1;
                    const int32_t p2 = t >= 2 ? block[t - 2] : -1;
                    ple_rows_for_context(meta, tok, p1, p2, rows.data() + i * (size_t) nhead);
                }
                page_list(rows.data(), rows.size(), pages);
                if (tok_start == 0 && !pages.empty()) {
                    first_page = pages.front();
                    have_first = true;
                }
                for (uint64_t page : pages) touch_page(page);
                touched = (uint64_t) pages.size();
            } else {
                for (size_t i = a; i < b; ++i) touch_page(pf_pages[i]);
                touched = (uint64_t) (b - a);
            }
            {
                std::lock_guard<std::mutex> lk(pf_m);
                if (tokens) {
                    stats.prefault_pages += touched;   // the rows paths count on their caller
                    if (have_first && stats.prefault_first_page == 0) stats.prefault_first_page = first_page;
                    pf_tokens_done += (uint64_t) (b - a);
                    if (pf_tok_outstanding > 0) --pf_tok_outstanding;
                } else if (pf_page_outstanding > 0) {
                    --pf_page_outstanding;
                }
                pf_pages_seen += touched;
                const bool tok_drained = !pf_tok_on || (pf_tok_next >= pf_tokens.size() && pf_tok_outstanding == 0);
                const bool page_drained = pf_next >= pf_pages.size() && pf_page_outstanding == 0;
                if (tok_drained && page_drained && pf_log) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - pf_t0)
                                          .count();
                    std::fprintf(stderr,
                                 "hyper: qwen4exp: PLE prefault: %llu tokens, %llu pages touched, %.1f ms "
                                 "pool wall\n",
                                 (unsigned long long) pf_tokens_done, (unsigned long long) pf_pages_seen, ms);
                    pf_log = false;
                }
            }
            pf_cv.notify_all();   // prefault_wait() may be watching the queues drain
        }
    }

    void pf_stop() {
        {
            std::lock_guard<std::mutex> lk(pf_m);
            pf_quit = true;
        }
        pf_cv.notify_all();
        for (std::thread& th : pf_pool) th.join();
        pf_pool.clear();
        pf_pages.clear();
        pf_next = 0;
        pf_tokens.clear();
        pf_tok_next = 0;
        pf_tok_on = false;
        pf_tok_outstanding = 0;
        pf_page_outstanding = 0;
    }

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

    /// Opens the shard for the default backing and maps it read-only.  The view is the OS file cache: it is
    /// never a resident copy, and the kernel evicts its pages under pressure.  Sets file_size.
    bool open_map(std::string& err) {
        const int need = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (need <= 0) {
            err = "qwen4 ple: cannot convert the table path";
            return false;
        }
        wpath.assign((size_t) need, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), need);
        wpath.resize((size_t) need - 1);

        map_file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (map_file == INVALID_HANDLE_VALUE) {
            err = "cannot open for mapping (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(map_file, &sz)) {
            err = "cannot size the mapping (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        file_size = (uint64_t) sz.QuadPart;
        map_obj = CreateFileMappingW(map_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map_obj == nullptr) {
            err = "CreateFileMapping failed (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        map_base = (const uint8_t*) MapViewOfFile(map_obj, FILE_MAP_READ, 0, 0, 0);
        if (map_base == nullptr) {
            err = "MapViewOfFile failed (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
    }

    void close_map() {
        if (map_base != nullptr) UnmapViewOfFile(map_base);
        map_base = nullptr;
        if (map_obj != nullptr) CloseHandle(map_obj);
        map_obj = nullptr;
        if (map_file != INVALID_HANDLE_VALUE) CloseHandle(map_file);
        map_file = INVALID_HANDLE_VALUE;
    }

    bool open_file(const std::string& path, bool unbuffered, std::string& err) {
        const int need = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (need <= 0) {
            err = "qwen4 ple: cannot convert the table path";
            return false;
        }
        wpath.assign((size_t) need, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), need);
        wpath.resize((size_t) need - 1);

        DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        if (unbuffered) flags |= FILE_FLAG_NO_BUFFERING;
        file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            err = "qwen4 ple: cannot open " + path + " (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        port = CreateIoCompletionPort(file, nullptr, 0, 1);
        if (port == nullptr) {
            err = "qwen4 ple: cannot make an I/O completion port (Windows error " +
                  std::to_string(GetLastError()) + ")";
            CloseHandle(file);
            file = INVALID_HANDLE_VALUE;
            return false;
        }
        return true;
    }

    void close_file() {
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        file = INVALID_HANDLE_VALUE;
        if (port != nullptr) CloseHandle(port);
        port = nullptr;
    }

    bool read_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
        if (fault_fires()) {
            err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                  " ms; the completion stream is lost";
            io_lost = true;
            return false;
        }
        int submitted = 0;
        bool failed = false;
        for (int i = 0; i < count; ++i) {
            Slot& s = slots[(size_t) i];
            std::memset(&s.ov, 0, sizeof s.ov);
            s.len = lens[i];
            s.ov.Offset = (DWORD) (offs[i] & 0xFFFFFFFFull);
            s.ov.OffsetHigh = (DWORD) (offs[i] >> 32);
            if (!ReadFile(file, (uint8_t*) buf_mem + (size_t) i * kSlotBytes, lens[i], nullptr, &s.ov)) {
                const DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) {
                    err = "qwen4 ple: read failed at byte " + std::to_string(offs[i]) +
                          " (Windows error " + std::to_string(e) + ")";
                    failed = true;
                    break;
                }
            }
            ++submitted;
        }
        for (int i = 0; i < submitted; ++i) {
            DWORD got = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &got, &key, &ov, kIoDeadlineMs);
            if (ov == nullptr) {
                if (!failed) err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                                   " ms; the completion stream is lost";
                io_lost = true;
                failed = true;
                break;   // do not keep waiting: the port holds no completion for the rest of this batch
            }
            Slot* s = reinterpret_cast<Slot*>(ov);
            if (!ok || got != s->len) {
                if (!failed)
                    err = "qwen4 ple: short or failed read at byte " + std::to_string(s->ov.Offset) + " (" +
                          std::to_string(got) + " of " + std::to_string(s->len) + " bytes)";
                failed = true;
            }
        }
        return !failed;
    }

    /// Issues up to `count` reads without waiting.  Returns how many were submitted; on a hard error `err`
    /// names the offset and the already-submitted reads are left for wait_batch() to reap.
    int submit_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
        int submitted = 0;
        for (int i = 0; i < count; ++i) {
            Slot& s = slots[(size_t) i];
            std::memset(&s.ov, 0, sizeof s.ov);
            s.len = lens[i];
            s.ov.Offset = (DWORD) (offs[i] & 0xFFFFFFFFull);
            s.ov.OffsetHigh = (DWORD) (offs[i] >> 32);
            if (!ReadFile(file, (uint8_t*) buf_mem + (size_t) i * kSlotBytes, lens[i], nullptr, &s.ov)) {
                const DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) {
                    err = "qwen4 ple: read failed at byte " + std::to_string(offs[i]) +
                          " (Windows error " + std::to_string(e) + ")";
                    break;
                }
            }
            ++submitted;
        }
        return submitted;
    }

    /// Waits for `count` completions submitted by submit_batch() and checks each length.
    bool wait_batch(int count, std::string& err) {
        if (fault_fires()) {
            err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                  " ms; the completion stream is lost";
            io_lost = true;
            return false;
        }
        bool failed = false;
        for (int i = 0; i < count; ++i) {
            DWORD got = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &got, &key, &ov, kIoDeadlineMs);
            if (ov == nullptr) {
                if (!failed) err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                                   " ms; the completion stream is lost";
                io_lost = true;
                failed = true;
                break;
            }
            Slot* s = reinterpret_cast<Slot*>(ov);
            if (!ok || got != s->len) {
                if (!failed)
                    err = "qwen4 ple: short or failed read at byte " + std::to_string(s->ov.Offset) + " (" +
                          std::to_string(got) + " of " + std::to_string(s->len) + " bytes)";
                failed = true;
            }
        }
        return !failed;
    }
#else
    int fd = -1;

    /// Opens the shard for the default backing and maps it read-only.  The view is the OS file cache: it is
    /// never a resident copy, and the kernel evicts its pages under pressure.  Sets file_size.
    bool open_map(std::string& err) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open for mapping (errno " + std::to_string(errno) + ")";
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            err = "cannot size the mapping (errno " + std::to_string(errno) + ")";
            return false;
        }
        file_size = (uint64_t) st.st_size;
        void* p = ::mmap(nullptr, (size_t) file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed (errno " + std::to_string(errno) + ")";
            map_base = nullptr;
            return false;
        }
        map_base = (const uint8_t*) p;
        return true;
    }

    void close_map() {
        if (map_base != nullptr) ::munmap((void*) map_base, (size_t) file_size);
        map_base = nullptr;
    }

    /// No completion port: pread the batch now.  The queue depth still bounds one batch; there is no
    /// cross-call overlap on this platform, but ahead() keeps the same contract.
    int submit_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
        for (int i = 0; i < count; ++i) {
            uint8_t* dst = (uint8_t*) buf_mem + (size_t) i * kSlotBytes;
            size_t done = 0;
            while (done < lens[i]) {
                const ssize_t n = ::pread(fd, dst + done, lens[i] - done, (off_t) (offs[i] + done));
                if (n <= 0) {
                    err = "qwen4 ple: read failed at byte " + std::to_string(offs[i] + done) +
                          " (errno " + std::to_string(errno) + ")";
                    return i;
                }
                done += (size_t) n;
            }
        }
        return count;
    }

    bool wait_batch(int, std::string&) { return true; }

    bool open_file(const std::string& path, bool direct, std::string& err) {
        int flags = O_RDONLY;
#if defined(O_DIRECT)
        if (direct) flags |= O_DIRECT;
#endif
        fd = ::open(path.c_str(), flags);
        if (fd < 0) {
            err = "qwen4 ple: cannot open " + path + " (errno " + std::to_string(errno) + ")";
            return false;
        }
        return true;
    }

    void close_file() {
        if (fd >= 0) ::close(fd);
        fd = -1;
    }

    bool read_batch(const uint64_t* offs, const uint32_t* lens, int count, std::string& err) {
        if (fault_fires()) {
            err = "qwen4 ple: a read did not complete in " + std::to_string(kIoDeadlineMs) +
                  " ms; the completion stream is lost";
            io_lost = true;
            return false;
        }
        for (int i = 0; i < count; ++i) {
            uint8_t* dst = (uint8_t*) buf_mem + (size_t) i * kSlotBytes;
            size_t done = 0;
            while (done < lens[i]) {
                const ssize_t n = ::pread(fd, dst + done, lens[i] - done, (off_t) (offs[i] + done));
                if (n <= 0) {
                    err = "qwen4 ple: read failed at byte " + std::to_string(offs[i] + done) +
                          " (errno " + std::to_string(errno) + ")";
                    return false;
                }
                done += (size_t) n;
            }
        }
        return true;
    }
#endif

    /// Abandons the read handle and its completion port.  Closing the port discards every outstanding
    /// completion, so the old, untrusted queue can never hand a stale entry to a later batch.  The table
    /// stays closed to batches (io_lost) until recover_stream() opens a fresh queue.
    void abandon_stream() {
        close_file();
        ahead_inflight = false;
        ahead_submitted = 0;
        io_lost = true;
    }

    /// The one recovery primitive for a batch whose stream died (a deadline, or the injected test fault).
    /// A port that missed a completion cannot be trusted again, so this closes the handle and the port
    /// (abandoning the old queue) and reopens the same file buffered into a fresh, empty port.  The stream
    /// is trustworthy again after the reopen because no completion from the old queue exists any more.
    /// The caller retries its own batch once.  On failure io_lost stays set and `err` names the reopen error.
    bool recover_stream(std::string& err) {
        abandon_stream();
        std::string open_err;
        if (!open_file(path, false, open_err)) {
            err = "qwen4 ple: reopening the table after a lost completion failed: " + open_err;
            return false;
        }
        io_lost = false;
        return true;
    }

    /// The test hook (HYPER_QWEN4_PLE_FAULT), armed once after open so the probe is not the injected
    /// batch: a batch wait returns without waiting and marks the stream lost, exactly as a real deadline
    /// does.  Mode 1 fires on the first batch only; mode 2 fires on every batch, so the retry fails too.
    /// Unset costs one integer test, and the environment is read once at open, never per call.
    bool fault_fires() {
        if (!fault_pending || fault_mode == 0) return false;
        if (fault_mode == 1) fault_pending = false;  // one lost batch; the recovery retry then runs for real
        return true;
    }

    /// One 4 KiB positioned read used at open to learn whether the volume accepts unbuffered I/O, and to
    /// settle the completion stream before the first token.  A failed read is recovered once and retried.
    bool probe(std::string& err) {
        const uint64_t off = file_size >= kPlePageBytes ? file_size - kPlePageBytes : 0;
        const uint32_t len = (uint32_t) std::min<uint64_t>(kPlePageBytes, file_size);
        if (read_batch(&off, &len, 1, err)) {
            err.clear();
            return true;
        }
        if (!recover_stream(err)) return false;
        if (!read_batch(&off, &len, 1, err)) return false;
        err.clear();
        return true;
    }

    void cache_init(size_t budget_bytes) {
        // The set count is the whole budget over one set's eight entries.  No rounding: the index is mixed and
        // taken modulo the count, so a budget that is not a power of two still buys every byte of cache.  A
        // mask over the row's low bits was the older rule, and it both rounded the budget down (256 MiB of
        // request bought 152 MiB of cache) and piled a bigram row and its trigram neighbours, whose ids differ
        // by a head offset, into the same set.
        const size_t sets = budget_bytes / (entry_bytes() * (size_t) kCacheWays);
        nsets = (int) std::min<size_t>(sets, (size_t) 0x7fffffff);
        const size_t slots_n = (size_t) nsets * kCacheWays;
        keys.assign(slots_n, kEmptyKey);
        raw.assign(slots_n * (size_t) stride(), 0);
        rr.assign((size_t) nsets, 0);
        cache_budget_used = slots_n * entry_bytes();
    }

    /// The set a row lands in: a multiplicative mix, then the modulo.  The reference reader hashes the same way
    /// (`ple_reader.cpp`, its RowCache); the mix matters because the head offsets make neighbouring row ids
    /// collide under a plain mask.
    size_t set_of(uint32_t row) const {
        uint32_t h = row * 2654435761u;
        h ^= h >> 16;
        return (size_t) (h % (uint32_t) nsets);
    }

    bool cache_get(uint32_t row, uint8_t* dst) const {
        if (nsets == 0) return false;
        const size_t base = set_of(row) * kCacheWays;
        for (int w = 0; w < kCacheWays; ++w) {
            if (keys[base + (size_t) w] == row) {
                std::memcpy(dst, raw.data() + (base + (size_t) w) * (size_t) stride(), (size_t) stride());
                return true;
            }
        }
        return false;
    }

    void cache_put(uint32_t row, const uint8_t* src) {
        if (nsets == 0) return;
        const size_t set = set_of(row);
        const size_t base = set * kCacheWays;
        const size_t w = (size_t) rr[set];
        rr[set] = (uint8_t) ((w + 1) % kCacheWays);
        keys[base + w] = row;
        std::memcpy(raw.data() + (base + w) * (size_t) stride(), src, (size_t) stride());
    }

    /// Fills `deps` and `pages` from `rows`, copies cache hits into `stage`, and marks the misses in
    /// `pending`.  The caller has sized stage (n rows) and pending (n).
    void build_requests(const uint32_t* rows, int n) {
        deps.clear();
        pages.clear();
        const int64_t st = stride();
        for (int i = 0; i < n; ++i) {
            uint8_t* dst = stage.data() + (size_t) i * (size_t) st;
            const uint32_t row = rows[i];
            if (row >= (uint32_t) meta.rows) {
                ++stats.out_of_range;
                continue;
            }
            if (cache_get(row, dst)) {
                ++stats.cache_hits;
                continue;
            }
            ++stats.cache_misses;
            const int64_t abs = row0() + (int64_t) row * st;
            const uint64_t page = (uint64_t) (abs / (int64_t) kPlePageBytes);
            const uint16_t page_off = (uint16_t) (abs % (int64_t) kPlePageBytes);
            const uint16_t len1 = (uint16_t) std::min<int64_t>(st, (int64_t) kPlePageBytes - page_off);
            deps.push_back(Dep{page, (uint32_t) i, page_off, 0, len1});
            pending[(size_t) i] = 1;
            if ((int64_t) len1 < st) {
                ++stats.straddles;
                deps.push_back(Dep{page + 1, (uint32_t) i, 0, len1, (uint16_t) ((int64_t) st - len1)});
                pending[(size_t) i] = 2;
            }
        }
        if (!deps.empty()) {
            std::sort(deps.begin(), deps.end(), [](const Dep& a, const Dep& b) {
                if (a.page != b.page) return a.page < b.page;
                return a.row < b.row;
            });
            for (size_t k = 0; k < deps.size(); ++k) {
                if (pages.empty() || pages.back().page != deps[k].page)
                    pages.push_back(PageGroup{deps[k].page, (uint32_t) k, 1});
                else
                    ++pages.back().count;
            }
        }
    }

    /// The absolute aligned offset and 4096-byte length for pages [begin, end), into req_off/req_len.
    void fill_requests(size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
            uint64_t off = pages[k].page * kPlePageBytes;
            // The page holding the last row can start past the 4096-byte tail of the file; read the last
            // aligned 4096 bytes and index into it with the page's own offset.
            if (off + kPlePageBytes > file_size) off = file_size - kPlePageBytes;
            req_off[k - begin] = off;
            req_len[k - begin] = (uint32_t) kPlePageBytes;
        }
    }

    /// Copies pages [begin, end) from the I/O slab into stage, and cache_puts each row once complete.
    void copy_pages(size_t begin, size_t end, const uint32_t* rows) {
        const size_t st = (size_t) stride();
        for (size_t k = begin; k < end; ++k) {
            const PageGroup& g = pages[k];
            uint64_t read_off = g.page * kPlePageBytes;
            if (read_off + kPlePageBytes > file_size) read_off = file_size - kPlePageBytes;
            const uint8_t* page_buf = (const uint8_t*) buf_mem + (k - begin) * kSlotBytes;
            const size_t delta = (size_t) (g.page * kPlePageBytes - read_off);
            for (uint32_t j = 0; j < g.count; ++j) {
                const Dep& d = deps[g.first + j];
                std::memcpy(stage.data() + (size_t) d.row * st + d.row_off, page_buf + delta + d.page_off,
                            d.len);
                if (--pending[d.row] == 0) cache_put(rows[d.row], stage.data() + (size_t) d.row * st);
            }
        }
    }

    /// Queues the OS reads for pages [begin, end) in as few calls as the platform allows, before the
    /// copy touches them.  A cold mapped miss is a demand page fault at the device's latency; one
    /// fault after another was 194.8 us a page (0.69 ms a token) on this rig.  Prefetching a gather's
    /// pages turns that serial latency into one batch: the faults that follow find the reads in
    /// flight or the pages resident.  The pages stay in the OS file cache and are still evictable;
    /// nothing is copied into private RAM.  Never fails a gather: on an error the copy faults the
    /// pages one at a time, exactly as before.
    void prefetch_pages(size_t begin, size_t end) {
        if (!prefetch || begin >= end || map_base == nullptr) return;
#if defined(_WIN32)
        const PrefetchFn fn = prefetch_virtual_memory();
        if (fn == nullptr) return;
        std::vector<MemRange> ranges;
        ranges.reserve(end - begin);
        for (size_t k = begin; k < end;) {
            size_t j = k + 1;
            while (j < end && pages[j].page == pages[j - 1].page + 1) ++j;
            ranges.push_back({(void*) (map_base + (size_t) pages[k].page * kPlePageBytes),
                              (SIZE_T) ((j - k) * kPlePageBytes)});
            k = j;
        }
        for (size_t at = 0; at < ranges.size(); at += 256) {
            const ULONG n = (ULONG) std::min<size_t>(256, ranges.size() - at);
            if (!fn(GetCurrentProcess(), 1, ranges.data() + at, n)) return;
            ++stats.prefetch_calls;
        }
#else
        for (size_t k = begin; k < end;) {
            size_t j = k + 1;
            while (j < end && pages[j].page == pages[j - 1].page + 1) ++j;
            if (posix_madvise((void*) (map_base + (size_t) pages[k].page * kPlePageBytes),
                              (size_t) (j - k) * kPlePageBytes, POSIX_MADV_WILLNEED) == 0)
                ++stats.prefetch_calls;
            k = j;
        }
#endif
    }

    /// The mapped twin of copy_pages(): the page comes from the file view, not the I/O slab, so a miss is a
    /// page fault the OS satisfies from RAM or from the device.  Same deps, same cache_puts, same rows.
    void copy_pages_mapped(size_t begin, size_t end, const uint32_t* rows) {
        prefetch_pages(begin, end);
        const size_t st = (size_t) stride();
        for (size_t k = begin; k < end; ++k) {
            const PageGroup& g = pages[k];
            const uint8_t* page_buf = map_base + (size_t) g.page * kPlePageBytes;
            for (uint32_t j = 0; j < g.count; ++j) {
                const Dep& d = deps[g.first + j];
                std::memcpy(stage.data() + (size_t) d.row * st + d.row_off, page_buf + d.page_off, d.len);
                if (--pending[d.row] == 0) cache_put(rows[d.row], stage.data() + (size_t) d.row * st);
            }
        }
    }

    /// Reads pages [begin, end) in one bounded batch and copies them.  A batch that fails (a lost
    /// completion, or a volume that refuses direct I/O) is recovered onto a fresh port and retried once;
    /// only a failed retry returns false.  The request arrays are positional from `begin`/`end`, so the
    /// retry refills the same pages.
    bool fetch_pages_sync(size_t begin, size_t end, const uint32_t* rows, std::string& err) {
        const int count = (int) (end - begin);
        fill_requests(begin, end);
        if (read_batch(req_off.data(), req_len.data(), count, err)) {
            stats.page_reads += (uint64_t) count;
            stats.bytes_read += (uint64_t) count * kPlePageBytes;
            copy_pages(begin, end, rows);
            err.clear();
            return true;
        }
        // The batch died with its port (or the volume refused direct I/O): close it, open buffered into a
        // fresh queue, and retry the same pages once.
        if (recover_stream(err)) {
            fill_requests(begin, end);
            if (read_batch(req_off.data(), req_len.data(), count, err)) {
                stats.page_reads += (uint64_t) count;
                stats.bytes_read += (uint64_t) count * kPlePageBytes;
                copy_pages(begin, end, rows);
                err.clear();
                return true;
            }
        }
        // The retry failed too: abandon the port so no unreaped completion can reach a later wait_batch().
        abandon_stream();
        return false;
    }

    /// Reaps an ahead() batch into the row cache.  Called by every gather and by close.  A batch whose
    /// completion was lost is re-submitted on a fresh port and retried once; a partial batch is never
    /// decremented or copied.
    bool finish_ahead(std::string& err) {
        if (!ahead_inflight) {
            ahead_rows.clear();
            return true;
        }
        // The batch's own completion count, not the page list's current length: the list is rebuilt by every
        // build_requests(), so a length taken here could exceed what was submitted and wait forever.
        const int count = std::min<int>((int) pages.size(), ahead_submitted);
        ahead_inflight = false;
        ahead_submitted = 0;
        if (wait_batch(count, err)) {
            stats.page_reads += (uint64_t) count;
            stats.bytes_read += (uint64_t) count * kPlePageBytes;
            copy_pages(0, (size_t) count, ahead_rows.data());
            ahead_rows.clear();
            err.clear();
            return true;
        }
        // The completions died with the old port.  Fill the request arrays from the pages this batch owns,
        // submit them on the fresh port, and wait once more.
        if (recover_stream(err)) {
            fill_requests(0, (size_t) count);
            std::string sub_err;  // err still holds the first failure; the submit has its own reason
            const int submitted = submit_batch(req_off.data(), req_len.data(), count, sub_err);
            if (sub_err.empty() && submitted == count && wait_batch(count, err)) {
                stats.page_reads += (uint64_t) count;
                stats.bytes_read += (uint64_t) count * kPlePageBytes;
                copy_pages(0, (size_t) count, ahead_rows.data());
                ahead_rows.clear();
                err.clear();
                return true;
            }
            if (!sub_err.empty()) err = sub_err;
        }
        // The retry failed (or a page could not be submitted): abandon the port so nothing is left queued.
        abandon_stream();
        ahead_rows.clear();
        return false;
    }
};

PleTable::PleTable() : impl_(new Impl()) {}
PleTable::~PleTable() {
    close();
    delete impl_;
}

const PleTableMeta& PleTable::meta() const { return impl_->meta; }
bool PleTable::is_open() const { return impl_->opened; }
bool PleTable::is_mapped() const { return impl_->mapped; }
const PleTable::Stats& PleTable::stats() const { return impl_->stats; }
void PleTable::reset_stats() { impl_->stats = Stats{}; }
size_t PleTable::cache_bytes() const { return impl_->cache_budget_used; }
size_t PleTable::cache_entries() const { return (size_t) impl_->nsets * kCacheWays; }
const std::string& PleTable::last_error() const { return impl_->last_error; }

std::string PleTable::open_line() const {
    if (impl_ == nullptr || !impl_->opened) return std::string();
    const PleTableMeta& m = impl_->meta;
    std::string type = ple_type_name(m.type);
    for (char& c : type) c = (char) std::tolower((unsigned char) c);
    const double gib = (double) m.rows * (double) m.stride() / (double) (size_t(1) << 30);
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "ple: table streamed from disk, %lld rows x %d %s, %.2f GiB, cache %zu MiB, %s",
                  (long long) m.rows, m.head_dim, type.c_str(), gib, cache_bytes() >> 20,
                  impl_->mapped ? "mapped, OS page cache" : "no mapping");
    return buf;
}

void PleTable::log_open() const {
    if (impl_ == nullptr || impl_->logged || !subsystem_log_enabled()) return;
    const std::string line = open_line();
    if (line.empty()) return;
    impl_->logged = true;
    std::fprintf(stderr, "%s\n", line.c_str());
}

const PleTable* ple_live_table() { return g_live_table; }

std::string ple_request_line(const PleTable& table, const PleTable::Stats& before, int64_t tokens, double ms) {
    const PleTable::Stats& s = table.stats();
    const uint64_t hits = s.cache_hits - before.cache_hits;
    const uint64_t misses = s.cache_misses - before.cache_misses;
    const uint64_t pages = s.page_reads - before.page_reads;
    const uint64_t bytes = s.bytes_read - before.bytes_read;
    if (hits + misses == 0) return std::string();
    const double mib = (double) bytes / (1024.0 * 1024.0);
    const double ms_per_token = tokens > 0 ? ms / (double) tokens : 0.0;
    const double hit_pct = 100.0 * (double) hits / (double) (hits + misses);
    char buf[192];
    std::snprintf(buf, sizeof buf, "ple: %llu %s, %.2f MiB, %.2f ms/token, cache hit %.0f%%",
                  (unsigned long long) pages, table.is_mapped() ? "pages mapped" : "pages read", mib,
                  ms_per_token, hit_pct);
    return buf;
}

void PleTable::close() {
    if (g_live_table == this) g_live_table = nullptr;
    if (impl_ == nullptr || !impl_->opened) return;
    impl_->pf_stop();   // the pool touches the view: stop it before the view goes
    if (impl_->ahead_inflight) {
        std::string ignored;
        impl_->finish_ahead(ignored);
    }
    impl_->close_file();
    impl_->close_map();
    free_page_aligned(impl_->buf_mem);
    impl_->buf_mem = nullptr;
    impl_->keys.clear();
    impl_->keys.shrink_to_fit();
    impl_->raw.clear();
    impl_->raw.shrink_to_fit();
    impl_->rr.clear();
    impl_->rr.shrink_to_fit();
    impl_->nsets = 0;
    impl_->cache_budget_used = 0;
    impl_->opened = false;
    impl_->mapped = false;
    impl_->map_note.clear();
    impl_->ahead_inflight = false;
    impl_->ahead_rows.clear();
    impl_->ahead_rows.shrink_to_fit();
    impl_->io_lost = false;
    impl_->fault_mode = 0;
    impl_->fault_pending = false;
    impl_->last_error.clear();
}

bool PleTable::open(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err) {
    return open_impl(path, meta, cache_bytes, true, err);
}

bool PleTable::open_synthetic(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, std::string& err) {
    return open_impl(path, meta, cache_bytes, false, err);
}

bool PleTable::open_impl(const std::string& path, const PleTableMeta& meta, size_t cache_bytes, bool production,
                         std::string& err) {
    Impl& im = *impl_;
    close();
    err.clear();

    if (!host_is_little_endian()) {
        err = "qwen4 ple: this host is big-endian; the GGUF table is little-endian";
        return false;
    }
    PleTableMeta m = meta;
    m.note.clear();
    if (!validate_meta(m, production, err)) return false;

    const int64_t row_bytes = m.stride();
    const int64_t first = m.file_offset();
    if (first < 0) {
        err = "qwen4 ple: row 0 byte offset " + std::to_string(first) + " is negative";
        return false;
    }
    if (m.rows > (std::numeric_limits<int64_t>::max() - first) / row_bytes) {
        err = "qwen4 ple: " + std::to_string(m.rows) + " rows of " + std::to_string(row_bytes) +
              " bytes overflow the file offset";
        return false;
    }
    const int64_t need = m.rows * row_bytes;

    im.mapped = false;
    im.map_note.clear();
    im.path = path;
    // The lost-completion test hook, read once here so no call on the read path touches the environment.
    const char* fault_env = std::getenv("HYPER_QWEN4_PLE_FAULT");
    im.fault_mode = fault_env != nullptr && fault_env[0] == '2' ? 2 : (fault_env != nullptr && fault_env[0] == '1' ? 1 : 0);
    im.fault_pending = false;  // armed after the probe, so open's own read is never the injected batch
    const char* mmap_env = std::getenv("HYPER_PLE_MMAP");
    // The constant decides unless the operator names one: HYPER_PLE_MMAP=1 asks for the mapping (A/B only),
    // =0 keeps the positioned reads.  An unset variable must not turn the mapping back on.
    im.want_map = mmap_env != nullptr ? (mmap_env[0] != '0') : kPleMmapDefault;
    // A control arm for the page prefetch, not a model change: off is the serial fault path.
    const char* prefetch_env = std::getenv("HYPER_PLE_PREFETCH");
    im.prefetch = !(prefetch_env != nullptr && prefetch_env[0] == '0');
    if (!im.prefetch) std::fprintf(stderr, "hyper: qwen4 ple: page prefetch off (HYPER_PLE_PREFETCH=0)\n");

    // Open, then check the file against the metadata.  The default backing is unbuffered positioned reads;
    // HYPER_PLE_MMAP=1 asks for a read-only mapping instead.  A volume that refuses a mapping falls back
    // to the positioned-read path rather than failing the load.
    if (im.want_map) {
        if (im.open_map(err)) {
            im.mapped = true;
        } else {
            im.map_note = err;
            err.clear();
            im.close_file();
            im.close_map();
            im.want_map = false;
        }
    }
    if (!im.mapped) {
#if defined(_WIN32)
        if (!im.open_file(path, true, err)) return false;
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(im.file, &sz)) {
            err = "qwen4 ple: cannot size " + path + " (Windows error " + std::to_string(GetLastError()) + ")";
            im.close_file();
            return false;
        }
        im.file_size = (uint64_t) sz.QuadPart;
#else
        if (!im.open_file(path, true, err)) return false;
        struct stat st;
        if (fstat(im.fd, &st) != 0) {
            err = "qwen4 ple: cannot size " + path + " (errno " + std::to_string(errno) + ")";
            im.close_file();
            return false;
        }
        im.file_size = (uint64_t) st.st_size;
#endif
    }

    if (im.file_size < kPlePageBytes) {
        err = "qwen4 ple: " + path + " is " + std::to_string(im.file_size) + " bytes, smaller than one 4096-byte page";
        im.close_map();
        im.close_file();
        return false;
    }
    if ((uint64_t) first + (uint64_t) need > im.file_size) {
        err = "qwen4 ple: the table needs " + std::to_string(need) + " bytes from byte " + std::to_string(first) +
              " but " + path + " is " + std::to_string(im.file_size) + " bytes";
        im.close_map();
        im.close_file();
        return false;
    }

    if (!im.mapped) {
        im.buf_mem = alloc_page_aligned((size_t) kPlePagesInFlight * kSlotBytes);
#if defined(_WIN32)
        im.slots.resize((size_t) kPlePagesInFlight);
#endif
        im.req_off.resize((size_t) kPlePagesInFlight);
        im.req_len.resize((size_t) kPlePagesInFlight);
        if (im.buf_mem == nullptr) {
            err = "qwen4 ple: cannot allocate the " +
                  std::to_string(((size_t) kPlePagesInFlight * kSlotBytes) >> 20) + " MiB I/O slab";
            im.close_file();
            return false;
        }

        // A probe read settles NO_BUFFERING / O_DIRECT support now, not on the first token.
        if (!im.probe(err)) {
            free_page_aligned(im.buf_mem);
            im.buf_mem = nullptr;
            im.close_file();
            return false;
        }
    }

    im.cache_init(cache_bytes);
    im.meta = m;
    im.opened = true;
    im.logged = false;
    im.stats = Stats{};
    im.fault_pending = im.fault_mode != 0;  // the first post-open batch is the injected one (test hook only)
    if (production) {
        g_live_table = this;
        if (!im.map_note.empty() && subsystem_log_enabled())
            std::fprintf(stderr, "hyper: qwen4 ple: mapping unavailable (%s); using positioned reads\n",
                         im.map_note.c_str());
        log_open();
    }
    return true;
}

bool PleTable::rows_for_token(const int32_t* token_ids, size_t n, size_t pos, uint32_t* out) const {
    if (token_ids == nullptr || pos >= n) return false;
    const int32_t prev1 = pos >= 1 ? token_ids[pos - 1] : -1;
    const int32_t prev2 = pos >= 2 ? token_ids[pos - 2] : -1;
    ple_rows_for_context(impl_->meta, token_ids[pos], prev1, prev2, out);
    return true;
}

void PleTable::rows_for_context(int32_t tok, int32_t prev1, int32_t prev2, uint32_t* out) const {
    ple_rows_for_context(impl_->meta, tok, prev1, prev2, out);
}

bool PleTable::gather_raw(const uint32_t* rows, int n, uint8_t* out) {
    Impl& im = *impl_;
    if (n < 0 || (n > 0 && (rows == nullptr || out == nullptr))) {
        im.last_error = "qwen4 ple: the gather arguments are invalid";
        return false;
    }
    if (n == 0) {
        im.last_error.clear();
        return true;
    }
    if (!im.opened) {
        im.last_error = "qwen4 ple: the table is not open";
        return false;
    }

    const size_t stride = (size_t) im.stride();
    const size_t bytes = (size_t) n * stride;
    std::string io_err;
    if (im.io_lost) {
        if (im.last_error.empty())
            im.last_error = "qwen4 ple: the completion stream is lost and could not be reopened";
        return false;
    }
    // A previous ahead() batch belongs to this table: reap it into the cache before looking for misses.
    if (!im.finish_ahead(io_err)) {
        im.last_error = io_err.empty() ? "qwen4 ple: the pre-issued read batch could not be reaped" : io_err;
        return false;
    }
    im.stage.assign(bytes, 0);
    im.pending.assign((size_t) n, 0);

    // Pass 1: cache hits are copied now; misses become page dependencies.
    im.build_requests(rows, n);

    if (im.mapped) {
        // Every miss is a slice of the file view: the OS file cache holds the page or faults it in, and it
        // evicts under pressure.  One memcpy a dep, no syscall and no completion-port wait.
        if (!im.pages.empty()) {
            im.copy_pages_mapped(0, im.pages.size(), rows);
            im.stats.page_reads += (uint64_t) im.pages.size();
            im.stats.bytes_read += (uint64_t) im.pages.size() * kPlePageBytes;
        }
        std::memcpy(out, im.stage.data(), bytes);
        im.last_error.clear();
        return true;
    }

    // Pass 2: read the unique pages in batches of the in-flight bound, then copy the slices into the rows.
    for (size_t begin = 0; begin < im.pages.size();) {
        const size_t end = std::min(im.pages.size(), begin + (size_t) kPlePagesInFlight);
        if (!im.fetch_pages_sync(begin, end, rows, io_err)) {
            im.last_error = io_err.empty() ? "qwen4 ple: the PLE page read failed" : io_err;
            return false;
        }
        begin = end;
    }

    std::memcpy(out, im.stage.data(), bytes);
    im.last_error.clear();
    return true;
}

bool PleTable::ahead(const uint32_t* rows, int n) {
    Impl& im = *impl_;
    if (n < 0 || (n > 0 && rows == nullptr)) {
        im.last_error = "qwen4 ple: the ahead arguments are invalid";
        return false;
    }
    if (n == 0) {
        im.last_error.clear();
        return true;
    }
    if (!im.opened) {
        im.last_error = "qwen4 ple: the table is not open";
        return false;
    }

    std::string err;
    if (im.io_lost) {
        if (im.last_error.empty())
            im.last_error = "qwen4 ple: the completion stream is lost and could not be reopened";
        return false;
    }
    // One ahead batch at a time: drain whatever the previous call left outstanding.
    if (!im.finish_ahead(err)) {
        im.last_error = err.empty() ? "qwen4 ple: the pre-issued read batch could not be reaped" : err;
        return false;
    }

    im.ahead_rows.assign(rows, rows + n);
    im.stage.assign((size_t) n * (size_t) im.stride(), 0);
    im.pending.assign((size_t) n, 0);
    im.build_requests(rows, n);

    if (im.mapped) {
        // The mapping has no async ticket to hold: touching the rows now faults the pages into the OS cache
        // and the row cache, so the next gather is a cache hit.
        if (!im.pages.empty()) {
            im.copy_pages_mapped(0, im.pages.size(), rows);
            im.stats.page_reads += (uint64_t) im.pages.size();
            im.stats.bytes_read += (uint64_t) im.pages.size() * kPlePageBytes;
        }
        im.ahead_rows.clear();
        im.last_error.clear();
        return true;
    }

    if (!im.pages.empty()) {
        if (im.pages.size() <= (size_t) kPlePagesInFlight) {
            // Submit every page now and return.  The next gather (or close) reaps the completions.
            const int count = (int) im.pages.size();
            im.fill_requests(0, im.pages.size());
            const int submitted = im.submit_batch(im.req_off.data(), im.req_len.data(), count, err);
            if (!err.empty()) {
                // Reap what was issued.  A deadline means the port can no longer be trusted: recover onto a
                // fresh one so no unreaped completion is left for a later wait_batch().
                std::string ignored;
                if (!im.wait_batch(submitted, ignored) && im.io_lost) {
                    std::string rec_err;
                    im.recover_stream(rec_err);
                }
                im.ahead_rows.clear();
                im.last_error = err;
                return false;
            }
            im.ahead_inflight = true;
            im.ahead_submitted = submitted;
        } else {
            // Wider than the queue: stay bounded and read in synchronous chunks.
            for (size_t begin = 0; begin < im.pages.size();) {
                const size_t end = std::min(im.pages.size(), begin + (size_t) kPlePagesInFlight);
                if (!im.fetch_pages_sync(begin, end, im.ahead_rows.data(), err)) {
                    im.ahead_rows.clear();
                    im.last_error = err.empty() ? "qwen4 ple: the PLE page read failed" : err;
                    return false;
                }
                begin = end;
            }
            im.ahead_rows.clear();
        }
    } else {
        im.ahead_rows.clear();
    }
    im.last_error.clear();
    return true;
}

void PleTable::prefault(const uint32_t* rows, size_t n, int threads) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || n == 0 || rows == nullptr) return;
    // A control arm for the prompt prefault, not a model change: off is the serial demand-fault path.
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    std::vector<uint64_t> pages;
    im.page_list(rows, n, pages);
    if (pages.empty()) return;
    {
        std::lock_guard<std::mutex> lk(im.pf_m);   // the token pool may count into the same struct
        im.stats.prefault_pages += (uint64_t) pages.size();
    }

    // A touch is the fault: it blocks until the OS has the page, and several threads block on several pages at
    // once, so the drive's queue stays full instead of one fault at a time on the caller.
    const int want = std::min<int>(threads, 8);
    const auto touch = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) im.touch_page(pages[i]);
    };
    int live = 0;
    for (int t = 0; t < want; ++t)
        if (pages.size() >= (size_t) (t + 1) * 64) ++live;
    if (live <= 1) {
        touch(0, pages.size());
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t) live);
    for (int t = 0; t < live; ++t) {
        const size_t begin = pages.size() * (size_t) t / (size_t) live;
        const size_t end = pages.size() * (size_t) (t + 1) / (size_t) live;
        pool.emplace_back(touch, begin, end);
    }
    for (std::thread& th : pool) th.join();
}

void PleTable::prefault_async(const uint32_t* rows, size_t n) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || n == 0 || rows == nullptr) return;
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    std::vector<uint64_t> pages;
    im.page_list(rows, n, pages);
    if (pages.empty()) return;
    const char* prof = std::getenv("HYPER_QWEN4_PROFILE");
    const bool profile = prof != nullptr && prof[0] != '\0' && !(prof[0] == '0' && prof[1] == '\0');
    std::lock_guard<std::mutex> lk(im.pf_m);
    if (im.pf_next >= im.pf_pages.size() && im.pf_page_outstanding == 0) {   // nothing in flight: fresh queue
        im.pf_pages.clear();
        im.pf_next = 0;
        im.pf_page_outstanding = 0;
        im.pf_pages_seen = 0;
        im.pf_tokens_done = 0;
        if (profile) {
            im.pf_t0 = std::chrono::steady_clock::now();
            im.pf_log = true;
        }
    }
    im.stats.prefault_pages += (uint64_t) pages.size();
    im.pf_pages.insert(im.pf_pages.end(), pages.begin(), pages.end());
    if (im.pf_pool.empty()) {
        im.pf_quit = false;   // a close() on a previous open left it set
        const unsigned hw = std::thread::hardware_concurrency();
        const int t = std::min(8, std::max(2, (int) hw / 2));
        for (int i = 0; i < t; ++i) im.pf_pool.emplace_back([&im] { im.pf_worker(); });
    }
    im.pf_cv.notify_all();
}

void PleTable::prefault_tokens_async(const int32_t* tokens, size_t n) {
    Impl& im = *impl_;
    if (!im.opened || !im.mapped || n == 0 || tokens == nullptr) return;
    const char* pf_env = std::getenv("HYPER_PLE_PREFAULT");
    if (pf_env != nullptr && pf_env[0] == '0') return;
    const char* prof = std::getenv("HYPER_QWEN4_PROFILE");
    const bool profile = prof != nullptr && prof[0] != '\0' && !(prof[0] == '0' && prof[1] == '\0');
    std::lock_guard<std::mutex> lk(im.pf_m);
    const bool idle =
        !im.pf_tok_on || (im.pf_tok_next >= im.pf_tokens.size() && im.pf_tok_outstanding == 0);
    if (idle) {   // nothing in flight: a fresh token queue, so the pool starts at the first batch
        im.pf_tokens.clear();
        im.pf_tok_next = 0;
        im.pf_tok_outstanding = 0;
        im.pf_tokens_done = 0;
        im.pf_pages_seen = 0;
        im.stats.prefault_first_page = 0;
        if (profile) {
            im.pf_t0 = std::chrono::steady_clock::now();
            im.pf_log = true;
        }
    }
    im.pf_tokens.insert(im.pf_tokens.end(), tokens, tokens + n);
    im.pf_tok_on = true;
    im.stats.prefault_tokens += (uint64_t) n;
    if (im.pf_pool.empty()) {
        im.pf_quit = false;
        const unsigned hw = std::thread::hardware_concurrency();
        const int t = std::min(8, std::max(2, (int) hw / 2));
        for (int i = 0; i < t; ++i) im.pf_pool.emplace_back([&im] { im.pf_worker(); });
    }
    im.pf_cv.notify_all();
}

void PleTable::prefault_wait() {
    Impl& im = *impl_;
    std::unique_lock<std::mutex> lk(im.pf_m);
    im.pf_cv.wait(lk, [&] {
        const bool tok_done =
            !im.pf_tok_on || (im.pf_tok_next >= im.pf_tokens.size() && im.pf_tok_outstanding == 0);
        const bool page_done = im.pf_next >= im.pf_pages.size() && im.pf_page_outstanding == 0;
        return tok_done && page_done;
    });
}

bool PleTable::gather(const uint32_t* rows, int n, float* out) {
    if (n < 0 || (n > 0 && (rows == nullptr || out == nullptr))) return false;
    if (n == 0) return true;
    const size_t stride = (size_t) impl_->stride();
    impl_->raw_decode.resize((size_t) n * stride);
    if (!gather_raw(rows, n, impl_->raw_decode.data())) return false;
    for (int i = 0; i < n; ++i)
        if (!ple_dequant_row(impl_->meta.type, impl_->raw_decode.data() + (size_t) i * stride, impl_->meta.head_dim,
                             out + (size_t) i * (size_t) impl_->meta.head_dim)) {
            impl_->last_error = "qwen4 ple: the row format could not be decoded";
            return false;
        }
    return true;
}

}  // namespace hyper::qwen4
