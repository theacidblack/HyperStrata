// src/hyper/arch/qwen4/attention/qwen4_attend_flash.hpp - Qwen4's tiled QSA attention: the selected positions of one query row walked
// in tiles of up to 32, K and V staged into shared memory as fp16, and the scores and the output on the tensor
// cores.  The fp32 kernel in qwen4_attend_mask.cu stays the oracle and the control arm.
//
// The mask rule is the one qwen4_attend_mask.hpp states and the same AttendMaskWalk walks it, so the two kernels
// see the same visible set in the same order.  This file adds only the tile cut of that walk (kFlashTile
// positions a tile, the last tile short) and the launch's shape.
//
// The layout is Qwen4's own: 256-value heads, 16 query heads over 2 KV heads (a group of 8), a q4_0 cache.  One
// CUDA block is one (query row, KV head); its 8 heads share the row's selection through the 8-wide MMA column
// dimension, the keys run down the MMA row dimension, and the value accumulation puts the 8 heads in the column
// dimension again.  Nothing here includes another arch's unit: the kernel is a copy of the flash-attention MMA
// idea, tuned to this shape, not a call into the shared kernel.
#pragma once

#include "qwen4_attend_mask.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace hyper::qwen4 {

/// Selected positions a tile: eight 4-position blocks, the unit the QSA selection comes in.
inline constexpr int kFlashTile = 32;
/// The full attention head width.
inline constexpr int kFlashDim = 256;
/// Query heads of one KV head.
inline constexpr int kFlashGroup = 8;

/// One row of the S4a device row table, as the attention kernels read it
/// (RAW/ref/qwen4-upstream-2026-12-10/s4d-attention-device-read-design.md section 4, slice D1).  It is the same
/// 32 bytes `Engine::RowTabRow` publishes (runtime/engine/graphs.cpp fills it): word0 seq_id in the low 32, word1
/// pos, word2 the S4c snap slot, word3 the snap bit | seq_id << 1.  The kernels read word1 only.  This copy lives
/// here because the kernel translation unit cannot see `Engine`; attend.cpp static_asserts the size and the pos
/// offset against `Engine::RowTabRow` so the two layouts cannot drift.
struct RowTabWord {
    uint64_t seq = 0;      ///< word0: seq_id, low 32 bits
    uint64_t pos = 0;      ///< word1: the row's at[] position
    uint64_t snap = 0;     ///< word2: S4c snap slot, -1 none
    uint64_t packed = 0;   ///< word3: S4c snap bit (bit 0) | seq_id << 1
};
static_assert(sizeof(RowTabWord) == 32, "S4d row word is the S4a table's 4xuint64 = 32B/row");

/// The walk cut into tiles of at most kFlashTile positions, in the walk's ascending order.  The kernel and its test
/// both use this, so a drop, a duplicate or a reordered position in the tile loop is a test failure and not a
/// silent wrong answer.  Whole selections and the fallback scan are both covered: the cut only reads the walk.
struct AttendFlashTiles {
    AttendMaskWalk walk;

    QWEN4_MASK_HD void init(const int32_t* sel, int stride, int64_t here, int64_t tail_first, int64_t tail_last) {
        walk.init(sel, stride, here, tail_first, tail_last);
    }

    /// The next up to `cap` positions into out, ascending; 0 when the walk is done.
    QWEN4_MASK_HD int take(int64_t* out, int cap) {
        int n = 0;
        int64_t p = 0;
        while (n < cap && walk.next(p)) out[n++] = p;
        return n;
    }
};

/// This build runs the tiled kernel for this head width and grouping: 256 values, 16 query heads, 2 KV heads, on an
/// Ampere or later card (the MMA is m16n8k16, sm_80+).
bool attend_flash_q4_supported(int dim, int n_head, int n_kv);

/// attend_mask_q4()'s arguments and answer, from the tiled tensor-core kernel.  rows queries from position `pos`,
/// sel_block rows x sel_stride ascending block ids, sel_tail rows x 2 {first, last}.  out is rows x n_head x dim
/// floats; the same visible set and the same normalisation as the fp32 oracle, within fp16 rounding.  Enqueues on
/// the given stream; nothing is enqueued when the shape is not supported.  `at` as attend_mask_q4()'s.
///
/// S4d slice D1: `d_rows` is the S4a device row table (at least `rows` words) when the caller's row-table gate
/// holds (attend.cpp, the bound multi-row read).  Non-null, every row reads its own place from word1
/// (`d_rows[row].pos`) instead of the baked-consecutive `at[0] + row`; null keeps the old expression byte for
/// byte.  Null is the default, so a caller that does not know the table passes nothing and is unchanged.
void attend_flash_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                     int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                     int sel_stride, const int32_t* sel_tail, float* out, void* stream,
                     const long long* at = nullptr, const int32_t* row_slot = nullptr,
                     const RowTabWord* d_rows = nullptr);

/// The same tiled kernel over a q8_0 indexer-free attention cache: signed codes and a half scale a 32.
void attend_flash_q8(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc, const uint16_t* vsc,
                     int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                     int sel_stride, const int32_t* sel_tail, float* out, void* stream,
                     const long long* at = nullptr, const int32_t* row_slot = nullptr);

/// The same tiled kernel over an fp16 cache: the half itself, no scale.
void attend_flash_f16(const float* q, const uint16_t* kh, const uint16_t* vh, int64_t pos, int rows, int dim,
                      int n_head, int n_kv, float scale, const int32_t* sel_block, int sel_stride,
                      const int32_t* sel_tail, float* out, void* stream, const long long* at = nullptr,
                      const int32_t* row_slot = nullptr);

// ------------------------------------------------------------------------------------------------ the split arm
// attend_flash_q4() above stays the control arm: one CTA a (row, KV head), grid rows*n_kv.  At decode that is two
// CTAs on a 46-SM card, so the kernel is latency-bound.  The split arm cuts each row's selected blocks into
// `chunks` contiguous slices, runs one CTA a slice (grid chunks x rows*n_kv), and folds the partials in a second
// launch.  It is opt-in: the caller picks the pair and allocates the scratch below.  The output is not promised
// bit-identical to attend_flash_q4() (the seam merge re-associates the softmax rescale); it is within fp32
// rounding of it, and the test pins that bound at 1e-4 relative against the control arm while keeping the 2e-2
// fp16 bound against the fp32 oracle.

// A decode-sized call: the engine's decode window is one or two query rows.  The split plan uses this to decide
// whether a second launch can pay for itself at all.
inline constexpr int kFlashDecodeRows = 2;
// Whole 4-position blocks one 32-position tile holds.  A slice is a run of whole tiles, so a seam can never cut a
// tile and the tile body sees the positions a one-launch tile would.
inline constexpr int kFlashBlocksPerTile = kFlashTile / 4;
// The split arm's chunk ceiling, the same number the old SM-count formula clamped to.
inline constexpr int kFlashSplitMaxChunks = 64;

// The fast arm's switch: HYPER_QWEN4_ATTN_FAST, read once, ON unless it names the off arm.  Absent, empty or any
// value but the three off spellings leaves it ON.  The arm changes only the split's launch shape (a head a merge
// CTA, and no merge at all for a one-slice call); the selection rule, the KV format and the answer do not move,
// which is why ON is the default.  HYPER_QWEN4_ATTN_FAST=0 is the same-binary control: today's two-CTA merge and
// today's scratch round trip, unchanged.
enum class AttnFast : int { kOff = 0, kOn = 1 };
// The one compiled default; runtime/cli/defaults.hpp prints it.
inline constexpr bool kEnvAttnFastDefault = true;

inline AttnFast attn_fast_from(const char* value) {
    if (value == nullptr || value[0] == '\0')
        return kEnvAttnFastDefault ? AttnFast::kOn : AttnFast::kOff;
    if (value[0] == '0' && value[1] == '\0') return AttnFast::kOff;
    if (value[0] == 'o' && value[1] == 'f' && value[2] == 'f' && value[3] == '\0') return AttnFast::kOff;
    if (value[0] == 'n' && value[1] == 'o' && value[2] == '\0') return AttnFast::kOff;
    return AttnFast::kOn;
}

// The switch, read once.  One static a process, so a decode step never pays a getenv.
inline bool attn_fast_enabled() {
    static const bool on = attn_fast_from(std::getenv("HYPER_QWEN4_ATTN_FAST")) == AttnFast::kOn;
    return on;
}

// What the split pair would launch for this shape, as arithmetic the host test can check with no card.
//
// The old plan sized the grid from the SM count alone (ceil(sm / (rows*n_kv)) slices per (row, KV head)).  That
// count has nothing to do with how many 32-position tiles the selection actually fills, so a selection shorter
// than chunks*8 blocks launched slices with no work, each one a 44.5 KiB shared-memory CTA that only wrote a
// neutral partial.  The plan below is bounded by the work: no more slices than tiles, and the last slice is
// widened so every launched CTA owns a tile.  `legacy` reproduces the old numbers exactly, so the control arm is
// the same binary's other arm and not a guess.
//
// `merges` is 0 when one slice covers the selection: one CTA already normalises in place, so the split would write
// a full unnormalised value to scratch and read it straight back for nothing.  The fast arm takes the one-launch
// kernel there instead, which is one pass over K/V and no second pass over an output-sized buffer.
struct FlashSplitPlan {
    int rows = 0;
    int n_kv = 0;
    int sel_blocks = 0;    // the selection ceiling this call is sized for (sel_stride, not the live count)
    int tiles = 0;         // whole tiles the selection ceiling fills
    int chunks = 1;        // slices the grid should use, per (row, KV head)
    int slice_tiles = 0;   // whole tiles one slice owns
    int slice_blocks = 0;  // whole 4-position blocks one slice owns
    int empty_ctas = 0;    // CTAs a launch of `chunks` would start with no work
    int merges = 0;        // 1 when a second launch is needed
    bool split = false;    // take the split pair at all
};

inline FlashSplitPlan flash_split_plan(int rows, int n_kv, int sel_blocks, int sm, bool fast) {
    FlashSplitPlan p;
    p.rows = rows > 0 ? rows : 0;
    p.n_kv = n_kv > 0 ? n_kv : 0;
    p.sel_blocks = sel_blocks > 0 ? sel_blocks : 0;
    p.tiles = (p.sel_blocks + kFlashBlocksPerTile - 1) / kFlashBlocksPerTile;
    const int ctas = p.rows * p.n_kv;   // one (row, KV head) a CTA
    if (ctas <= 0 || p.tiles <= 0) {
        p.chunks = 1;
        p.slice_tiles = 0;
        p.slice_blocks = 0;
        p.merges = 0;
        p.split = false;
        return p;
    }
    int want = (sm + ctas - 1) / ctas;   // aim for one slice a SM, the old rule
    if (want < 1) want = 1;
    if (want > kFlashSplitMaxChunks) want = kFlashSplitMaxChunks;
    if (fast && want > p.tiles) want = p.tiles;   // no slice without a tile to own
    p.chunks = want;
    p.slice_tiles = (p.tiles + p.chunks - 1) / p.chunks;
    if (p.slice_tiles < 1) p.slice_tiles = 1;
    // Collapse the slices the last widen made empty, so empty_ctas is 0 by construction on the fast arm.
    const int used = (p.tiles + p.slice_tiles - 1) / p.slice_tiles;
    if (fast && used < p.chunks) p.chunks = used;
    p.slice_blocks = p.slice_tiles * kFlashBlocksPerTile;
    p.empty_ctas = (p.chunks - used) * ctas;
    if (p.empty_ctas < 0) p.empty_ctas = 0;
    p.split = p.chunks > 1;
    p.merges = (fast && !p.split) ? 0 : 1;
    return p;
}

/// The chunk count the scratch is sized for: roughly one slice a streaming multiprocessor, clamped to [1, 64].
/// Read from the device once.  attend_flash_q4_split_scratch() and the control arm's launch both call it, and the
/// fast arm's plan never uses more, so the size and the launch can never disagree.
int attend_flash_q4_split_chunks(int rows, int n_kv);

/// Bytes the caller must allocate for `scratch`.  Device memory, and it must be at least 16-byte aligned (a
/// cudaMalloc pointer is 256-byte aligned and always suffices).  The layout is rows*n_kv*chunks partials of
/// (8 max + 8 sum + 8*256 unnormalised value) fp32; chunks is attend_flash_q4_split_chunks(rows, n_kv).  Zero on
/// an unsupported shape.  Size it once for the widest batch the caller runs and reuse it every token.
size_t attend_flash_q4_split_scratch(int rows, int n_head, int n_kv, int head_dim);

/// attend_flash_q4()'s arguments and answer through the split pair: the slice kernel, then the merge kernel, both
/// on `stream`.  A call the plan fills in one slice takes attend_flash_q4()'s one launch instead, because there is
/// nothing to merge.  `scratch` is the device buffer attend_flash_q4_split_scratch() sized.  Nothing is enqueued
/// when the shape is unsupported or scratch is null, so the caller can fall back to attend_flash_q4().  `at` as
/// attend_flash_q4()'s (the split kernel reads the row's place from it), and `d_rows` as attend_flash_q4()'s: both
/// the slice launch and a one-slice call read each row's place from word1 when it is non-null.
void attend_flash_q4_split(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq,
                           const uint16_t* vs, int64_t pos, int rows, int dim, int n_head, int n_kv, float scale,
                           const int32_t* sel_block, int sel_stride, const int32_t* sel_tail, float* out,
                           void* scratch, void* stream, const long long* at = nullptr,
                           const int32_t* row_slot = nullptr, const RowTabWord* d_rows = nullptr);

/// The split pair over a q8_0 cache; the scratch is attend_flash_q4_split_scratch's (format independent).
void attend_flash_q8_split(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc,
                           const uint16_t* vsc, int64_t pos, int rows, int dim, int n_head, int n_kv, float scale,
                           const int32_t* sel_block, int sel_stride, const int32_t* sel_tail, float* out,
                           void* scratch, void* stream, const long long* at = nullptr,
                           const int32_t* row_slot = nullptr);

/// The split pair over an fp16 cache; the scratch is attend_flash_q4_split_scratch's.
void attend_flash_f16_split(const float* q, const uint16_t* kh, const uint16_t* vh, int64_t pos, int rows, int dim,
                            int n_head, int n_kv, float scale, const int32_t* sel_block, int sel_stride,
                            const int32_t* sel_tail, float* out, void* scratch, void* stream,
                            const long long* at = nullptr, const int32_t* row_slot = nullptr);

}  // namespace hyper::qwen4
