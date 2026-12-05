// src/hyper/qwen4_attend_flash.hpp - Qwen4's tiled QSA attention: the selected positions of one query row walked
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

#include <cstdint>

namespace strata::poly::qwen4 {

/// Selected positions a tile: eight 4-position blocks, the unit the QSA selection comes in.
inline constexpr int kFlashTile = 32;
/// The full attention head width.
inline constexpr int kFlashDim = 256;
/// Query heads of one KV head.
inline constexpr int kFlashGroup = 8;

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
void attend_flash_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                     int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                     int sel_stride, const int32_t* sel_tail, float* out, void* stream,
                     const long long* at = nullptr);

}  // namespace strata::poly::qwen4
