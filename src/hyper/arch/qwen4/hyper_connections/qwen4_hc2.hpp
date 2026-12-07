// src/hyper/arch/qwen4/hyper_connections/qwen4_hc2.hpp - Qwen4's two-launch hyper-connection read, inside the Qwen4 unit.
//
// At decode every kernel launch costs about 59 us of wall time, and the read is launch-bound: the five-call
// chain (grouped norm, down lin(), SiLU/inject epilogue, up lin(), gated mean) is five launches, and the
// write-back that follows is a sixth.  hc_read_fused2 folds the read into two launches and, when asked,
// rides the write-back in the second, each launch parallel over the rows it can split without changing a sum.
//
//   Launch A  grid (rows, 64): one block a (row, group of the down-row partition).  It does the grouped
//             RMSNorm of the four streams, the Q8_1 image of xh the down product reads, the down GEMV over
//             the merged down/inject matrix, and the SiLU/inject epilogue, writing lo and b where
//             hc_pre_kernel does.
//   Launch B  grid (rows, 8): one block a (row, 256-channel group of e).  It does the up GEMV, the gated
//             mean over the four streams into h0, and, when asked, the previous branch's write-back
//             (r = r + h * b) that hc_combine_kernel would do in its own launch.
//
// The arithmetic is the five-call path's, in its order, so every output is byte-identical to
// hc_norm_q8 + the unit's Q8_0 lin() + hc_pre_q8 + the unit's Q8_0 lin() + hc_mean, and to hc_combine for
// the write-back.  The two matrix products keep native_mmvq's exact reduction: a Q8_0 block b of an output
// row lands on threads tid / 4, its four 8-value quarters on kqs = 2 * (tid % 4), the block's fp16 weight
// scale times the activation block's fp16 scale multiplies the integer sum, the per-thread block values
// accumulate in increasing block order, warps 1..3 add their partials to warp 0 in order, and warp 0 ends
// with the same XOR butterfly.  A dot with another summation order would change a bit, so none is used.
//
// Only the pinned shape is served: hc 4, e 2048, lr 256.  Anything else returns false and the caller keeps
// the five-call path.  The Q8_1 image of h0 that hc_mean_q8 can also write is not emitted here.
#pragma once

#include "qwen4_hc.hpp"

namespace strata::poly::qwen4 {

/// True when this two-launch read serves the shape: hc 4, e 2048, lr 256 only.  The launch layout, the
/// Q8_1 tiling and the shared buffers are pinned to those values.
bool hc2_matches(int hc, int e, int lr);

/// The whole read in two launches.  down_q8 is lr_stored x (hc*e) Q8_0 values (34-byte blocks), up_q8 is
/// (hc*e) x lr, both as hc_read_fused reads them.  lr = lr_stored - hc.  xh, lo and h0 are written; b may
/// be null (the final mixer) and then no inject is written.  When apply_r is non-null the second launch
/// also writes apply_r = hc_apply(apply_r, apply_h, apply_b) over the four streams, exactly what hc_combine
/// would do; apply_b may be null (a plain residual add, b = 1).  The second launch runs after the first, so
/// apply_r must not be the residual this read normalizes: fold a write-back whose result a later read will
/// consume, not one this read needs already applied.  Returns false without launching when the shape is not
/// hc2_matches or a required buffer is null, leaving every output untouched so the caller keeps the
/// five-call path.
bool hc_read_fused2(const float* resid, const float* gamma, const void* down_q8, const void* up_q8,
                    float* xh, float* lo, float* b, float* h0, int hc, int e, int lr_stored, int rows,
                    float eps, void* stream, float* apply_r, const float* apply_h, const float* apply_b);

}  // namespace strata::poly::qwen4
