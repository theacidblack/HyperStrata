// src/hyper/arch/qwen4/gdn/qwen4_gdn.hpp - Qwen4's whole gated delta net step in one kernel launch: the four-tap convolution
// with SiLU, the delta rule over the value heads, and the sigmoid(z) output gate.
//
// Today the unit spends three shared CUDA calls on every one of its 30 GDN blocks: conv4_silu(), then gdn_step()
// (norm, gates, state, out norm), then an axpy that divides out the constant silu(1) gdn_step() was handed and a
// mul_sigmoid that applies sigmoid(z).  The arithmetic of this file is exactly that sequence's, including the
// output gate: sigmoid(z), not z * sigmoid(z) (qwen4_math.hpp, HANDOFF.md landmine 2).
//
// Two device paths, both one launch a call: gdn_fused() keeps the whole head state in registers with a row loop
// that serves every row count; gdn_use_one_row() selects a one-row body for a decode call, which drops the row
// loop, the double-buffered shared tiles and the recomputed convolution tails, and computes the same numbers.
#pragma once

#include <cstddef>

namespace hyper::qwen4 {

/// The row count at or below which the fused step is the faster path.  Measured with qwen4_gdn_test on the
/// reference rig (RTX 3070 Ti Laptop, three runs, medians of the fused/chain time ratio): 2.4x at 1 row,
/// 2.6x at 2, 1.7x at 4, 1.2x at 8, 1.1x at 16, 0.8x at 32, 0.7x at 64.  A decode call carries at most one
/// window's rows (4), so decode takes the fused path; prefill (many rows) keeps the chain.  The break-even is
/// rounded towards the chain: 16 rows is only ~1.1x, so it is not claimed.
inline constexpr int kGdnFusedMaxRows = 8;
inline constexpr bool gdn_use_fused(int rows) { return rows >= 1 && rows <= kGdnFusedMaxRows; }

/// The one-row body's switch.  Read once from HYPER_QWEN4_GDN_FUSED (unset or non-zero: on, 0: off), so an
/// A/B can run both bodies in one binary.  Off sends rows == 1 back to gdn_fused_generic(), which is the
/// row-loop kernel this body replaces; the two compute the same numbers, bit for bit.
bool gdn_one_row_on();

/// True when a call of `rows` rows takes the one-row body.  Only a single-row call can: a guess window keeps
/// the row loop, because its rows share one launch and the state the next row reads.
inline bool gdn_use_one_row(int rows) { return rows == 1 && gdn_one_row_on(); }

/// HYPER_QWEN4_GDN_STEP_SPLIT, the two-phase column split (default OFF).  Exact "1" only arms it: unset,
/// "0", or any other value keeps today's one-launch step byte for byte.  Armed, a call of at most
/// kGdnStepSplitMaxRows rows takes phase 1 (kGdnStepSplitSlices blocks of kGdnStepSplitThreads threads a
/// head, each block owning 32 of the head's columns) followed by a separate head epilogue (one block a
/// head).  Phase 1 keeps every warp-local reduction and lane-to-element map of the row-loop body and writes
/// each column's output to preallocated global scratch; the epilogue forms each output-RMS quarter partial
/// with one warp reading that scratch, so the head-wide sum keeps today's order.  The convolution tail is
/// written only in the epilogue, after every phase-1 block has read `past`.  Larger calls, or a first use
/// that would allocate inside graph capture, refuse the split by name in the .cu and keep today's launch.
inline constexpr int kGdnStepSplitSlices = 4;
inline constexpr int kGdnStepSplitThreads = 256;
inline constexpr int kGdnStepSplitMaxRows = kGdnFusedMaxRows;
inline bool gdn_step_split_arm_on(const char* value) {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}
bool gdn_step_split_on();
inline bool gdn_step_split_use(int rows) { return rows >= 1 && rows <= kGdnStepSplitMaxRows; }

/// One GDN block's step for one token span, in one launch.  Arithmetic identical to:
///   conv4_silu(proj, past, conv_w, qkv, conv_dim, rows, stream, conv_snap, stride, snaps);
///   gdn_step(qkv, alpha, beta, dt, a, s, ones, o_norm, out, dim, n_head, k_heads, rows, norm_eps, stream,
///            state_snap, stride, snaps);
///   axpy(out, 1 / kSiluOne, out, rows * n_head * dim, false, stream);
///   mul_sigmoid(out, z, n_head * dim, rows, n_head * dim, false, stream);
/// with qkv (the intermediate conv output) never written: `ones` here is the sigmoid(z) gate's own input.
///
/// proj: rows x conv_dim conv inputs.  past: three past inputs a convolution channel, oldest first, advanced here
/// by rows tokens.  conv_w: (4, conv_dim).  alpha, beta: rows x n_head as their projections give them; this
/// function reads them, it does not overwrite them.  dt, a: n_head (a already -exp(A_log)).  s: n_head * dim * dim,
/// updated.  z: rows x (n_head * dim), the output gate's input.  o_norm: dim weights, the same for each head.
/// out: rows x (n_head * dim).  dim must be 128.  conv_snap and state_snap: the conv and delta states as they are
/// after a token with its bit in `snaps` set, `stride` floats apart, in token order; as gdn_step's snapshots, with
/// each array's own base.  Null leaves no snapshots.  With HYPER_QWEN4_GDN_STEP_SPLIT=1 and rows within
/// gdn_step_split_use(), the same numbers come from the two-phase split instead of either body below.
void gdn_fused(const float* proj, float* past, const float* conv_w, const float* alpha, const float* beta,
               const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out,
               int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream,
               float* conv_snap = nullptr, float* state_snap = nullptr, size_t stride = 0, unsigned snaps = 0);

/// The same step through the row-loop kernel alone, whatever HYPER_QWEN4_GDN_FUSED or
/// HYPER_QWEN4_GDN_STEP_SPLIT says.  This is the path gdn_use_one_row() replaces, exposed so a test can hold
/// the other bodies to the same numbers over a sequence of steps.  Same contract as gdn_fused().
void gdn_fused_generic(const float* proj, float* past, const float* conv_w, const float* alpha, const float* beta,
                       const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out,
                       int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream,
                       float* conv_snap = nullptr, float* state_snap = nullptr, size_t stride = 0,
                       unsigned snaps = 0);

/// S4c: gdn_fused() with the per-row snapshot bit and slot read from `snap_rows`, the device row table
/// (4 x uint64 a row: word2 = the step_snap_ slot, word3 bit 0 = the row's snap bit), at row `snap_row0`.
/// `conv_snap`/`state_snap` are then the layer's base in step_snap_, not a sequence's slot: the kernel adds
/// snap_offset * stride itself.  Null `snap_rows` is gdn_fused() byte for byte.  Same arithmetic otherwise.
void gdn_fused_tab(const float* proj, float* past, const float* conv_w, const float* alpha, const float* beta,
                   const float* dt, const float* a, float* s, const float* z, const float* o_norm, float* out,
                   int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream,
                   float* conv_snap = nullptr, float* state_snap = nullptr, size_t stride = 0, unsigned snaps = 0,
                   const void* snap_rows = nullptr, int snap_row0 = 0);

/// beta and alpha are two row ranges of one GGUF tensor (`ssm_beta_alpha`) and read the same token's Q8_1
/// image, so one several-matrix launch computes both.  `rows` tokens are `2 * rows` matrices, each with its
/// own column of `xq` (`rows` <= kMmvqSlotsMax / 2, 16 today).  False, with nothing launched, when the format
/// has no several-matrix kernel or an argument is outside that shape; the caller then runs its two launches.
bool gdn_project_beta_alpha(int type, const void* beta, const void* alpha, const void* xq, float* beta_out,
                            float* alpha_out, int rows, int n_in, int n_head, void* stream);

/// HYPER_QWEN4_GDN_SLOTS, read once (unset or non-zero: on, 0: off), so an A/B can run both arms in one binary.
bool gdn_slots_on();

/// The step's two input products, `attn_qkv_gate` (n_qkv rows, into qkv_out) and `ssm_a`'s gate (n_z rows, into
/// z_out), over the same token image in ONE launch.  The several-matrix form gdn_project_beta_alpha uses cannot
/// take them: it carries one n_out for all of its slots and 12288 != 4096.  This is the layer head's own one-row
/// tiling (kernels/misc/kernels.cu, q8_0_head_tile) over both matrices - blockIdx.x below the qkv block count is
/// q|k|v, the rest is z - and every output row is the head tile's, and so native_mmvq's one-row kernel's, to the
/// bit.  One row only: at rows > 1 each launch is native_mmvq's multi-column kernel, which has no two-width form.
/// False, with nothing launched, when the arm is off, the type is not Q8_0, rows != 1, or a pointer/shape is
/// outside the tiling; the caller then runs its two launches unchanged.
bool gdn_project_qkv_z(int type, const void* wqkv, const void* wz, const void* xq, float* qkv_out, float* z_out,
                       int rows, int n_in, int n_qkv, int n_z, void* stream);

}  // namespace hyper::qwen4
