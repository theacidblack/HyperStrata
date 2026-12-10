// src/hyper/arch/qwen4/hyper_connections/qwen4_hc_gr.hpp - Qwen4's fused GR (gated-residual) read with the norm folded in, inside the Qwen4 unit.
//
// Tailored port of the reference fused GR read shape (fused_gr.cu: the single-token down kernel stages
// R * w_norm and scales it by the per-stream rms scale rs[c], and the up kernel folds the up projection
// into the gated mean).  Pinned to this unit's geometry: four streams, width 2048, rank 256, one token a
// row at decode (hc 4, e 2048, lr 256), the same pinned shape qwen4_hc2.cu serves.
//
// What is folded here, and what is deliberately not:
//   The reference v3 form stages the UNSCALED row and applies rs[c] to the partial dots in the up
//   prologue (fused_gr.cu:752-755).  That file itself says it is "ANOTHER SUMMATION ORDER: not bitwise
//   the default kernels", and the Q8_1 quantizer codes also move when the activation they quantize is
//   rescaled.  So the general factor-out is NOT shipped here: it would change bits.
//   What ships is the exact special case: per stream, when the stored norm scale is exactly 1.0f, the
//   norm multiply xs * scale * gamma[s] is a no-op in its first factor, so the down product's Q8_1
//   image and xh are staged from xs * gamma[s] directly.  Multiplying by exactly 1.0f is exact in
//   IEEE fp32 for every finite input (and preserves a signed zero), so the staged bytes, the down dot,
//   and the gated mean are the unfused path's bit for bit.  When scale != 1.0f the kernel takes the
//   unfused expression xs * scale * gamma, today's path, in the same arm of the same kernel.
//
// Traits carried over unchanged (AGENTS.md section 2):
//   trait 4: hyper-connection gamma is stored folded as 1 + w.  The stored F32 value is the
//            multiplier; do not add 1.  This file uses gamma as-is, exactly as qwen4_hc.hpp does.
//   trait 5: hyper-connection collapse and re-attach.  Branch input is the mean over the 4 streams,
//            h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]; write-back is X + b*h with
//            b = 2*sigmoid(z/4), one b a stream.  The mix is scaled by 1/4 on both paths; the carry
//            is identity with no cross-stream matrix.
//
// The folded inject/write-back term, as a pure function of one channel, is
//   h[c][d] += y[d] * 2*sigmoid(raw/hc)
// with c the stream, d the channel, y the branch output and raw that stream's inject dot.  It is
// hc_gr_folded_mean_add below; 2*sigmoid(raw/hc) is hc_inject_weight's expression.  The gated mean
// itself (the up projection folded into the collapse) is hc_gate_mean_add, unchanged.
//
// Arm: HYPER_QWEN4_HC_GR_FUSED, read once in hc_gr_fused_enabled(), compiled default OFF (only the
// exact word "1" arms it).  With the arm off hc_read_gr_fused returns false without launching and
// leaves every output untouched, so the caller keeps today's path (qwen4_hc2.cu / the five calls).
// No caller is wired in this change; the orchestrator wires it.
#pragma once

#include "qwen4_hc.hpp"

namespace hyper::qwen4 {

/// The pinned shape this read serves: hc 4, e 2048, lr 256 only (qwen4_hc2.cu's shape).
constexpr int kHcGrHc = 4;
constexpr int kHcGrE = 2048;
constexpr int kHcGrLr = 256;

/// True when this fused GR read serves the shape: hc 4, e 2048, lr 256 only.
constexpr bool hc_gr_matches(int hc, int e, int lr) { return hc == kHcGrHc && e == kHcGrE && lr == kHcGrLr; }

/// The fold precondition: the stored norm scale is exactly 1.0f, so the norm multiply is a no-op and
/// the fold changes no bit.  Anything else (including a NaN scale, which compares unequal) takes the
/// unfused expression.
QWEN4_HC_HD inline bool hc_gr_scale_is_unit(float scale) { return scale == 1.0f; }

/// One channel of the folded inject/write-back term: acc + y * 2*sigmoid(raw/hc), i.e.
/// h[c][d] += y[d] * 2*sigmoid(raw/hc).  Pure host/device arithmetic over hc_inject_weight; the
/// kernel itself writes the precomputed b (hc_inject_weight of the inject dot) through hc_apply, so
/// this function pins the formula, not a second kernel expression.
QWEN4_HC_HD inline float hc_gr_folded_mean_add(float acc, float y, float raw, int hc) {
    return acc + y * hc_inject_weight(raw, hc);
}

/// One stream's contribution to the gated mean with the up projection already folded in: exactly
/// hc_gate_mean_add (trait 5's (1/4) * sigmoid(gate) * Xh), kept as its own name so this file
/// declares the folded-gated-mean rule it launches with.
QWEN4_HC_HD inline float hc_gr_gate_mean_add(float acc, float gate, float xh, int hc) {
    return hc_gate_mean_add(acc, gate, xh, hc);
}

/// The arm, read once: HYPER_QWEN4_HC_GR_FUSED=1 arms the fused GR read; unset, empty, "0" or any
/// other word keeps it off.  Compiled default OFF.
bool hc_gr_fused_enabled();

/// The whole read in two launches, the fused counterpart of hc_read_fused2 (qwen4_hc2.hpp): same
/// signature, same buffers.  Launch A computes the grouped RMSNorm per stream, stages xh and its
/// Q8_1 image (from xs * gamma directly when that stream's scale == 1.0f, from xs * scale * gamma
/// otherwise: today's expression), runs the down GEMV over the merged down/inject matrix and the
/// SiLU/inject epilogues.  Launch B runs the up GEMV folded into the gated mean into h0 and, when
/// asked, the write-back.  down_q8 is lr_stored x (hc*e) Q8_0 values, up_q8 is (hc*e) x lr, both as
/// hc_read_fused2 reads them; lr = lr_stored - hc.  b may be null (the final mixer).  When apply_r
/// is non-null the second launch also writes apply_r = hc_apply(apply_r, apply_h, apply_b), as
/// hc_read_fused2 does.  Returns false without launching -- every output untouched, caller keeps
/// today's path -- when the arm is off, the shape is not hc_gr_matches, or a required buffer is
/// null.  Arithmetic is hc_read_fused2's in its order on both scale branches (see the file head),
/// so the outputs are that path's bit for bit; a build must still prove it on a card (parity test,
/// same-binary A/B), which this change does not do.
bool hc_read_gr_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8, float* xh,
                      float* lo, float* b, float* h0, int hc, int e, int lr_stored, int rows, float eps,
                      void* stream, float* apply_r, const float* apply_h, const float* apply_b);

}  // namespace hyper::qwen4
