// src/hyper/arch/qwen4/hyper_connections/qwen4_hc_plan72.hpp - Qwen4's hyper-connection read in the plan72 fused
// form, tailored to this unit, inside the Qwen4 unit.
//
// Only the form is ported; no reference code is copied. Pinned here:
// 4 streams, width 2048 a stream (8192 in all), rank 256, one token a row at decode (rows is a launch count;
// a decode call is rows == 1). The tile map below is the plan72 form's cn geometry at that shape: 8 half-streams of
// 1024, down rows in groups of 32, inject rows after the 256 rank rows.
//
// What is taken from the plan72 form:
//   1. The previous branch's write-back is folded into this read. R' = R + b_prev * h_prev is formed a stream
//      before the norm (the cn_x / hc_up_pre form), and R' is written to the out residual in the up launch
//      (the hc_up_rout form), not by a separate combine launch ahead of the read.
//   2. The norm scale is factored onto partial dots. px = R' * gamma is staged unscaled a half-stream, the
//      down dot is accumulated per half-stream, and rs[c] = rsqrtf(sum of squares a stream / 2048 + eps) is
//      applied in the cn_lo order: v = sum_c fma(rs[c], p[2c] + p[2c+1], v), then lo = silu(v / 4).
//      The up epilogue likewise forms (px * rs) * sigmoid(G) a stream and sums the terms unscaled.
//   3. The collapse divides once at the end (the plan72 form's mixed = sum / HC), in hc_plan72_mixed_divide below.
//
// What is not taken, because it cannot run on this rig or in this unit: TMA tensor maps and mbarrier bulk
// copies, the one-CTA-a-SM work queue with global counters and programmatic dependent launch, the int8
// tensor-core products, the BF16 8-bit copies and int8-row copies with Q8_1 activations, the router top-10
// (512 experts at Flash-Next width; the 2048 build of hc_fused refuses a router), and the wide-window tiling
// past 8 tokens. Weights here are the unit's GGUF Q8_0 (34-byte blocks); px and lo stay f32 for the dots.
//
// Traits carried over unchanged (ARCH.md traps 4 and 5, MODEL.md section 5):
//   trait 4: the hyper-connection gamma is stored folded as 1 + w. The stored F32 value IS the multiplier;
//            use it as-is and do not add 1. px below is R' * gamma with gamma exactly as stored.
//   trait 5: the collapse is h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s], and the write-back is X + b*h with
//            b = 2*sigmoid(z/4), one b a stream, identity carry, no cross-stream matrix. This arm's b output
//            is that b (hc_inject_weight of the inject dot); the folded previous write-back in (1) is the
//            same X + b*h with a previous branch's b and h.
//
// Where the plan72 form's order differs from this unit's (qwen4_hc.hpp / qwen4_hc2.cu), and both arms stay live:
//   (a) R' is formed here with fmaf(h_prev, b_prev, R) and written whole to apply_r (the plan72 form's R_out; alias
//       apply_r to resid for the in-place form). qwen4_hc2.cu instead increments a distinct apply_r in its
//       second launch and forbids that buffer being the read's residual. Same signature, different meaning
//       of apply_r: do not swap callers between the arms without reading this.
//   (b) rs is applied to the per-half-stream partial dots and to px in the up epilogue here; the unit's path
//       scales Xh first and dots the scaled row. Same formula, different bits, and no Q8_1 image of scaled
//       Xh is formed here. The sum-of-squares reduction itself keeps this unit's 256-thread tree (the plan72 form
//       sums warp sums in warp order), and rs here is rsqrtf (the plan72 form) where hc_rms_inv is 1/sqrtf.
//   (c) The collapse sum here is unscaled a term, divided by 4 once at the end; hc_gate_mean_add applies
//       (1/hc) a term. Same formula, different rounding.
//   (d) The plan72 form emits the raw inject dot and applies 2*sigmoid(raw/hc) at the next read. This arm emits b
//       already sigmoided, as the unit's path does, so b stays drop-in compatible.
//   (e) lo here uses hc_silu_scaled (expf, as the unit) where the cn_lo silu uses __expf. The down dot
//       here is the unit's Q8_0 block walk over px (block sums scaled, then warp tree) where the 8-bit
//       form walks 8-value chunks with per-chunk scales.
// So this arm is NOT bit-identical to hc_read_fused2 or the five calls where (a)-(e) bite. It ships OFF:
// only a same-binary A/B on this card decides between the arms. Unmeasured stays PENDING.
//
// Arm: HYPER_QWEN4_HC_PLAN72, read once in hc_plan72_enabled(), compiled default OFF (only the exact word
// "1" arms it). With the arm off, or on a shape mismatch, or on a null required buffer, hc_read_plan72_fused
// returns false before any launch and leaves every output untouched, so the caller keeps today's path.
// No caller is wired in this change; the orchestrator wires it.
#pragma once

#include "qwen4_hc.hpp"

namespace hyper::qwen4 {

/// The pinned shape this read serves: hc 4, e 2048, lr 256 only (qwen4_hc2.cu's shape).
constexpr int kHcPlan72Hc = 4;
constexpr int kHcPlan72E = 2048;
constexpr int kHcPlan72Lr = 256;

/// The plan72 cn tile map at this shape (hc_fused.cu: CN_HS / CN_W / CN_RG / CN_G / CN_ND / CN_ROWS).
constexpr int kHcPlan72HalfWidth = kHcPlan72E / 2;                       // 1024 values a half-stream
constexpr int kHcPlan72HalfStreams = 2 * kHcPlan72Hc;                    // 8
constexpr int kHcPlan72RowGroup = 32;                                    // down rows an item
constexpr int kHcPlan72DownGroups = kHcPlan72Lr / kHcPlan72RowGroup;     // 8
constexpr int kHcPlan72DownItems = kHcPlan72DownGroups * kHcPlan72HalfStreams + kHcPlan72HalfStreams;  // 72
constexpr int kHcPlan72StoredRows = kHcPlan72Lr + kHcPlan72Hc;           // 260: rank rows, then inject rows
constexpr int kHcPlan72BlocksPerHalf = kHcPlan72HalfWidth / 32;          // Q8_0 blocks a half-stream, 32

/// True when this plan72 form read serves the shape: hc 4, e 2048, lr 256 only.
constexpr bool hc_plan72_matches(int hc, int e, int lr) {
    return hc == kHcPlan72Hc && e == kHcPlan72E && lr == kHcPlan72Lr;
}

/// The cn item map: items 0..63 are the down row groups (group a item, half-stream an item within the
/// group), items 64..71 are the inject rows over the half-streams. Out of range is -1.
constexpr int hc_plan72_item_hs(int item) {
    return item >= 0 && item < kHcPlan72DownGroups * kHcPlan72HalfStreams
               ? item % kHcPlan72HalfStreams
               : (item >= kHcPlan72DownGroups * kHcPlan72HalfStreams && item < kHcPlan72DownItems
                      ? item - kHcPlan72DownGroups * kHcPlan72HalfStreams
                      : -1);
}
constexpr int hc_plan72_item_row0(int item) {
    return item >= 0 && item < kHcPlan72DownGroups * kHcPlan72HalfStreams
               ? (item / kHcPlan72HalfStreams) * kHcPlan72RowGroup
               : (item >= kHcPlan72DownGroups * kHcPlan72HalfStreams && item < kHcPlan72DownItems
                      ? kHcPlan72Lr
                      : -1);
}
constexpr int hc_plan72_item_nrows(int item) {
    return item >= 0 && item < kHcPlan72DownGroups * kHcPlan72HalfStreams
               ? kHcPlan72RowGroup
               : (item >= kHcPlan72DownGroups * kHcPlan72HalfStreams && item < kHcPlan72DownItems
                      ? kHcPlan72Hc
                      : -1);
}
constexpr bool hc_plan72_item_is_inject(int item) {
    return item >= kHcPlan72DownGroups * kHcPlan72HalfStreams && item < kHcPlan72DownItems;
}
constexpr int hc_plan72_item_stream(int item) {
    const int hs = hc_plan72_item_hs(item);
    return hs < 0 ? -1 : hs / 2;
}
constexpr int hc_plan72_item_half(int item) {
    const int hs = hc_plan72_item_hs(item);
    return hs < 0 ? -1 : hs % 2;
}

/// Launch A blocks a row: one block a group of 32 stored down/inject rows, each block walking all eight
/// half-streams (the item map's groups, without paying a block per item at decode).
constexpr int hc_plan72_launch_groups(int lr_stored) {
    return lr_stored > 0 ? (lr_stored + kHcPlan72RowGroup - 1) / kHcPlan72RowGroup : 0;
}

/// Launch B blocks a row: 128 channels a block over e.
constexpr int kHcPlan72UpThreads = 128;
constexpr int hc_plan72_up_blocks(int e) {
    return e > 0 ? (e + kHcPlan72UpThreads - 1) / kHcPlan72UpThreads : 0;
}

/// One element of the folded previous write-back, the plan72 form's order: R' = fma(h_prev, b_prev, R).
QWEN4_HC_HD inline float hc_plan72_apply_prev(float r, float h_prev, float b_prev) {
    return fmaf(h_prev, b_prev, r);
}

/// One stream's term of the folded gated mean, the plan72 form's order: acc + Xh * sigmoid(gate), where Xh here is
/// the stored px * rs (launch A writes it as xh). No 1/hc here; hc_plan72_mixed_divide divides once.
QWEN4_HC_HD inline float hc_plan72_gate_mean_add(float acc, float gate, float xh) {
    return acc + xh * (1.f / (1.f + expf(-gate)));
}

/// The collapse's one division at the end: h0 = (sum of the hc_plan72_gate_mean_add terms) / hc.
QWEN4_HC_HD inline float hc_plan72_mixed_divide(float acc, int hc) { return acc / (float) hc; }

/// The arm, read once: HYPER_QWEN4_HC_PLAN72=1 arms the plan72 form read; unset, empty, "0" or any other
/// word keeps it off. Compiled default OFF.
bool hc_plan72_enabled();

/// The whole read in two launches, the plan72 form counterpart of hc_read_fused2 (same buffer shapes):
/// launch A forms R' (when apply_r is non-null), stages px = R' * gamma unscaled, dots the down/inject
/// matrix per half-stream over px, applies rs to the partials in cn_lo's order, and writes lo, b and
/// xh = px * rs; launch B folds the up projection into the gated mean by hc_plan72_gate_mean_add, divides
/// once by hc_plan72_mixed_divide's rule into h0, and writes R' whole to apply_r. down_q8 is
/// lr_stored x (hc*e) Q8_0 values, up_q8 is (hc*e) x lr, both as hc_read_fused2 reads them;
/// lr = lr_stored - hc. b may be null (the final mixer). apply_b may be null (b = 1 a stream, as
/// hc_read_fused2). apply_r semantics are the plan72 form's R_out, not qwen4_hc2.cu's (see (a) in the file head):
/// alias apply_r to resid for the in-place form. Returns false without launching -- every output
/// untouched, caller keeps today's path -- when the arm is off, the shape is not hc_plan72_matches, or a
/// required buffer is null.
bool hc_read_plan72_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8,
                          float* xh, float* lo, float* b, float* h0, int hc, int e, int lr_stored, int rows,
                          float eps, void* stream, float* apply_r, const float* apply_h,
                          const float* apply_b);

}  // namespace hyper::qwen4
