// src/hyper/arch/qwen4/hyper_connections/qwen4_hc_merge.hpp - Qwen4's one-launch branch merge plus
// inject (hc_merge1), inside the Qwen4 unit.
//
// Today the write-back takes two steps: the inject epilogue (hc_pre and its fused twins) turns the
// raw gate values z into the stored weight b, and a second launch (hc_combine, or the write-back
// folded into hc_combine_norm) applies it.  This module replaces those two launches with one: it
// takes the branch output y (2048 wide) and the four per-stream raw gate values, and writes
//
//   h[c][d] += y[d] * 2*sigmoid(raw[c]/hc)     for c in 0..3, hc pinned to 4
//
// in a single launch.  Nothing calls it yet: the caller keeps today's separate merge and inject
// launches until a same-binary A/B on this card turns the arm on.  The shape follows the reference
// engines' one-launch merge+inject (the reference moe_merge_inject form), with this
// unit's own arithmetic: b comes from hc_inject_weight (qwen4_hc.hpp) and each element goes through
// hc_apply, the same two expressions the separate steps use.
//
// Trap 5, exact (ARCH.md trap 5; MODEL.md section 9; qwen4_hc.hpp):
//   collapse:  h0 = (1/4) * sum_s sigmoid(G[s]) * Xh[s]
//   write-back: X + b*h with b = 2*sigmoid(z/4) a stream, identity carry, no cross-stream matrix.
// This file is only the write-back half: y is the branch output h above, raw[c] is z for stream c
// (the pre-sigmoid inject value, NOT the stored b), and the result is X + b*h per stream.  Both
// paths keep the 1/4 scale of the collapse untouched, and there is no cross-stream mixing here.
//
// Bitwise by construction: b is hc_inject_weight(raw, hc), the expression hc_pre_kernel evaluates
// and stores today (qwen4_hc.hpp:53-55), and the element is hc_apply(x, y, b), x + b*h, the
// expression hc_combine_kernel evaluates today (qwen4_hc.hpp:63, qwen4_hc.cu:87).  The multiply
// and add per element keep that order (b*y, then x + that), each stream's element is independent
// (no sum over c ever forms), and b is computed once per block into shared memory, where a float
// store and load change no bit.  So a device parity test against hc_pre + hc_combine can compare
// bitwise; it has not been run on a card here (host-only change, PENDING).
#pragma once

#include "qwen4_hc.hpp"

namespace hyper::qwen4 {

/// The pinned shape this one-launch merge serves: four streams of 2048.  Anything else is refused
/// before any launch, so the caller keeps today's separate launches.
constexpr int kHcMerge1Hc = 4;
constexpr int kHcMerge1E = 2048;

/// 2*sigmoid(raw/hc), the per-stream inject weight b.  A twin of hc_inject_weight (the expression
/// the inject epilogue stores today); at the pinned hc == 4 it is 2*sigmoid(raw/4), trap 5.
/// Host and device, so the kernel and a host check read the same function.
QWEN4_HC_HD inline float hc_merge1_weight(float raw, int hc) {
    return hc_inject_weight(raw, hc);
}

/// True when this merge serves the shape: hc 4 and e 2048 only.
bool hc_merge1_matches(int hc, int e);

/// The arm, read once: HYPER_QWEN4_HC_MERGE1, default OFF (only the exact word "1" arms it).
/// Arm off means hc_merge1 returns false without launching and the caller keeps today's path.
bool hc_merge1_enabled();

/// The branch merge and inject in one launch: h[t][c][d] += y[t][d] * 2*sigmoid(raw[t][c]/hc),
/// h is [rows, hc, e] four-stream residual updated in place, y is [rows, e] branch output and raw
/// is [rows, hc] pre-sigmoid gate values.  Refusal order, all before any launch: the arm first,
/// then the pinned shape or rows <= 0, then a null h, y or raw.  Any refusal returns false and
/// leaves every output untouched, so the caller keeps the separate merge and inject launches.
/// The stream is the caller's CUDA stream, passed as void* like the other hc entries.
bool hc_merge1(float* h, const float* y, const float* raw, int hc, int e, int rows, void* stream);

}  // namespace hyper::qwen4
