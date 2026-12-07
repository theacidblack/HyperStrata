// src/hyper/qwen4_attn_chain.hpp - Qwen4's fused attention-chain steps, inside the Qwen4 unit.
//
// The decode path runs one attention layer a token as a string of small launches: the K projection's norm and
// rope, the K and V q4_0 stores, then the attention output's sigmoid gate and the Q8_1 image the output
// projection reads.  At one row each launch is mostly launch cost, so this unit folds two of those stretches
// into one launch each.  The arithmetic is the existing kernels' exactly; only the launch count changes.
//
//   1. kv_norm_store_q4_pair(): head_norm_rope(kraw) into a scratch row, then store_q4 of that row and of the
//      raw v row, in one launch.  The bytes in the q4_0 K and V caches are identical to the three-call path.
//   2. attn_gate_mul_q8(): mul_sigmoid(att, gate), then native_quantize_q8_1 over the gated rows, in one
//      launch.  The gated floats and the Q8_1 block bytes are identical to the two-call path.
#pragma once

#include <cstdint>

namespace strata::poly::qwen4 {

/// One launch for a decode row's K and V q4_0 cache writes.
///
/// kraw: n_kv * head_dim floats a row, the raw K projection (before norm and rope).
/// vraw: n_kv * head_dim floats a row, the raw V projection.
/// k_norm: head_dim floats, the folded per-head K norm weight.
/// kq, ks: the Q4_0 K cache; vq, vs: the Q4_0 V cache.  A row is n_kv * head_dim / 2 quants and
///         n_kv * head_dim / 32 fp16 scales, as store_q4 writes them.
///
/// The K head is RMS-normed over `dim` with `eps`, multiplied by k_norm, then the first `n_rot` values take
/// partial RoPE in the NEOX pairing at the row's position; that row is quantized with store_q4's exact math.
/// The V head is quantized as it is.  `rows` tokens start at `pos`; with `at` non-null the first row's position
/// is read from the card when the launch runs, as head_norm_rope and store_q4_at do for a recorded launch.
void kv_norm_store_q4_pair(const float* kraw, const float* vraw, const float* k_norm, uint8_t* kq, uint16_t* ks,
                           uint8_t* vq, uint16_t* vs, int dim, int n_kv, int n_rot, float theta_scale,
                           int64_t pos, int rows, float eps, void* stream, const long long* at = nullptr);

/// One launch for the attention output's sigmoid gate and the Q8_1 image the output projection consumes.
///
/// acc: `rows` groups of `n` floats, the attention output; each is multiplied in place by sigmoid(gate), as
///      mul_sigmoid(acc, gate, n, rows, g_stride, one_gate) does.  The rows are the call's n_head * n rows,
///      group r's gate at gate + r * g_stride.
/// q8: the Q8_1 blocks of the gated values, as native_quantize_q8_1(acc, q8, n * rows, 1) writes them:
///     32 int8 codes behind one fp16 scale and one fp16 sum (36 bytes a block), the blocks flat over the rows.
void attn_gate_mul_q8(float* acc, const float* gate, void* q8, int n, int rows, int g_stride, bool one_gate,
                      void* stream);

}  // namespace strata::poly::qwen4
