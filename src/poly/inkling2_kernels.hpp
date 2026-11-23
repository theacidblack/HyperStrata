// src/poly/inkling2_kernels.hpp - the kernels only Inkling 2's layers use (inkling2.cpp): the mix over the residual
// streams, the loop controllers, the short convolutions, the clips, the attention and SiTU.  CUDA only for now.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// The residual streams a mix reads: the earlier blocks' inputs and the current stream, a row a token each.
struct InkStates {
    static constexpr int kMax = 6;
    const float* p[kMax] = {};
    int n = 0;
};

/// The model's attention over the depth: each of a token's n states is RMS-normed (eps 1e-6, no weight), scored
/// against a learned query (their dot product over sqrt(n_embd)), and the softmax of the scores weighs the normed
/// states' sum.  `query` holds n_query queries of n_embd; out[j] gets query j's rows.
void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream);

/// out = [rms_norm(cur) | rms_norm(msg)] a token (eps 1e-6, no weight): what a loop controller's down matrix takes.
void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream);

/// out = cur - tanh(forget) * cur + tanh(gain) * msg, n values.  out may be cur.
void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream);

/// The causal short convolution with its residual, for `rows` tokens of `channels` values:
/// out = (x[t] + sum_j x[t - taps + 1 + j] * w[j]) * norm, and each row's `taps - 1` inputs before the next one.
/// `state` holds the taps - 1 inputs before the first token, oldest first, a row of channels each, and is left
/// holding the last taps - 1 of this call's.  out is not x.
void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream);

/// One token's ink_conv() (no dyn, one head) and its state, out written, then the stream acc updated: mode 0
/// acc = acc + out * a (axpy()), mode 1 keep = acc and then acc = out, mode 2 acc = out.  The same bits.
void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream);

/// Each head's `dim` values, times scale (null: none; [dim] a head), brought down to an L2 norm of at most `thr`
/// (the norm has 1e-6 added), then times tau = 1 + alpha * log(max(1, (pos + row + 1) / floor)) when alpha > 0.
/// With `at` (a recorded launch), row t's position is what the card holds at at[2 * t] when it runs.
void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at = nullptr);

/// Each head's `dim` values divided by their RMS (eps inside the root, no weight).
void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream);

/// logits[i] = cap * tanh(logits[i] / cap) for the first n_keep, -infinity for the rest of n_all, a row each.
void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream);

/// The routed experts' SiTU: h = beta * tanh(gate / beta) * sigmoid(gate) * (lb * tanh(up / lb)), the gate and up
/// rows of `gu` (n_ff each a row), with ExpertScales' per-expert products first, as swiglu_clamp_rows() takes them.
/// With lb 0 the up value is not bounded.
void situ_rows(const float* gu, float* h, int n_ff, int rows, float beta, float lb, void* stream,
               const ExpertScales* es = nullptr);

/// The attention of `rows` tokens from position pos over the keys and values of a q4_0 cache.  A key at distance
/// d = the query's position - its own scores scale * q.k + bias(d) - sink, where bias(d) is the dot product of the
/// query's n_rel values (r) with rel_bias's column d, and 0 from `extent` on; a softmax with one more term of
/// score 0 weighs the values.  With `window` > 0 only the keys at distances under it are read.  The cache's row
/// of a position is the position, or its remainder by `ring` when ring > 0.  Head h reads the keys of head
/// h / (n_head / n_kv).  `score` is scratch of ink_attend_floats() a token.  The q4_0 row is expanded into a small
/// fp16 workspace in shared memory and read exactly as upstream's fp16 lane does.
struct InkAttn {
    const float* q = nullptr;        ///< rows * n_head * dim
    const float* r = nullptr;        ///< rows * n_head * n_rel
    const float* sink = nullptr;     ///< rows * n_head
    Kvq4 keys;                       ///< n_kv * dim values a cache row, in nibbles and scales
    Kvq4 vals;
    const float* rel_bias = nullptr; ///< n_rel values a distance, `extent` distances
    const float* gate = nullptr;     ///< rows * n_head * dim: out times sigmoid(gate); null: none
    float* out = nullptr;            ///< rows * n_head * dim
    float* score = nullptr;
    size_t score_n = 0;
    int64_t pos = 0;
    /// A recorded launch: token t's position is what the card holds at at[2 * t] when the launch runs, and `room`
    /// is the most rows such a token reads (what the launches are sized for).
    const long long* at = nullptr;
    int room = 0;
    int rows = 0, n_head = 0, n_kv = 0, dim = 0, n_rel = 0, extent = 0, window = 0, ring = 0;
    float scale = 1.f;
    /// INKLING2_Q4_FUSED=1: read the q4_0 rows where they lie instead of expanding each into the fp16 workspace.
    bool q4_fused = false;
    /// INKLING2_Q4_CHECK=1 (debug): compute each checked row by both reads, keep the workspace result, and report the
    /// largest difference once a site through `check` (3 maxima, then 3 unsigned long long counts).
    bool q4_check = false;
    float* check = nullptr;
};
void ink_attend(const InkAttn& a, void* stream);
/// ink_attend() of a prompt batch on the tensor cores, FlashAttention-2's way: heads of 128 values, up to 4 on a key
/// head, 16 relative values, positions on the host.  True when it launched; false where it does not take them, and
/// the caller runs ink_attend().
bool ink_attend_batch(const InkAttn& a, void* stream);

/// The floats of scratch ink_attend() needs for a token that reads up to `keys` keys.
size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys);

}  // namespace strata::poly
