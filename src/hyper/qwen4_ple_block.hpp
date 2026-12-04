// src/hyper/qwen4_ple_block.hpp - Qwen4's per-layer embedding block on the card, inside the Qwen4 unit.
//
// The math is RAW/plan/qwen4-2026-12-04/R-C-PLE.md section 1.4 and llama.cpp qwen4exp.cpp build_ple:
//
//   key   = ple_key   @ emb            [2048, 8192]  -> 8192
//   value = ple_value @ emb            [2048, 2048]  -> 2048
//   key   = grouped_rms(key,   ple_norm_key)       4 streams of 2048, own RMS each
//   query = grouped_rms(hidden, ple_norm_query)    hidden is the 4-stream residual (8192)
//   s[c]  = dot(key[c], query[c]) / sqrt(2048)
//   gate[c] = sigmoid(sign(s[c]) * sqrt(max(|s[c]|, 1e-6)))
//   gated = repeat(value, 4 streams) * gate        8192
//   norm  = grouped_rms(gated, ple_norm_conv)      the conv input, not gated
//   conv[c,t] = sum(k=0..3) w[k, c] * norm[c, t - (3-k)*3]     dilation 3, history 9
//   result = hidden + gated + silu(conv)           added to all four streams
//
// The projection matrices and the grouped norms are this unit's own kernels; nothing here calls the
// inherited 2560-wide PLE kernel (owner decision 2026-12-04).
#pragma once

#include <cmath>
#include <cstdint>

namespace strata::poly::qwen4 {

#if defined(__CUDACC__)
#define QWEN4_PLE_HD __host__ __device__
#else
#define QWEN4_PLE_HD
#endif

/// The per-stream gate from the indexer dot: sigmoid(sign(s) * sqrt(max(|s|, 1e-6))).
QWEN4_PLE_HD inline float ple_gate_of(float s) {
    const float a = sqrtf(fmaxf(fabsf(s), 1e-6f));
    return 1.f / (1.f + expf(-(s < 0.f ? -a : a)));
}

/// The conv's weight offset: ple_conv1d.weight is [taps, e] with the tap fastest, so channel i's tap k is
/// w[i*taps + k], not w[k*e + i].
QWEN4_PLE_HD inline int ple_conv_weight_index(int channel, int tap, int taps) { return channel * taps + tap; }

/// The conv's source row in the [history | current] buffer: tap 0 is the oldest, tap taps-1 the newest.
QWEN4_PLE_HD inline int ple_conv_source_row(int hist_rows, int row, int tap, int taps, int dil) {
    return hist_rows + row - (taps - 1 - tap) * dil;
}

/// out[s*e + i] = x[s*e + i] * (1/RMS(x[s, :])) * gamma[s*e + i], one RMS a stream.
void ple_norm(const float* x, const float* gamma, float* out, int hc, int e, int rows, float eps, void* stream);

/// The per-stream gate and the 4-way repeat of `value`, into gated (hc*e a row).  s[c] and the gate are
/// computed internally; key and query are the already-normed 8192-wide streams.
void ple_gate(const float* key, const float* query, const float* value, float* gated, int hc, int e, int rows,
              void* stream);

/// The dilated convolution over `hist_rows` history rows and `rows` current rows of `norm`, where `norm` is
/// (hist_rows + rows) rows of e values.  out is the same shape as the current rows.  w is [taps, e], tap-fast
/// as the file stores it: w[k*e + i].  The newest tap is k = taps-1, which reads row hist_rows + r.
void ple_conv(const float* norm, const float* w, float* out, int hc, int e, int taps, int dil, int rows,
              int hist_rows, void* stream);

/// r[s,i] = r[s,i] + gated[s,i] + silu(conv[s,i]) over hc*e values a row.
void ple_add(float* r, const float* gated, const float* conv, int hc, int e, int rows, void* stream);

}  // namespace strata::poly::qwen4
