// src/hyper/qwen4_hc.hpp - Qwen4's four-stream hyper-connection ("gated residual"), inside the Qwen4 unit.
//
// The math is from RAW/plan/qwen4-2026-12-04/R-B-HC.md and llama.cpp src/models/qwen4exp.cpp
// build_hc_mix/build_hc_combine.  This is the unit's own code; it does not call the inherited 2560-wide
// gated-residual kernels (owner decision 2026-12-04).
//
//   Xh[s,:] = RMS_2048(X[s,:]) * gamma[s,:]       gamma is stored FOLDED (1 + w); use it as-is
//   u       = W_down @ Xh                          rows 0..255 of hc_*_down_inject
//   lo      = silu(u / hc)                         the /hc is INSIDE the silu
//   G[s,:]  = sigmoid(W_up @ lo)
//   h0      = (1/hc) * sum_s G[s,:] * Xh[s,:]       mean over streams, not a sum
//   b[s]    = 2 * sigmoid(W_inj[s] @ Xh / hc)      rows 256..259 of hc_*_down_inject
//   X'[s,:] = X[s,:] + b[s] * h                    h is the branch output
//
// The final mixer is the same read with no inject and no write-back; the model has no output_norm.
#pragma once

#include <cmath>

namespace strata::poly::qwen4 {

#if defined(__CUDACC__)
#define QWEN4_HC_HD __host__ __device__
#else
#define QWEN4_HC_HD
#endif

/// 1 / RMS over one stream of n values.  The sum of squares is fp32.
QWEN4_HC_HD inline float hc_rms_inv(float sumsq, int n, float eps) {
    return 1.f / sqrtf(sumsq / (float) n + eps);
}

/// silu(u / hc): the division is inside the activation.
QWEN4_HC_HD inline float hc_silu_scaled(float u, int hc) {
    const float z = u / (float) hc;
    return z / (1.f + expf(-z));
}

/// 2 * sigmoid(z / hc), the per-stream scatter weight centred on 1.
QWEN4_HC_HD inline float hc_inject_weight(float z, int hc) {
    return 2.f / (1.f + expf(-z / (float) hc));
}

/// Add one stream's contribution (1/hc) * sigmoid(gate) * xh to the branch input.
QWEN4_HC_HD inline float hc_gate_mean_add(float acc, float gate, float xh, int hc) {
    return acc + (1.f / (float) hc) * (1.f / (1.f + expf(-gate))) * xh;
}

/// One channel of the write-back.
QWEN4_HC_HD inline float hc_apply(float x, float h, float b) { return x + b * h; }

void hc_norm(const float* x, const float* gamma, float* xh, int hc, int e, int rows, float eps, void* stream);
/// u has `stride` values a row; the first lr are the down projection.  b (may be null) is the inject.
void hc_pre(const float* u, float* lo, float* b, int hc, int lr, int stride, int rows, void* stream);
void hc_mean(const float* gate, const float* xh, float* h0, int hc, int e, int rows, void* stream);
void hc_combine(float* r, const float* h, const float* b, int hc, int e, int rows, void* stream);

#ifndef __CUDACC__
/// A host reference of one module over explicit arrays, for the numeric test.  Not used by the engine.
/// Layouts: x, gamma, xh are [hc, e]; down is [lr, hc*e]; up is [hc*e, lr]; inject is [hc, hc*e].
inline void hc_mix_ref(const float* x, const float* gamma, const float* down, const float* up,
                       const float* inject, int hc, int e, int lr, float eps, float* xh, float* h0,
                       float* b) {
    const int d = hc * e;
    for (int s = 0; s < hc; ++s) {
        float ss = 0.f;
        for (int i = 0; i < e; ++i) ss += x[s * e + i] * x[s * e + i];
        const float inv = hc_rms_inv(ss, e, eps);
        for (int i = 0; i < e; ++i) xh[s * e + i] = x[s * e + i] * inv * gamma[s * e + i];
    }
    float lo[256];   // the test keeps lr <= 256
    for (int k = 0; k < lr; ++k) {
        float u = 0.f;
        for (int i = 0; i < d; ++i) u += down[k * d + i] * xh[i];
        lo[k] = hc_silu_scaled(u, hc);
    }
    for (int i = 0; i < e; ++i) {
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) {
            float g = 0.f;
            for (int k = 0; k < lr; ++k) g += up[(s * e + i) * lr + k] * lo[k];
            acc = hc_gate_mean_add(acc, g, xh[s * e + i], hc);
        }
        h0[i] = acc;
    }
    if (b) {
        for (int s = 0; s < hc; ++s) {
            float z = 0.f;
            for (int i = 0; i < d; ++i) z += inject[s * d + i] * xh[i];
            b[s] = hc_inject_weight(z, hc);
        }
    }
}
#endif

}  // namespace strata::poly::qwen4
