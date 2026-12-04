// src/hyper/qwen4_hc.cu - Qwen4's hyper-connection kernels, inside the Qwen4 unit.
//
// Four streams of 2048 are held per token as one 8192 vector, stream-major.  These four launches are the
// module: grouped RMSNorm, the down/inject epilogues, the gated mean, and the write-back.  The two matrix
// products go through the unit's existing lin() (Q8_0 weights).  See qwen4_hc.hpp for the formulas.
#include "qwen4_hc.hpp"

#include <algorithm>

#include <cuda_runtime.h>

namespace strata::poly::qwen4 {
namespace {

__global__ void hc_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                               float* __restrict__ xh, int hc, int e, float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const float* xs = x + (size_t) t * hc * e + (size_t) s * e;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xs[i] * xs[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    const float* g = gamma + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = xs[i] * inv * g[i];
}

__global__ void hc_pre_kernel(const float* __restrict__ u, float* __restrict__ lo, float* __restrict__ b,
                              int hc, int lr, int stride) {
    const int t = blockIdx.x;
    const float* row = u + (size_t) t * stride;
    if (threadIdx.x < lr) lo[(size_t) t * lr + threadIdx.x] = hc_silu_scaled(row[threadIdx.x], hc);
    if (b && threadIdx.x < hc) b[(size_t) t * hc + threadIdx.x] = hc_inject_weight(row[lr + threadIdx.x], hc);
}

__global__ void hc_mean_kernel(const float* __restrict__ gate, const float* __restrict__ xh,
                               float* __restrict__ h0, int hc, int e) {
    const int t = blockIdx.x;
    const float* g = gate + (size_t) t * hc * e;
    const float* x = xh + (size_t) t * hc * e;
    float* out = h0 + (size_t) t * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], x[(size_t) s * e + i], hc);
        out[i] = acc;
    }
}

__global__ void hc_combine_kernel(float* __restrict__ r, const float* __restrict__ h,
                                  const float* __restrict__ b, int hc, int e, size_t total) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t t = i / (size_t) (hc * e);
        const int rem = (int) (i - t * (size_t) (hc * e));
        const int s = rem / e, d = rem - s * e;
        r[i] = hc_apply(r[i], h[(size_t) t * e + d], b[t * hc + s]);
    }
}

}  // namespace

void hc_norm(const float* x, const float* gamma, float* xh, int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid(hc, rows);
    hc_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, gamma, xh, hc, e, eps);
}

void hc_pre(const float* u, float* lo, float* b, int hc, int lr, int stride, int rows, void* stream) {
    if (rows <= 0) return;
    hc_pre_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(u, lo, b, hc, lr, stride);
}

void hc_mean(const float* gate, const float* xh, float* h0, int hc, int e, int rows, void* stream) {
    if (rows <= 0) return;
    hc_mean_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(gate, xh, h0, hc, e);
}

void hc_combine(float* r, const float* h, const float* b, int hc, int e, int rows, void* stream) {
    const size_t total = (size_t) rows * hc * e;
    if (total == 0) return;
    const int grid = (int) std::min<size_t>(65535, (total + 255) / 256);
    hc_combine_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, h, b, hc, e, total);
}

}  // namespace strata::poly::qwen4
