// src/hyper/qwen4_ple_block.cu - the PLE block's grouped norm, gate and dilated convolution on the card.
//
// The arithmetic mirrors the host rule in qwen4_ple_block.hpp.  no softmax, no learned head weights.
#include "qwen4_ple_block.hpp"

#include <cuda_runtime.h>

namespace strata::poly::qwen4 {
namespace {

/// One block per (row, stream); 256 threads reduce e values.
__global__ void ple_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                float* __restrict__ out, int hc, int e, int rows, float eps) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    if (r >= rows || s >= hc) return;
    const float* xr = x + ((size_t) r * (size_t) hc + (size_t) s) * (size_t) e;
    const float* g = gamma + (size_t) s * (size_t) e;
    float* o = out + ((size_t) r * (size_t) hc + (size_t) s) * (size_t) e;
    __shared__ float sh[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xr[i] * xr[i];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = 1.f / sqrtf(sh[0] / (float) e + eps);
    for (int i = threadIdx.x; i < e; i += blockDim.x) o[i] = xr[i] * inv * g[i];
}

/// One block per (row, stream): the key/query dot, the gate, then the value broadcast.
__global__ void ple_gate_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                const float* __restrict__ value, float* __restrict__ gated, int hc, int e,
                                int rows) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    if (r >= rows || s >= hc) return;
    const float* k = key + ((size_t) r * (size_t) hc + (size_t) s) * (size_t) e;
    const float* q = query + ((size_t) r * (size_t) hc + (size_t) s) * (size_t) e;
    const float* v = value + (size_t) r * (size_t) e;
    float* o = gated + ((size_t) r * (size_t) hc + (size_t) s) * (size_t) e;
    __shared__ float sh[256];
    float dot = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) dot += k[i] * q[i];
    sh[threadIdx.x] = dot;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const float sc = sh[0] / sqrtf((float) e);
    const float g = ple_gate_of(sc);
    for (int i = threadIdx.x; i < e; i += blockDim.x) o[i] = v[i] * g;
}

/// One thread per output value: the taps read hist_rows + r - (taps-1-k)*dil.
__global__ void ple_conv_kernel(const float* __restrict__ norm, const float* __restrict__ w,
                                float* __restrict__ out, int hc, int e, int taps, int dil, int rows,
                                int hist_rows) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    if (at >= total) return;
    const int i = (int) (at % (size_t) e);
    const size_t row_c = at / (size_t) e;  // r * hc + s
    const int r = (int) (row_c / (size_t) hc);
    const int c = (int) (row_c % (size_t) hc);
    float acc = 0.f;
    for (int k = 0; k < taps; ++k) {
        const int src = ple_conv_source_row(hist_rows, r, k, taps, dil);
        if (src < 0) continue;  // before the sequence's start is a zero row, as the ring holds
        acc += w[ple_conv_weight_index(i, k, taps)] *
               norm[((size_t) src * (size_t) hc + (size_t) c) * (size_t) e + (size_t) i];
    }
    out[at] = acc;
}

__global__ void ple_add_kernel(float* __restrict__ r, const float* __restrict__ gated,
                               const float* __restrict__ conv, int hc, int e, int rows) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    if (at >= total) return;
    const float c = conv[at];
    const float silu = c / (1.f + expf(-c));
    r[at] += gated[at] + silu;
}

}  // namespace

void ple_norm(const float* x, const float* gamma, float* out, int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    ple_norm_kernel<<<dim3(rows, hc), 256, 0, (cudaStream_t) stream>>>(x, gamma, out, hc, e, rows, eps);
}

void ple_gate(const float* key, const float* query, const float* value, float* gated, int hc, int e, int rows,
              void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    ple_gate_kernel<<<dim3(rows, hc), 256, 0, (cudaStream_t) stream>>>(key, query, value, gated, hc, e, rows);
}

void ple_conv(const float* norm, const float* w, float* out, int hc, int e, int taps, int dil, int rows,
              int hist_rows, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || taps <= 0) return;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    const int threads = 256;
    const int blocks = (int) ((total + threads - 1) / threads);
    ple_conv_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(norm, w, out, hc, e, taps, dil, rows, hist_rows);
}

void ple_add(float* r, const float* gated, const float* conv, int hc, int e, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    const int threads = 256;
    const int blocks = (int) ((total + threads - 1) / threads);
    ple_add_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(r, gated, conv, hc, e, rows);
}

}  // namespace strata::poly::qwen4
