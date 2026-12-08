// src/hyper/arch/qwen4/ple/qwen4_ple_block.cu - the PLE block's grouped norm, gate and dilated convolution on the card.
//
// The arithmetic mirrors the host rule in qwen4_ple_block.hpp.  no softmax, no learned head weights.
#include "qwen4_ple_block.hpp"

#include <cuda_runtime.h>

namespace hyper::qwen4 {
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

// The fused post-op.  Its shape follows the reference engines' native_ple_postops idea, reimplemented
// here; no code was copied.  One row a block for the norms, one value a thread for the conv, and the
// ring is read and written by position inside the kernels so the host issues no per-row copy.
//
// Order note: the split path takes the conv's history from the ring with a host-issued copy between
// the gate's norm and the conv, then has ple_conv read that scratch.  Here the history gather runs at
// the top of the first kernel and the conv reads the same scratch rows, so the arithmetic and the tap
// order are unchanged; only the moment the ring is read moves, into the kernel.

/// norm(key), norm(query), the per-stream gate and the value broadcast, for one (row, stream) block.
__device__ __forceinline__ void ple_normgate_stream(const float* __restrict__ xr,
                                                    const float* __restrict__ xq,
                                                    const float* __restrict__ gk,
                                                    const float* __restrict__ gq,
                                                    const float* __restrict__ v, float* __restrict__ kn,
                                                    float* __restrict__ qn, float* __restrict__ gat,
                                                    int e, float eps, float* sh) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xr[i] * xr[i];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const float invk = 1.f / sqrtf(sh[0] / (float) e + eps);
    for (int i = threadIdx.x; i < e; i += blockDim.x) kn[i] = xr[i] * invk * gk[i];
    __syncthreads();
    float sq = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) sq += xq[i] * xq[i];
    sh[threadIdx.x] = sq;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const float invq = 1.f / sqrtf(sh[0] / (float) e + eps);
    for (int i = threadIdx.x; i < e; i += blockDim.x) qn[i] = xq[i] * invq * gq[i];
    __syncthreads();
    float dot = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) dot += kn[i] * qn[i];
    sh[threadIdx.x] = dot;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const float g = ple_gate_of(sh[0] / sqrtf((float) e));
    for (int i = threadIdx.x; i < e; i += blockDim.x) gat[i] = v[i] * g;
}

/// One block per (row, stream): the norm+gate half alone, the split path's first three calls in one.
__global__ void ple_postops_normgate_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                            const float* __restrict__ value,
                                            const float* __restrict__ gamma_key,
                                            const float* __restrict__ gamma_query,
                                            float* __restrict__ keyn, float* __restrict__ qn,
                                            float* __restrict__ gated, int hc, int e, int rows,
                                            float eps) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= rows || c >= hc) return;
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t base = (size_t) r * hce + (size_t) c * (size_t) e;
    const size_t co = (size_t) c * (size_t) e;
    __shared__ float sh[256];
    ple_normgate_stream(key + base, query + base, gamma_key + co, gamma_query + co,
                        value + (size_t) r * (size_t) e, keyn + base, qn + base, gated + base, e, eps, sh);
}

/// One block per (row, stream) for the norms, plus one block per (history row, stream): the history
/// rows are read from the ring by position, so the ring's older rows survive until the conv has them.
__global__ void ple_postops_prepare_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                           const float* __restrict__ value,
                                           const float* __restrict__ gamma_key,
                                           const float* __restrict__ gamma_query,
                                           const float* __restrict__ gamma_conv,
                                           float* __restrict__ keyn, float* __restrict__ qn,
                                           float* __restrict__ gated, float* __restrict__ normbuf,
                                           const float* __restrict__ ring, int ring_rows, int64_t pos0,
                                           int hc, int e, int rows, int hist_rows, float eps) {
    const int b = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= hc) return;
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t co = (size_t) c * (size_t) e;
    if (b >= rows) {
        const int i = b - rows;
        if (i >= hist_rows) return;
        float* dst = normbuf + (size_t) i * hce + co;
        const int64_t p = pos0 - hist_rows + i;
        if (p < 0) {
            for (int j = threadIdx.x; j < e; j += blockDim.x) dst[j] = 0.f;
            return;
        }
        const float* src = ring + (size_t) (p % ring_rows) * hce + co;
        for (int j = threadIdx.x; j < e; j += blockDim.x) dst[j] = src[j];
        return;
    }
    const size_t base = (size_t) b * hce + co;
    __shared__ float sh[256];
    ple_normgate_stream(key + base, query + base, gamma_key + co, gamma_query + co,
                        value + (size_t) b * (size_t) e, keyn + base, qn + base, gated + base, e, eps, sh);
    __syncthreads();
    // norm(gated, gamma_conv), the split path's fourth call, into the chunk's row of the scratch.
    const float* gat = gated + base;
    const float* gc = gamma_conv + co;
    float* out = normbuf + (size_t) (hist_rows + b) * hce + co;
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += gat[i] * gat[i];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = 1.f / sqrtf(sh[0] / (float) e + eps);
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = gat[i] * inv * gc[i];
}

/// One thread per value: the conv over the scratch rows, silu, the add into r, and the ring write.
__global__ void ple_postops_convadd_kernel(float* __restrict__ r, const float* __restrict__ gated,
                                           const float* __restrict__ normbuf, const float* __restrict__ w,
                                           float* __restrict__ ring, int ring_rows, int64_t pos0, int hc,
                                           int e, int taps, int dil, int rows, int hist_rows) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    if (at >= total) return;
    const int i = (int) (at % (size_t) e);
    const size_t row_c = at / (size_t) e;  // r * hc + c
    const int r_i = (int) (row_c / (size_t) hc);
    const int c = (int) (row_c % (size_t) hc);
    float acc = 0.f;
    for (int k = 0; k < taps; ++k) {
        const int src = ple_conv_source_row(hist_rows, r_i, k, taps, dil);
        if (src < 0) continue;  // before the sequence's start is a zero row, as the ring holds
        acc += w[ple_conv_weight_index(i, k, taps)] *
               normbuf[((size_t) src * (size_t) hc + (size_t) c) * (size_t) e + (size_t) i];
    }
    const float silu = acc / (1.f + expf(-acc));
    r[at] += gated[at] + silu;
    const size_t slot = (size_t) ((pos0 + r_i) % ring_rows);
    ring[slot * (size_t) hc * (size_t) e + (size_t) c * (size_t) e + (size_t) i] =
        normbuf[((size_t) (hist_rows + r_i) * (size_t) hc + (size_t) c) * (size_t) e + (size_t) i];
}

}  // namespace

namespace {
int g_ple_launches = 0;   // host-side count of the wrappers' launches; see ple_launch_count()
}

void ple_norm(const float* x, const float* gamma, float* out, int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    ++g_ple_launches;
    ple_norm_kernel<<<dim3(rows, hc), 256, 0, (cudaStream_t) stream>>>(x, gamma, out, hc, e, rows, eps);
}

void ple_gate(const float* key, const float* query, const float* value, float* gated, int hc, int e, int rows,
              void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    ++g_ple_launches;
    ple_gate_kernel<<<dim3(rows, hc), 256, 0, (cudaStream_t) stream>>>(key, query, value, gated, hc, e, rows);
}

void ple_conv(const float* norm, const float* w, float* out, int hc, int e, int taps, int dil, int rows,
              int hist_rows, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || taps <= 0) return;
    ++g_ple_launches;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    const int threads = 256;
    const int blocks = (int) ((total + threads - 1) / threads);
    ple_conv_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(norm, w, out, hc, e, taps, dil, rows, hist_rows);
}

void ple_add(float* r, const float* gated, const float* conv, int hc, int e, int rows, void* stream) {
    if (rows <= 0) return;
    ++g_ple_launches;
    const size_t total = (size_t) rows * (size_t) hc * (size_t) e;
    const int threads = 256;
    const int blocks = (int) ((total + threads - 1) / threads);
    ple_add_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(r, gated, conv, hc, e, rows);
}

void ple_postops_normgate(const float* key, const float* query, const float* value, const float* gamma_key,
                          const float* gamma_query, float* keyn, float* qn, float* gated, int hc, int e,
                          int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    if (key == nullptr || query == nullptr || value == nullptr || gamma_key == nullptr ||
        gamma_query == nullptr || keyn == nullptr || qn == nullptr || gated == nullptr)
        return;
    ++g_ple_launches;
    ple_postops_normgate_kernel<<<dim3(rows, hc), 256, 0, (cudaStream_t) stream>>>(
        key, query, value, gamma_key, gamma_query, keyn, qn, gated, hc, e, rows, eps);
}

void ple_postops(const float* key, const float* query, const float* value, const float* gamma_key,
                 const float* gamma_query, const float* gamma_conv, const float* w, float* keyn, float* qn,
                 float* gated, float* normbuf, float* ring, int ring_rows, int64_t pos0, float* r, int hc,
                 int e, int taps, int dil, int rows, int hist_rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || taps <= 0) return;
    if (key == nullptr || query == nullptr || value == nullptr || gamma_key == nullptr ||
        gamma_query == nullptr || gamma_conv == nullptr || w == nullptr || keyn == nullptr ||
        qn == nullptr || gated == nullptr || normbuf == nullptr || ring == nullptr || r == nullptr)
        return;
    if (ring_rows <= 0 || pos0 < 0) return;
    ++g_ple_launches;
    ple_postops_prepare_kernel<<<dim3(rows + hist_rows, hc), 256, 0, (cudaStream_t) stream>>>(
        key, query, value, gamma_key, gamma_query, gamma_conv, keyn, qn, gated, normbuf, ring, ring_rows,
        pos0, hc, e, rows, hist_rows, eps);
    ++g_ple_launches;
    // One thread an output value.  128 threads a block, not 256, so a one-row decode's 8192 values fill 64
    // blocks on the 46-SM rig instead of 32; every value is independent, so the finer split reorders nothing.
    const int blocks = ple_postops_conv_blocks(rows, hc, e);
    ple_postops_convadd_kernel<<<blocks, kPlePostopsThreads, 0, (cudaStream_t) stream>>>(
        r, gated, normbuf, w, ring, ring_rows, pos0, hc, e, taps, dil, rows, hist_rows);
}

int ple_launch_count() { return g_ple_launches; }
void ple_launch_reset() { g_ple_launches = 0; }

}  // namespace hyper::qwen4
