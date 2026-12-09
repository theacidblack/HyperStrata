// src/hyper/arch/qwen4/attention/qsa/cache.cu - the Qwen4 QSA indexer cache's per-token helpers.
//
// Stores a raw key (f16, q8_0 or q4_0) and builds one query head (norm then RoPE) exactly as the
// host test does.  Split from attention/qwen4_qsa.cu (T29-T32); every body moved unchanged.
#include "../qwen4_qsa.hpp"

#include "kernels/misc/fwht.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace hyper::qwen4 {
namespace {

__device__ __forceinline__ uint16_t f2h(float f) { return *reinterpret_cast<const uint16_t*>(&__float2half(f)); }

constexpr int kQsaPackedQ8 = 1;
constexpr int kQsaPackedQ4 = 2;

template <int Fmt>
__device__ __forceinline__ int qsa_packed_key_bytes() {
    return (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2) + (kQsaDim / 32) * 2;
}

// `p` is a device position (at), non-null in a recorded launch: the row's place is read when the launch runs, so a
// replayed graph stores at the token it is replayed for, never at the one the recording was made at.
// One CTA (kQsaDim threads) a token: the whole 128-wide key is in shared, so the indexer rotation (Rot) can run
// on it in place before the f16 pack.  The rotation is the same orthonormal Hadamard the KV cache uses; see the
// order note in qwen4_qsa.hpp.  Rot is a template parameter, so the control arm runs no transform at all.
template <bool At, bool Rot>
__global__ void qsa_store_raw_kernel(const float* __restrict__ raw, uint16_t* __restrict__ cache, int64_t pos0,
                                     int rows, int dim, const long long* __restrict__ p) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int d = threadIdx.x;
    __shared__ float sh[kQsaDim];
    __shared__ float scratch[kQsaDim];
    sh[d] = raw[(size_t) r * (size_t) dim + d];
    __syncthreads();
    if (Rot) {
        hyper::fwht_head_shared(sh, scratch, kQsaDim);
        __syncthreads();
    }
    const int64_t base = At ? p[0] : pos0;
    cache[(size_t) (base + r) * (size_t) dim + d] = f2h(sh[d]);
}

/// One block a (row, head): norm then rope, exactly as qsa_query_head() on the host.  The query is not rotated
/// here: the score kernel rotates it once per row, after the RoPE, so the cache format's arm decides it in one
/// place (qwen4_qsa.hpp, the order note).
template <bool At>
__global__ void qsa_query_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, int64_t pos0,
                                 int rows, float theta_scale, float eps, float* __restrict__ out,
                                 const long long* __restrict__ p) {
    const int r = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;
    const float* in = raw + ((size_t) r * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim;
    float ss = in[d] * in[d];
    __shared__ float sh[kQsaDim];
    sh[d] = ss;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = in[d] * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, kQsaRotary, (At ? (int64_t) p[0] : pos0) + r, theta_scale);
    __syncthreads();
    out[((size_t) r * (size_t) kQsaHeads + (size_t) h) * (size_t) kQsaDim + d] = sh[d];
}

/// One CTA (kQsaDim threads) a token, four warps each owning one 32-value quant block: the signed extreme (q4_0)
/// or the largest |v| (q8_0), the scale, then the codes.  The whole key is rotated in shared first (Rot), before
/// any quantiser sees it, so the 4-bit round is taken in the spread basis.  `p` is a device position as in the
/// f16 store.
template <bool At, int Fmt, bool Rot>
__global__ void qsa_store_raw_packed_kernel(const float* __restrict__ raw, uint8_t* __restrict__ cache,
                                            int64_t pos0, int rows, int dim, const long long* __restrict__ p) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int d = threadIdx.x;            // 0..kQsaDim-1; block b = d >> 5, lane = d & 31
    __shared__ float sh[kQsaDim];
    __shared__ float scratch[kQsaDim];
    sh[d] = raw[(size_t) r * (size_t) dim + d];
    __syncthreads();
    if (Rot) {
        hyper::fwht_head_shared(sh, scratch, kQsaDim);
        __syncthreads();
    }
    const int64_t base = At ? p[0] : pos0;
    uint8_t* key = cache + (size_t) (base + r) * (size_t) qsa_packed_key_bytes<Fmt>();
    const int lane = d & 31;
    const int b = d >> 5;
    const float v = sh[d];
    float amax = fabsf(v), mx = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down_sync(0xffffffffu, amax, off);
        const float om = __shfl_down_sync(0xffffffffu, mx, off);
        if (oa > amax) { amax = oa; mx = om; }
    }
    amax = __shfl_sync(0xffffffffu, amax, 0);
    mx = __shfl_sync(0xffffffffu, mx, 0);
    const float sc = Fmt == kQsaPackedQ8 ? amax / 127.f : mx / -8.f;
    const float id = sc != 0.f ? 1.f / sc : 0.f;
    __half* scales = reinterpret_cast<__half*>(key + (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2));
    if (lane == 0) scales[b] = __float2half(sc);
    if (Fmt == kQsaPackedQ8) {
        reinterpret_cast<int8_t*>(key)[b * 32 + lane] = (int8_t) __float2int_rn(v * id);
    } else if (lane < 16) {
        const uint8_t xi0 = (uint8_t) min(15, (int) (int8_t) (sh[b * 32 + lane] * id + 8.5f));
        const uint8_t xi1 = (uint8_t) min(15, (int) (int8_t) (sh[b * 32 + lane + 16] * id + 8.5f));
        key[b * 16 + lane] = (uint8_t) (xi0 | (xi1 << 4));
    }
}

}  // namespace

void qsa_store_raw_f16(const float* raw, uint16_t* cache, int64_t pos0, int rows, int dim, void* stream,
                       const long long* at) {
    if (rows <= 0) return;
    const bool rot = idx_rotate(QsaCacheFmt::kF16);
    const cudaStream_t s = (cudaStream_t) stream;
    if (at) {
        if (rot) qsa_store_raw_kernel<true, true><<<(unsigned) rows, kQsaDim, 0, s>>>(raw, cache, pos0, rows, dim, at);
        else qsa_store_raw_kernel<true, false><<<(unsigned) rows, kQsaDim, 0, s>>>(raw, cache, pos0, rows, dim, at);
    } else {
        if (rot) qsa_store_raw_kernel<false, true><<<(unsigned) rows, kQsaDim, 0, s>>>(raw, cache, pos0, rows, dim, nullptr);
        else qsa_store_raw_kernel<false, false><<<(unsigned) rows, kQsaDim, 0, s>>>(raw, cache, pos0, rows, dim, nullptr);
    }
}

void qsa_query_f16(const float* raw, const float* gamma, int64_t pos0, int rows, float theta_scale, float eps,
                   float* out, void* stream, const long long* at) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) rows, (unsigned) kQsaHeads);
    if (at)
        qsa_query_kernel<true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(raw, gamma, pos0, rows, theta_scale, eps,
                                                                           out, at);
    else
        qsa_query_kernel<false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(raw, gamma, pos0, rows, theta_scale, eps,
                                                                            out, nullptr);
}

void qsa_store_raw_fmt(const float* raw, void* cache, int64_t pos0, int rows, int dim, QsaCacheFmt fmt,
                       void* stream, const long long* at) {
    if (fmt == QsaCacheFmt::kF16) {
        qsa_store_raw_f16(raw, (uint16_t*) cache, pos0, rows, dim, stream, at);
        return;
    }
    if (rows <= 0 || dim % 32 != 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool rot = idx_rotate(fmt);
    const unsigned grid = (unsigned) rows;
    if (fmt == QsaCacheFmt::kQ8_0) {
        if (at) {
            if (rot) qsa_store_raw_packed_kernel<true, kQsaPackedQ8, true><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, at);
            else qsa_store_raw_packed_kernel<true, kQsaPackedQ8, false><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, at);
        } else {
            if (rot) qsa_store_raw_packed_kernel<false, kQsaPackedQ8, true><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, nullptr);
            else qsa_store_raw_packed_kernel<false, kQsaPackedQ8, false><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, nullptr);
        }
    } else {
        if (at) {
            if (rot) qsa_store_raw_packed_kernel<true, kQsaPackedQ4, true><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, at);
            else qsa_store_raw_packed_kernel<true, kQsaPackedQ4, false><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, at);
        } else {
            if (rot) qsa_store_raw_packed_kernel<false, kQsaPackedQ4, true><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, nullptr);
            else qsa_store_raw_packed_kernel<false, kQsaPackedQ4, false><<<grid, kQsaDim, 0, s>>>(raw, (uint8_t*) cache, pos0, rows, dim, nullptr);
        }
    }
}

}  // namespace hyper::qwen4
