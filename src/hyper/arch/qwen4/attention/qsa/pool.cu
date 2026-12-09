// src/hyper/arch/qwen4/attention/qsa/pool.cu - the Qwen4 QSA indexer's block pooling on the card.
//
// The block key is the mean of its ratio raw keys, then the norm, then the RoPE at 4*block, over
// f16, q8_0 and q4_0 storage.  Split from attention/qwen4_qsa.cu (T29-T32); bodies moved unchanged.
#include "../qwen4_qsa.hpp"

#include "kernels/misc/fwht.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace hyper::qwen4 {
namespace {

// A block-wide sum over 128 threads (kQsaDim) through shared memory.
__device__ __forceinline__ float qsa_block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    return sh[0];
}

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
__device__ __forceinline__ uint16_t f2h(float f) { return *reinterpret_cast<const uint16_t*>(&__float2half(f)); }

template <int Fmt>
__device__ __forceinline__ float qsa_packed_elem(const uint8_t* key, int d) {
    if (Fmt == 1) {   // q8_0: dim int8 codes, then dim/32 half scales
        const __half* sc = reinterpret_cast<const __half*>(key + kQsaDim);
        return (float) (int8_t) key[d] * __half2float(sc[d >> 5]);
    }
    // q4_0: dim/2 bytes, low nibble is element j, high nibble element j + 16, then dim/32 half scales.
    const __half* sc = reinterpret_cast<const __half*>(key + kQsaDim / 2);
    const int b = d >> 5, j = d & 31;
    const uint8_t byte = key[b * 16 + (j & 15)];
    const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
    return (float) (q - 8) * __half2float(sc[b]);
}

constexpr int kQsaPackedQ8 = 1;
constexpr int kQsaPackedQ4 = 2;

template <int Fmt>
__device__ __forceinline__ int qsa_packed_key_bytes() {
    return (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2) + (kQsaDim / 32) * 2;
}

// One CUDA block a pooled key.  Mean over the ratio raw rows, then the norm and the RoPE at 4*block.
__global__ void qsa_pool_kernel(const float* __restrict__ raw, int ratio, int rotary,
                                const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                int64_t n_blocks, float* __restrict__ pooled, float eps) {
    const int64_t b = first_block + blockIdx.x;
    if (b >= n_blocks) return;
    const int d = threadIdx.x;
    const float* row0 = raw + (size_t) b * (size_t) ratio * (size_t) kQsaDim;
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k) mean += row0[(size_t) k * (size_t) kQsaDim + d];
    mean /= (float) ratio;

    __shared__ float sh[kQsaDim];
    const float ss = qsa_block_sum(mean * mean, sh);
    const float inv = qsa_rms_inv(ss, kQsaDim, eps);
    // Reuse sh for the normalized value so the rope can read the pair partner.
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();

    // One thread runs the same qsa_rope_partial the host test checks, so the two agree bit for bit.
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    pooled[(size_t) b * (size_t) kQsaDim + d] = sh[d];
}

/// One block a complete block: the mean of the ratio raw f16 rows, then norm and rope at 4*block.  In the recorded
/// arm (At) the block range is the one a call of `rows` tokens starting at p[0] completes, read when the launch
/// runs; the grid is `rows` blocks, so a block the call has not completed yet is skipped.
///
/// Rot (the indexer rotation) is applied twice and neither is a separate pass: the stored raw rows are in the
/// rotated basis, so the mean is un-rotated here before the per-channel RMSNorm, and the finished pooled key is
/// rotated again after the RoPE before the f16 pack.  The transform is its own inverse, so the two calls are the
/// same fixed Hadamard, not an angle.
template <bool At, bool Rot>
__global__ void qsa_pool_f16_kernel(const uint16_t* __restrict__ cache, size_t pooled_off, int ratio, int rotary,
                                    const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                    int64_t n_blocks, float eps, const long long* __restrict__ p, int64_t rows) {
    const int64_t b = At ? (int64_t) p[0] / (int64_t) ratio + blockIdx.x : first_block + blockIdx.x;
    const int64_t last = At ? ((int64_t) p[0] + rows) / (int64_t) ratio : n_blocks;
    if (b >= last) return;
    const int d = threadIdx.x;
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k)
        mean += h2f(cache[((size_t) b * (size_t) ratio + (size_t) k) * (size_t) kQsaDim + (size_t) d]);
    mean /= (float) ratio;
    __shared__ float sh[kQsaDim];
    __shared__ float scratch[kQsaDim];
    if (Rot) {
        // The mean of rotated raw keys is the rotation of the mean.  Undo it so the norm sees the same basis the
        // rule's qsa_pool_block does; the sum of squares would survive the rotation but the folded gamma would not.
        sh[d] = mean;
        __syncthreads();
        hyper::fwht_head_shared(sh, scratch, kQsaDim);
        __syncthreads();
        mean = sh[d];
    }
    sh[d] = mean * mean;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    if (Rot) {
        // Pooling is BEFORE this rotation: the mean and an orthonormal transform commute, so rotating the one
        // pooled key is the same as rotating each raw row and then meaning them, at a quarter the work.
        hyper::fwht_head_shared(sh, scratch, kQsaDim);
        __syncthreads();
    }
    uint16_t* pooled = const_cast<uint16_t*>(cache) + pooled_off / sizeof(uint16_t);
    pooled[(size_t) b * (size_t) kQsaDim + (size_t) d] = f2h(sh[d]);
}

/// One CTA a complete block: dequantise the ratio raw keys, mean, norm, rope, then requantise the pooled key.
/// Rot as the f16 pool: un-rotate the mean before the norm (the raw keys were stored rotated), rotate the
/// finished pooled key after the RoPE before the quantiser.  Same fixed Hadamard, no angle.
template <bool At, int Fmt, bool Rot>
__global__ void qsa_pool_packed_kernel(const uint8_t* __restrict__ cache, size_t pooled_off, int ratio, int rotary,
                                       const float* __restrict__ gamma, float theta_scale, int64_t first_block,
                                       int64_t n_blocks, float eps, const long long* __restrict__ p,
                                       int64_t rows, int dim) {
    const int64_t b = At ? (int64_t) p[0] / (int64_t) ratio + blockIdx.x : first_block + blockIdx.x;
    // `n_blocks` is a count: the block this launch can reach is first_block + n_blocks - 1.  Comparing b
    // against the count alone skipped every packed pool after the first chunk (first_block > 0), which is
    // why q4_0 and q8_0 both degraded while f16 worked.
    const int64_t last = At ? ((int64_t) p[0] + rows) / (int64_t) ratio : first_block + n_blocks;
    if (b >= last) return;
    const int d = (int) threadIdx.x;
    const size_t kb = (size_t) qsa_packed_key_bytes<Fmt>();
    float mean = 0.f;
    for (int k = 0; k < ratio; ++k)
        mean += qsa_packed_elem<Fmt>(cache + (size_t) (b * (int64_t) ratio + k) * kb, d);
    mean /= (float) ratio;
    __shared__ float sh[kQsaDim];
    __shared__ float scratch[kQsaDim];
    if (Rot) {
        sh[d] = mean;
        __syncthreads();
        hyper::fwht_head_shared(sh, scratch, kQsaDim);
        __syncthreads();
        mean = sh[d];
    }
    sh[d] = mean * mean;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (d < step) sh[d] += sh[d + step];
        __syncthreads();
    }
    const float inv = qsa_rms_inv(sh[0], kQsaDim, eps);
    __syncthreads();
    sh[d] = mean * inv * gamma[d];
    __syncthreads();
    if (d == 0) qsa_rope_partial(sh, rotary, b * (int64_t) ratio, theta_scale);
    __syncthreads();
    if (Rot) {
        hyper::fwht_head_shared(sh, scratch, kQsaDim);
        __syncthreads();
    }

    const int warp = d >> 5, lane = d & 31;
    uint8_t* key = const_cast<uint8_t*>(cache) + pooled_off + (size_t) b * kb;
    const float v = sh[d];
    float amax = fabsf(v), mx = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down_sync(0xffffffffu, amax, off);
        const float om = __shfl_down_sync(0xffffffffu, mx, off);
        if (oa > amax) { amax = oa; mx = om; }
    }
    amax = __shfl_sync(0xffffffffu, amax, 0);
    mx = __shfl_sync(0xffffffffu, mx, 0);
    const float dd = Fmt == kQsaPackedQ8 ? amax / 127.f : mx / -8.f;
    const float id = dd != 0.f ? 1.f / dd : 0.f;
    __half* sc = reinterpret_cast<__half*>(key + (Fmt == kQsaPackedQ8 ? kQsaDim : kQsaDim / 2));
    if (lane == 0) sc[warp] = __float2half(dd);
    if (Fmt == kQsaPackedQ8) {
        reinterpret_cast<int8_t*>(key)[warp * 32 + lane] = (int8_t) __float2int_rn(v * id);
    } else if (lane < 16) {
        const uint8_t xi0 = (uint8_t) min(15, (int) (int8_t) (sh[warp * 32 + lane] * id + 8.5f));
        const uint8_t xi1 = (uint8_t) min(15, (int) (int8_t) (sh[warp * 32 + lane + 16] * id + 8.5f));
        key[warp * 16 + lane] = (uint8_t) (xi0 | (xi1 << 4));
    }
}

}  // namespace

void qsa_pool_gpu(const float* raw, int ratio, int rotary, const float* gamma, float theta_scale,
                  int64_t first_block, int n_blocks, float* pooled, float eps, void* stream) {
    if (n_blocks <= 0) return;
    qsa_pool_kernel<<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(raw, ratio, rotary, gamma, theta_scale,
                                                                    first_block, first_block + n_blocks,
                                                                    pooled, eps);
}

void qsa_pool_f16(const uint16_t* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream,
                  const long long* at, int rows) {
    if (!at && n_blocks <= 0) return;
    const bool rot = idx_rotate(QsaCacheFmt::kF16);
    if (at) {
        // A recorded launch: the blocks this call completes are read from the position on the card.  One block a
        // row covers them, because n rows complete at most n blocks.  n_blocks can be 0 here (a call that completes
        // no block), so the early return above is the host's only: the launch is made and its grids find nothing.
        const int grid = rows > 0 ? rows : 1;
        if (rot)
            qsa_pool_f16_kernel<true, true><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, first_block + n_blocks, eps, at, rows);
        else
            qsa_pool_f16_kernel<true, false><<<grid, kQsaDim, 0, (cudaStream_t) stream>>>(
                cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, first_block + n_blocks, eps, at, rows);
        return;
    }
    if (rot)
        qsa_pool_f16_kernel<false, true><<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(
            cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, first_block + n_blocks, eps, nullptr, 0);
    else
        qsa_pool_f16_kernel<false, false><<<n_blocks, kQsaDim, 0, (cudaStream_t) stream>>>(
            cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, first_block + n_blocks, eps, nullptr, 0);
}

void qsa_pool_fmt(const void* cache, size_t pooled_off, int ratio, int rotary, const float* gamma,
                  float theta_scale, int64_t first_block, int n_blocks, float eps, void* stream,
                  const long long* at, int rows, QsaCacheFmt fmt) {
    if (fmt == QsaCacheFmt::kF16) {
        qsa_pool_f16((const uint16_t*) cache, pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks,
                     eps, stream, at, rows);
        return;
    }
    if (!at && n_blocks <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool rot = idx_rotate(fmt);
    // A recorded launch replays at a later position, so its grid is the most blocks a call of `rows`
    // tokens can complete - the f16 launch's rule - not the capture position's count.
    const int grid = at ? (rows > 0 ? rows : 1) : n_blocks;
    if (fmt == QsaCacheFmt::kQ8_0) {
        if (at) {
            if (rot) qsa_pool_packed_kernel<true, kQsaPackedQ8, true><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, at, rows, kQsaDim);
            else qsa_pool_packed_kernel<true, kQsaPackedQ8, false><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, at, rows, kQsaDim);
        } else {
            if (rot) qsa_pool_packed_kernel<false, kQsaPackedQ8, true><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, nullptr, rows, kQsaDim);
            else qsa_pool_packed_kernel<false, kQsaPackedQ8, false><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, nullptr, rows, kQsaDim);
        }
    } else {
        if (at) {
            if (rot) qsa_pool_packed_kernel<true, kQsaPackedQ4, true><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, at, rows, kQsaDim);
            else qsa_pool_packed_kernel<true, kQsaPackedQ4, false><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, at, rows, kQsaDim);
        } else {
            if (rot) qsa_pool_packed_kernel<false, kQsaPackedQ4, true><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, nullptr, rows, kQsaDim);
            else qsa_pool_packed_kernel<false, kQsaPackedQ4, false><<<grid, kQsaDim, 0, s>>>(reinterpret_cast<const uint8_t*>(cache), pooled_off, ratio, rotary, gamma, theta_scale, first_block, n_blocks, eps, nullptr, rows, kQsaDim);
        }
    }
}

}  // namespace hyper::qwen4
