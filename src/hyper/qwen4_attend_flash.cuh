// src/hyper/qwen4_attend_flash.cuh - the tiled QSA attention kernel behind qwen4_attend_flash.hpp.
//
// One CUDA block is one (query row, KV head): eight query heads that share the row's selection.  A tile is up to
// kFlashTile selected positions from AttendFlashTiles (eight 4-position blocks, the last tile short).  The tile's
// K and V rows are dequantized from the q4_0 cache into shared fp16, then:
//
//   S = K Q^T   mma m16n8k16: keys down the 16 row, the 8 heads across the 8 columns, dims the contraction.
//   online softmax per head: running max, running sum, the old accumulator rescaled by exp(m_old - m_new).
//   O = V^T P   mma m16n8k16: the 256 value dims down the row, the 8 heads across the columns, keys the
//               contraction, so each warp owns 64 value dims and the P weights come from shared fp16.
//
// The arithmetic of the merge is the shared flash kernel's (fattn_mma.cuh), copied here rather than linked so a
// change for this arch cannot move another one: the same max over the previous max and the tile's, the same
// exp(m_old - m_new) rescale, the same SOFTMAX_FTZ_THRESHOLD flush, the same sum scaled and added.  The mask is
// the one rule qwen4_attend_mask.hpp states; the walk is the one the prompt's kernel uses.
//
// The fp32 kernel in qwen4_attend_mask.cu remains the oracle and the control arm.
#pragma once

#include "qwen4_attend_flash.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::poly::qwen4 {
namespace flash_detail {

// The shared kernel's flush threshold for a rescale factor (fattn-common.cuh: SOFTMAX_FTZ_THRESHOLD).
constexpr float kFtz = -20.0f;

// A stride with 8 halves of padding: a 256-value row is 264 halves, a 32-key column row 40.
constexpr int kQs = kFlashDim + 8;
constexpr int kKs = kFlashDim + 8;
constexpr int kVs = kFlashTile + 8;
constexpr int kPs = kFlashTile + 8;

__device__ __forceinline__ bool flash_mma_available() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return true;
#else
    return false;
#endif
}

// D = A(16x16 row-major) * B(16x8, column-major) + C, f32 accumulate.
__device__ __forceinline__ void flash_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ uint32_t h2(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }

__device__ __forceinline__ float scale_at(const uint16_t* s) { return __half2float(__ushort_as_half(*s)); }

// The A fragment of m16n8k16 from a row-major half tile: rows r0 and r0 + 8, dims k0 + 2t and k0 + 2t + 8.
__device__ __forceinline__ void ld_a(uint32_t a[4], const half* tile, int stride, int r0, int k0, int t) {
    const half* lo = tile + r0 * stride + k0 + 2 * t;
    const half* hi = lo + 8 * stride;
    a[0] = h2(lo);
    a[1] = h2(hi);
    a[2] = h2(lo + 8);
    a[3] = h2(hi + 8);
}

// The B fragment of m16n8k16 from a column-major half tile: column n0, dims k0 + 2t and k0 + 2t + 8.
__device__ __forceinline__ void ld_b(uint32_t& b0, uint32_t& b1, const half* tile, int stride, int n0, int k0, int t) {
    const half* p = tile + n0 * stride + k0 + 2 * t;
    b0 = h2(p);
    b1 = h2(p + 8);
}

__device__ __forceinline__ void reduce_max4(float& x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
}

__device__ __forceinline__ void reduce_sum4(float& x) {
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 16);
}

// One query row and one KV head.  sel_row and the tail are the row's; `here` is pos + row, or the card's place
// (at_pos) in a recorded launch.
__global__ void __launch_bounds__(128, 2)
attend_flash_q4_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq, const uint16_t* __restrict__ ks,
                       const uint8_t* __restrict__ vq, const uint16_t* __restrict__ vs, int64_t pos, int rows,
                       int n_head, int n_kv, float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                       const int32_t* __restrict__ sel_tail, float* __restrict__ out,
                       const long long* __restrict__ at_pos) {
    if (!flash_mma_available()) return;
    constexpr int kHeads = kFlashGroup;
    constexpr int kD = kFlashDim;
    constexpr int kTile = kFlashTile;

    __shared__ __align__(16) half sQ[kHeads * kQs];
    __shared__ __align__(16) half sK[kTile * kKs];
    __shared__ __align__(16) half sV[kD * kVs];
    __shared__ __align__(16) half sP[kHeads * kPs];
    __shared__ float sC[4][128];
    __shared__ float sMax[2][kHeads];
    __shared__ float sSum[2][kHeads];
    __shared__ int sPos[kTile];
    __shared__ int sN;

    const int who = blockIdx.x;               // row * n_kv + kv head
    const int row = who / n_kv, kvh = who % n_kv;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;    // C row group, and the head pair / key pair column
    const int64_t here = (at_pos ? (int64_t) at_pos[0] : pos) + row;
    const size_t krow = (size_t) (n_kv * kD / 2);
    const size_t srow = (size_t) (n_kv * kD / 32);
    const size_t kstride = (size_t) kvh * (size_t) (kD / 2);
    const size_t sstride = (size_t) kvh * (size_t) (kD / 32);

    // Q of this KV group's 8 heads, unscaled halves; the score is scaled in fp32 after the MMA.
    for (int idx = threadIdx.x; idx < kHeads * kD; idx += blockDim.x) {
        const int hh = idx / kD, j = idx - hh * kD;
        sQ[hh * kQs + j] =
            __float2half(q[((size_t) row * (size_t) n_head + (size_t) (kvh * kHeads + hh)) * (size_t) kD + j]);
    }

    AttendFlashTiles tiles;
    tiles.init(sel_block + (size_t) row * (size_t) sel_stride, sel_stride, here, sel_tail[2 * (size_t) row],
               sel_tail[2 * (size_t) row + 1]);

    float o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) o[i][j] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    __syncthreads();
    for (;;) {
        if (threadIdx.x == 0) {
            int64_t at[kTile];
            const int n = tiles.take(at, kTile);
            sN = n;
            for (int i = 0; i < n; ++i) sPos[i] = (int32_t) at[i];
        }
        __syncthreads();
        const int n = sN;
        if (n == 0) break;

        // The tile's K and V as fp16: 32 positions, each a 4-position 2 KiB run in the cache.  A thread takes one
        // 32-value block: 16 bytes of nibbles and the block's scale.  Values 0..15 are the low nibbles, 16..31 the
        // high ones, byte m carrying both (qwen4_attend_mask.cu's read).  V is written transposed.
        for (int item = threadIdx.x; item < kTile * (kD / 32); item += blockDim.x) {
            const int i = item / (kD / 32), b = item - i * (kD / 32);
            if (i < n) {
                const int64_t p = sPos[i];
                const uint4 kraw = *reinterpret_cast<const uint4*>(kq + (size_t) p * krow + kstride + (size_t) (16 * b));
                const uint4 vraw = *reinterpret_cast<const uint4*>(vq + (size_t) p * krow + kstride + (size_t) (16 * b));
                const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kraw);
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vraw);
                const float ksc = scale_at(ks + (size_t) p * srow + sstride + (size_t) b);
                const float vsc = scale_at(vs + (size_t) p * srow + sstride + (size_t) b);
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const int j = 32 * b + m;
                    sK[i * kKs + j] = __float2half((float) ((kb[m] & 0x0F) - 8) * ksc);
                    sK[i * kKs + j + 16] = __float2half((float) ((kb[m] >> 4) - 8) * ksc);
                    sV[j * kVs + i] = __float2half((float) ((vb[m] & 0x0F) - 8) * vsc);
                    sV[(j + 16) * kVs + i] = __float2half((float) ((vb[m] >> 4) - 8) * vsc);
                }
            } else {
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const int j = 32 * b + m;
                    sK[i * kKs + j] = __float2half(0.f);
                    sK[i * kKs + j + 16] = __float2half(0.f);
                    sV[j * kVs + i] = __float2half(0.f);
                    sV[(j + 16) * kVs + i] = __float2half(0.f);
                }
            }
        }
        __syncthreads();

        // S: this warp takes key tile m = w >> 1 and half the 256 dims; the pair's two warps add up in shared.
        const int m = w >> 1;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int k0 = (w & 1) * 128 + step * 16;
            uint32_t a[4], b0, b1;
            ld_a(a, sK, kKs, m * 16 + g, k0, t);
            ld_b(b0, b1, sQ, kQs, g, k0, t);
            flash_mma(c, a, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) sC[w][4 * lane + i] = c[i];
        __syncthreads();

        // Every warp finishes its key tile (warps of a pair hold the same values; only one of them writes).
        const float* p0 = sC[2 * m];
        const float* p1 = sC[2 * m + 1];
        float d0 = (p0[4 * lane + 0] + p1[4 * lane + 0]) * scale;   // key 16m+g,   head 2t
        float d1 = (p0[4 * lane + 1] + p1[4 * lane + 1]) * scale;   // key 16m+g,   head 2t+1
        float d2 = (p0[4 * lane + 2] + p1[4 * lane + 2]) * scale;   // key 16m+g+8, head 2t
        float d3 = (p0[4 * lane + 3] + p1[4 * lane + 3]) * scale;   // key 16m+g+8, head 2t+1
        const int ka = m * 16 + g, kb = ka + 8;
        if (ka >= n) d0 = d1 = -INFINITY;
        if (kb >= n) d2 = d3 = -INFINITY;
        if ((w & 1) == 0) {
            float mx0 = fmaxf(d0, d2), mx1 = fmaxf(d1, d3);
            reduce_max4(mx0);
            reduce_max4(mx1);
            if (g == 0) {
                sMax[m][2 * t] = mx0;
                sMax[m][2 * t + 1] = mx1;
            }
        }
        __syncthreads();

        // The tile's max, then the new running max and the rescale of the previous state, as the shared kernel
        // does it: exp(m_old - m_new), flushed below the threshold, and the sum scaled then extended.
        const float tm0 = fmaxf(sMax[0][2 * t], sMax[1][2 * t]);
        const float tm1 = fmaxf(sMax[0][2 * t + 1], sMax[1][2 * t + 1]);
        const float nm0 = fmaxf(m0, tm0), nm1 = fmaxf(m1, tm1);
        float alpha0, alpha1;
        {
            const float diff = m0 - nm0;
            alpha0 = diff >= kFtz ? expf(diff) : 0.f;
            m0 = nm0;
        }
        {
            const float diff = m1 - nm1;
            alpha1 = diff >= kFtz ? expf(diff) : 0.f;
            m1 = nm1;
        }

        if ((w & 1) == 0) {
            const float w0 = d0 == -INFINITY ? 0.f : expf(d0 - nm0);
            const float w1 = d1 == -INFINITY ? 0.f : expf(d1 - nm1);
            const float w2 = d2 == -INFINITY ? 0.f : expf(d2 - nm0);
            const float w3 = d3 == -INFINITY ? 0.f : expf(d3 - nm1);
            float s0 = w0 + w2, s1 = w1 + w3;
            reduce_sum4(s0);
            reduce_sum4(s1);
            if (g == 0) {
                sSum[m][2 * t] = s0;
                sSum[m][2 * t + 1] = s1;
            }
            sP[(2 * t) * kPs + ka] = __float2half(w0);
            sP[(2 * t + 1) * kPs + ka] = __float2half(w1);
            sP[(2 * t) * kPs + kb] = __float2half(w2);
            sP[(2 * t + 1) * kPs + kb] = __float2half(w3);
        }
        __syncthreads();
        l0 = l0 * alpha0 + sSum[0][2 * t] + sSum[1][2 * t];
        l1 = l1 * alpha1 + sSum[0][2 * t + 1] + sSum[1][2 * t + 1];

        // O += V^T P: this warp owns value dims [64w, 64w+64), four 16-wide row tiles, two key steps each.
        const float a0 = alpha0, a1 = alpha1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[i][0] *= a0;
            o[i][1] *= a1;
            o[i][2] *= a0;
            o[i][3] *= a1;
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int d0 = 64 * w + 16 * mt;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int k0 = step * 16;
                uint32_t a[4], b0, b1;
                ld_a(a, sV, kVs, d0 + g, k0, t);
                ld_b(b0, b1, sP, kPs, g, k0, t);
                flash_mma(o[mt], a, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    float* base = out + ((size_t) row * (size_t) n_head + (size_t) (kvh * kHeads)) * (size_t) kD;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int d0 = 64 * w + 16 * mt;
        base[(size_t) (2 * t) * kD + d0 + g] = o[mt][0] * inv0;
        base[(size_t) (2 * t + 1) * kD + d0 + g] = o[mt][1] * inv1;
        base[(size_t) (2 * t) * kD + d0 + g + 8] = o[mt][2] * inv0;
        base[(size_t) (2 * t + 1) * kD + d0 + g + 8] = o[mt][3] * inv1;
    }
}

}  // namespace flash_detail

bool attend_flash_q4_supported(int dim, int n_head, int n_kv) {
    if (dim != kFlashDim || n_kv <= 0 || n_head != kFlashGroup * n_kv) return false;
    static const bool mma = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        cudaGetLastError();
        return major >= 8;
    }();
    return mma;
}

void attend_flash_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                     int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                     int sel_stride, const int32_t* sel_tail, float* out, void* stream, const long long* at) {
    if (rows <= 0 || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    flash_detail::attend_flash_q4_kernel<<<rows * n_kv, 128, 0, (cudaStream_t) stream>>>(
        q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at);
}

}  // namespace strata::poly::qwen4
