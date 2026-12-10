// src/hyper/arch/qwen4/attention/qwen4_attend_flash.cuh - the tiled QSA attention kernel behind qwen4_attend_flash.hpp.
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
// The lane and its tier come from the platform resolver, never a cudaDeviceProp read here.
#include "platform/device.hpp"
#include "platform/gpu_tier.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace hyper::qwen4 {
namespace flash_detail {

// The shared kernel's flush threshold for a rescale factor (fattn-common.cuh: SOFTMAX_FTZ_THRESHOLD).
constexpr float kFtz = -20.0f;

// A stride with 8 halves of padding: a 256-value row is 264 halves, a 32-key column row 40.
constexpr int kQs = kFlashDim + 8;
constexpr int kKs = kFlashDim + 8;
constexpr int kVs = kFlashTile + 8;
constexpr int kPs = kFlashTile + 8;

// One split CTA's partial result for one (row, KV head): a running max and sum per head, then the unnormalised
// weighted value of every head.  fp32, head-major:  m[8] | l[8] | o[8 * 256].  The merge kernel divides only at
// the end, exactly as the single-launch kernel does.
constexpr int kFlashPartMax = 0;
constexpr int kFlashPartL = kFlashGroup;
constexpr int kFlashPartO = 2 * kFlashGroup;
constexpr int kFlashPart = kFlashPartO + kFlashGroup * kFlashDim;

// One contiguous index-slice of one row's direct walk: the selected blocks [block_lo, block_hi) and, in the same
// slice, the trailing block when `do_tail`.  It emits the same positions, in the same ascending order, as the
// matching segment of AttendMaskWalk's direct (strictly-ascending) path, so slices merged in ascending order
// reproduce the whole walk.  The caller only uses it when the selection is strictly ascending and the tail
// follows every selected block; otherwise one CTA runs the plain AttendFlashTiles walk and the rest are empty,
// which is bit-identical to the single-launch kernel for those inputs.
struct AttendFlashSlice {
    const int32_t* sel = nullptr;
    int64_t here = -1;
    int64_t tail_first = 0;
    int64_t tail_last = -1;
    int block_lo = 0;
    int block_hi = 0;
    bool do_tail = false;
    int next_block = 0;
    int64_t cur_lo = 0;
    int64_t cur_hi = -1;
    bool tail_done = false;

    QWEN4_MASK_HD void init(const int32_t* s, int64_t h, int64_t tf, int64_t tl, int lo, int hi, bool tail) {
        sel = s;
        here = h;
        tail_first = tf;
        tail_last = tl;
        block_lo = lo;
        block_hi = hi;
        do_tail = tail;
        next_block = lo;
        cur_lo = 0;
        cur_hi = -1;
        tail_done = false;
    }

    QWEN4_MASK_HD bool next(int64_t& out) {
        for (;;) {
            if (cur_lo <= cur_hi) {
                out = cur_lo++;
                return true;
            }
            if (next_block < block_hi) {
                const int64_t lo = (int64_t) sel[next_block++] * 4;
                int64_t hi = lo + 3;
                if (hi > here) hi = here;
                cur_lo = lo;
                cur_hi = hi;
                continue;
            }
            if (!tail_done) {
                tail_done = true;
                if (do_tail) {
                    int64_t lo = tail_first, hi = tail_last;
                    if (hi > here) hi = here;
                    cur_lo = lo;
                    cur_hi = hi;
                }
                continue;
            }
            return false;
        }
    }

    QWEN4_MASK_HD int take(int64_t* out, int cap) {
        int n = 0;
        int64_t p = 0;
        while (n < cap && next(p)) out[n++] = p;
        return n;
    }
};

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

constexpr int kFmtQ4 = 0;
constexpr int kFmtQ8 = 1;
constexpr int kFmtF16 = 2;

// One cached position's 32-value block b as fp16, key into sK[i][*] and value into sV[*][i] (transposed).
// kc/vc are the cache base; the strides are in the format's own unit (bytes for the packed formats, halves
// for fp16).  A position past the tile's n is zeroed, so the MMA sees the same shape for a short tile.
template <int FMT>
__device__ __forceinline__ void flash_load_tile(int i, int n, int b, int64_t p, const void* kc, const uint16_t* ks,
                                               const void* vc, const uint16_t* vs, size_t krow, size_t srow,
                                               size_t kstride, size_t sstride, half* sK, half* sV,
                                               const int32_t* row_slot = nullptr) {
    constexpr int kD = kFlashDim;
    if (i < n) {
        // The host KV tier: this position's bytes are at row_slot[p], not at p. -1 is an overflowed block,
        // which the caller never takes this arm for (it reads that row from host instead).
        if (row_slot != nullptr) p = row_slot[p];
        if constexpr (FMT == kFmtQ4) {
            const uint4 kraw = *reinterpret_cast<const uint4*>((const uint8_t*) kc + (size_t) p * krow + kstride +
                                                              (size_t) (16 * b));
            const uint4 vraw = *reinterpret_cast<const uint4*>((const uint8_t*) vc + (size_t) p * krow + kstride +
                                                              (size_t) (16 * b));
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
        } else if constexpr (FMT == kFmtQ8) {
            const int8_t* kc8 = (const int8_t*) kc + (size_t) p * krow + kstride + (size_t) (32 * b);
            const int8_t* vc8 = (const int8_t*) vc + (size_t) p * krow + kstride + (size_t) (32 * b);
            const float ksc = scale_at(ks + (size_t) p * srow + sstride + (size_t) b);
            const float vsc = scale_at(vs + (size_t) p * srow + sstride + (size_t) b);
#pragma unroll
            for (int m = 0; m < 32; ++m) {
                const int j = 32 * b + m;
                sK[i * kKs + j] = __float2half((float) kc8[m] * ksc);
                sV[j * kVs + i] = __float2half((float) vc8[m] * vsc);
            }
        } else {
            const half* kh = (const half*) kc + (size_t) p * krow + kstride + (size_t) (32 * b);
            const half* vh = (const half*) vc + (size_t) p * krow + kstride + (size_t) (32 * b);
#pragma unroll
            for (int m = 0; m < 32; ++m) {
                const int j = 32 * b + m;
                sK[i * kKs + j] = kh[m];
                sV[j * kVs + i] = vh[m];
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < 32; ++m) {
            const int j = 32 * b + m;
            sK[i * kKs + j] = __float2half(0.f);
            sV[j * kVs + i] = __float2half(0.f);
        }
    }
}

// One query row and one KV head.  sel_row and the tail are the row's; `here` is the row's own place: word1 of the
// S4a table (d_rows[row].pos, S4d slice D1) when the caller passed the table, else pos + row, or the card's place
// (at_pos) in a recorded launch.
template <int FMT>
__global__ void __launch_bounds__(128, 2)
attend_flash_kernel(const float* __restrict__ q, const void* __restrict__ kq, const uint16_t* __restrict__ ks,
                    const void* __restrict__ vq, const uint16_t* __restrict__ vs, int64_t pos, int rows,
                    int n_head, int n_kv, float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                    const int32_t* __restrict__ sel_tail, float* __restrict__ out,
                    const long long* __restrict__ at_pos, const int32_t* __restrict__ row_slot,
                    const RowTabWord* __restrict__ d_rows) {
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
    // S4d slice D1: the row table gives each row its own place, so two rows need not be consecutive; a null table
    // is today's expression, word for word.
    const int64_t here = d_rows != nullptr
                             ? (int64_t) d_rows[row].pos
                             : (at_pos != nullptr ? (int64_t) at_pos[0] : pos) + (int64_t) row;
    size_t krow, srow, kstride, sstride;
    if constexpr (FMT == kFmtQ4) {
        krow = (size_t) (n_kv * kD / 2);
        srow = (size_t) (n_kv * kD / 32);
        kstride = (size_t) kvh * (size_t) (kD / 2);
        sstride = (size_t) kvh * (size_t) (kD / 32);
    } else if constexpr (FMT == kFmtQ8) {
        krow = (size_t) (n_kv * kD);
        srow = (size_t) (n_kv * kD / 32);
        kstride = (size_t) kvh * (size_t) kD;
        sstride = (size_t) kvh * (size_t) (kD / 32);
    } else {
        krow = (size_t) (n_kv * kD);
        srow = 0;
        kstride = (size_t) kvh * (size_t) kD;
        sstride = 0;
    }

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

        // The tile's K and V as fp16: 32 positions, each a 4-position run in the cache.  A thread takes one
        // 32-value block and dequantises it in its own format (flash_load_tile).  V is written transposed.
        for (int item = threadIdx.x; item < kTile * (kD / 32); item += blockDim.x) {
            const int i = item / (kD / 32), b = item - i * (kD / 32);
            flash_load_tile<FMT>(i, n, b, i < n ? sPos[i] : 0, kq, ks, vq, vs, krow, srow, kstride, sstride, sK, sV, row_slot);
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

// The split arm's first launch.  grid (chunks, rows * n_kv), 128 threads: a CTA is one (row, KV head) and one
// contiguous slice of the row's selected blocks (plus the tail on the slice that holds the last block).  The tile
// body is attend_flash_q4_kernel's, unchanged, so each tile's arithmetic is identical; only the tile grouping at
// a chunk seam and the final normalisation differ.  It writes an unnormalised partial (m, l, o) to scratch; the
// merge kernel combines the chunks with the standard online-softmax rescale.
template <int FMT>
__global__ void __launch_bounds__(128, 2)
attend_flash_split_kernel(const float* __restrict__ q, const void* __restrict__ kq, const uint16_t* __restrict__ ks,
                          const void* __restrict__ vq, const uint16_t* __restrict__ vs, int64_t pos, int rows,
                          int n_head, int n_kv, float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                          const int32_t* __restrict__ sel_tail, float* __restrict__ scratch, int chunks,
                          int slice_blocks, const long long* __restrict__ at_pos,
                          const int32_t* __restrict__ row_slot, const RowTabWord* __restrict__ d_rows) {
    if (!flash_mma_available()) {
        // A neutral partial (-inf max, zero sum and value) so the merge stays defined even where the host gate let
        // this through; on a build with the MMA it never runs.
        const int chunk0 = blockIdx.x, who0 = blockIdx.y;
        float* part0 = scratch + ((size_t) who0 * (size_t) chunks + (size_t) chunk0) * (size_t) kFlashPart;
        for (int i = threadIdx.x; i < kFlashPart; i += blockDim.x)
            part0[i] = i < kFlashGroup ? -INFINITY : 0.f;
        return;
    }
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

    const int chunk = blockIdx.x;             // the slice of the selection
    const int who = blockIdx.y;               // row * n_kv + kv head
    const int row = who / n_kv, kvh = who % n_kv;
    if (row >= rows || chunk >= chunks) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    // S4d slice D1, same rule as the one-launch kernel: word1 of the row table when it is passed, else today's
    // baked-consecutive expression byte for byte.
    const int64_t here = d_rows != nullptr
                             ? (int64_t) d_rows[row].pos
                             : (at_pos != nullptr ? (int64_t) at_pos[0] : pos) + (int64_t) row;
    size_t krow, srow, kstride, sstride;
    if constexpr (FMT == kFmtQ4) {
        krow = (size_t) (n_kv * kD / 2);
        srow = (size_t) (n_kv * kD / 32);
        kstride = (size_t) kvh * (size_t) (kD / 2);
        sstride = (size_t) kvh * (size_t) (kD / 32);
    } else if constexpr (FMT == kFmtQ8) {
        krow = (size_t) (n_kv * kD);
        srow = (size_t) (n_kv * kD / 32);
        kstride = (size_t) kvh * (size_t) kD;
        sstride = (size_t) kvh * (size_t) (kD / 32);
    } else {
        krow = (size_t) (n_kv * kD);
        srow = 0;
        kstride = (size_t) kvh * (size_t) kD;
        sstride = 0;
    }

    for (int idx = threadIdx.x; idx < kHeads * kD; idx += blockDim.x) {
        const int hh = idx / kD, j = idx - hh * kD;
        sQ[hh * kQs + j] =
            __float2half(q[((size_t) row * (size_t) n_head + (size_t) (kvh * kHeads + hh)) * (size_t) kD + j]);
    }

    // The selection geometry the slice needs, the same rules AttendMaskWalk.init applies.
    const int32_t* sel = sel_block + (size_t) row * (size_t) sel_stride;
    int n_sel = 0;
    if (sel_block != nullptr && sel_stride > 0) {
        while (n_sel < sel_stride && sel[n_sel] >= 0) ++n_sel;
    }
    const int64_t tf = sel_tail[2 * (size_t) row];
    const int64_t tl = sel_tail[2 * (size_t) row + 1];
    bool ascending = true;
    for (int i = 1; i < n_sel; ++i) {
        if (sel[i] <= sel[i - 1]) {
            ascending = false;
            break;
        }
    }
    const bool dense = n_sel == 0;
    const bool tail_after = dense ? true : (tl < tf || tf > (int64_t) sel[n_sel - 1] * 4 + 3);
    const bool fast = !dense && ascending && tail_after;   // the direct walk; slices reproduce it exactly

    // A slice in whole 8-block (one 32-position tile) units, so a seam never cuts a tile: the tile body then sees
    // the same positions and the same n a single-launch tile would, and the only difference is the seam merge.
    // `slice_blocks` is the plan's slice width (flash_split_plan); 0 keeps the old in-kernel cut, which is the
    // control arm and the only arm the legacy chunk count agrees with tile for tile.
    const int chunk_blocks =
        slice_blocks > 0 ? slice_blocks : ((n_sel + chunks * 8 - 1) / (chunks * 8)) * 8;
    const int tail_chunk = fast ? (n_sel - 1) / chunk_blocks : 0;

    AttendFlashTiles plain;
    AttendFlashSlice slice;
    const bool plain_mode = !fast;
    if (!plain_mode) {
        const int lo = chunk * chunk_blocks;
        int hi = lo + chunk_blocks;
        if (hi > n_sel) hi = n_sel;
        slice.init(sel, here, tf, tl, lo, hi, chunk == tail_chunk && tl >= tf);
    } else if (chunk == 0) {
        plain.init(sel, sel_stride, here, tf, tl);
    }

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
            int n;
            if (!plain_mode) {
                n = slice.take(at, kTile);
            } else {
                n = (chunk == 0) ? plain.take(at, kTile) : 0;
            }
            sN = n;
            for (int i = 0; i < n; ++i) sPos[i] = (int32_t) at[i];
        }
        __syncthreads();
        const int n = sN;
        if (n == 0) break;

        for (int item = threadIdx.x; item < kTile * (kD / 32); item += blockDim.x) {
            const int i = item / (kD / 32), b = item - i * (kD / 32);
            flash_load_tile<FMT>(i, n, b, i < n ? sPos[i] : 0, kq, ks, vq, vs, krow, srow, kstride, sstride, sK, sV, row_slot);
        }
        __syncthreads();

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

        const float* p0 = sC[2 * m];
        const float* p1 = sC[2 * m + 1];
        float d0 = (p0[4 * lane + 0] + p1[4 * lane + 0]) * scale;
        float d1 = (p0[4 * lane + 1] + p1[4 * lane + 1]) * scale;
        float d2 = (p0[4 * lane + 2] + p1[4 * lane + 2]) * scale;
        float d3 = (p0[4 * lane + 3] + p1[4 * lane + 3]) * scale;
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
            const int dd0 = 64 * w + 16 * mt;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int k0 = step * 16;
                uint32_t a[4], b0, b1;
                ld_a(a, sV, kVs, dd0 + g, k0, t);
                ld_b(b0, b1, sP, kPs, g, k0, t);
                flash_mma(o[mt], a, b0, b1);
            }
        }
        __syncthreads();
    }

    // The partial: running max and sum per head, the unnormalised value per head.  m and l are uniform across a
    // group's four lanes, so one lane (g == 0) writes each head's pair.
    float* part = scratch + ((size_t) who * (size_t) chunks + (size_t) chunk) * (size_t) kFlashPart;
    if (g == 0) {
        part[kFlashPartMax + 2 * t] = m0;
        part[kFlashPartMax + 2 * t + 1] = m1;
        part[kFlashPartL + 2 * t] = l0;
        part[kFlashPartL + 2 * t + 1] = l1;
    }
    float* obase = part + kFlashPartO;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int d0 = 64 * w + 16 * mt;
        obase[(size_t) (2 * t) * kD + d0 + g] = o[mt][0];
        obase[(size_t) (2 * t + 1) * kD + d0 + g] = o[mt][1];
        obase[(size_t) (2 * t) * kD + d0 + g + 8] = o[mt][2];
        obase[(size_t) (2 * t + 1) * kD + d0 + g + 8] = o[mt][3];
    }
}

// The split arm's second launch, control arm.  grid rows * n_kv, 128 threads: one CTA per (row, KV head) folds the
// `chunks` partials with the online-softmax merge, o = sum_c o_c * exp(m_c - m_final), l likewise, then divides
// once and applies the same per-head store the single-launch kernel does.  Kept as the HYPER_QWEN4_ATTN_FAST=0
// arm: at decode it is rows*n_kv = 2 CTAs for 8*256 outputs, so every output waits on two SMs.
__global__ void __launch_bounds__(128, 4)
attend_flash_q4_merge_kernel(const float* __restrict__ scratch, int rows, int n_head, int n_kv, int chunks,
                             float* __restrict__ out) {
    const int who = blockIdx.x;
    const int row = who / n_kv, kvh = who % n_kv;
    if (row >= rows) return;
    __shared__ float sM[kFlashGroup];
    __shared__ float sL[kFlashGroup];
    __shared__ float sInv[kFlashGroup];
    const float* base = scratch + (size_t) who * (size_t) chunks * (size_t) kFlashPart;
    const int tid = threadIdx.x;

    if (tid < kFlashGroup) {
        float m = -INFINITY;
        for (int c = 0; c < chunks; ++c) m = fmaxf(m, base[(size_t) c * kFlashPart + tid]);
        sM[tid] = m;
    }
    __syncthreads();
    if (tid < kFlashGroup) {
        float l = 0.f;
        for (int c = 0; c < chunks; ++c) {
            const float mc = base[(size_t) c * kFlashPart + tid];
            const float a = mc == -INFINITY ? 0.f : expf(mc - sM[tid]);
            l += base[(size_t) c * kFlashPart + kFlashPartL + tid] * a;
        }
        sL[tid] = l;
        sInv[tid] = l > 0.f ? 1.f / l : 0.f;
    }
    __syncthreads();
    for (int idx = tid; idx < kFlashGroup * kFlashDim; idx += blockDim.x) {
        const int hh = idx / kFlashDim, d = idx - hh * kFlashDim;
        float o = 0.f;
        for (int c = 0; c < chunks; ++c) {
            const float* p = base + (size_t) c * kFlashPart;
            const float mc = p[hh];
            const float a = mc == -INFINITY ? 0.f : expf(mc - sM[hh]);
            o += p[kFlashPartO + (size_t) hh * kFlashDim + d] * a;
        }
        out[((size_t) row * (size_t) n_head + (size_t) (kvh * kFlashGroup + hh)) * (size_t) kFlashDim + d] =
            o * sInv[hh];
    }
}

// The split arm's second launch, fast arm: one CTA per (row, KV head, query head), grid rows*n_kv*kFlashGroup.
// The merge above is the same expression per output element; the only thing that changes is how many CTAs own it.
// At decode that is 16 CTAs instead of 2 for the same 2048 outputs, and each CTA reads only its own head's max,
// sum and 256 values from each partial instead of all 8 heads'.
//
// It is the same arithmetic, element for element: m is the max over the chunks, a = exp(m_c - m), l the sum of
// l_c*a, inv = 1/l (0 when l is 0), and the store is o*inv.  So the answer is bit-identical to the control arm,
// which is what lets HYPER_QWEN4_ATTN_FAST default to ON.
__global__ void __launch_bounds__(128, 4)
attend_flash_q4_merge_head_kernel(const float* __restrict__ scratch, int rows, int n_head, int n_kv, int chunks,
                                  float* __restrict__ out) {
    const int who = blockIdx.x / kFlashGroup;      // row * n_kv + kv head
    const int hh = blockIdx.x - who * kFlashGroup;  // this CTA's query head in the group
    const int row = who / n_kv, kvh = who % n_kv;
    if (row >= rows) return;
    __shared__ float sM;
    __shared__ float sInv;
    const float* base = scratch + (size_t) who * (size_t) chunks * (size_t) kFlashPart;
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int c = 0; c < chunks; ++c) m = fmaxf(m, base[(size_t) c * kFlashPart + hh]);
        float l = 0.f;
        for (int c = 0; c < chunks; ++c) {
            const float mc = base[(size_t) c * kFlashPart + hh];
            const float a = mc == -INFINITY ? 0.f : expf(mc - m);
            l += base[(size_t) c * kFlashPart + kFlashPartL + hh] * a;
        }
        sM = m;
        sInv = l > 0.f ? 1.f / l : 0.f;
    }
    __syncthreads();
    float* dst = out + ((size_t) row * (size_t) n_head + (size_t) (kvh * kFlashGroup + hh)) * (size_t) kFlashDim;
    for (int d = (int) threadIdx.x; d < kFlashDim; d += (int) blockDim.x) {
        float o = 0.f;
        for (int c = 0; c < chunks; ++c) {
            const float* p = base + (size_t) c * kFlashPart;
            const float mc = p[hh];
            const float a = mc == -INFINITY ? 0.f : expf(mc - sM);
            o += p[kFlashPartO + (size_t) hh * kFlashDim + d] * a;
        }
        dst[d] = o * sInv;
    }
}

}  // namespace flash_detail

bool attend_flash_q4_supported(int dim, int n_head, int n_kv) {
    if (dim != kFlashDim || n_kv <= 0 || n_head != kFlashGroup * n_kv) return false;
    static const bool mma = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        // flash is true on sm_80 and up; an unlisted lane has no row and keeps the fp32 mask kernel.
        return hyper::core::feature_on(hyper::core::Feature::flash,
                                       hyper::core::lane_rules(hyper::core::device_cc_inline(dev)),
                                       hyper::core::TierFlags{});
    }();
    return mma;
}

void attend_flash_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                     int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                     int sel_stride, const int32_t* sel_tail, float* out, void* stream, const long long* at,
                     const int32_t* row_slot, const RowTabWord* d_rows) {
    if (rows <= 0 || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    flash_detail::attend_flash_kernel<flash_detail::kFmtQ4><<<rows * n_kv, 128, 0, (cudaStream_t) stream>>>(
        q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot,
        d_rows);
}

void attend_flash_q8(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc, const uint16_t* vsc,
                     int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                     int sel_stride, const int32_t* sel_tail, float* out, void* stream, const long long* at,
                     const int32_t* row_slot) {
    if (rows <= 0 || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    flash_detail::attend_flash_kernel<flash_detail::kFmtQ8><<<rows * n_kv, 128, 0, (cudaStream_t) stream>>>(
        q, kc, ksc, vc, vsc, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot,
        nullptr);
}

void attend_flash_f16(const float* q, const uint16_t* kh, const uint16_t* vh, int64_t pos, int rows, int dim,
                      int n_head, int n_kv, float scale, const int32_t* sel_block, int sel_stride,
                      const int32_t* sel_tail, float* out, void* stream, const long long* at,
                      const int32_t* row_slot) {
    if (rows <= 0 || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    flash_detail::attend_flash_kernel<flash_detail::kFmtF16><<<rows * n_kv, 128, 0, (cudaStream_t) stream>>>(
        q, kh, nullptr, vh, nullptr, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot,
        nullptr);
}

// The split arm stops dividing the grid by SM count at this many chunks; above it a chunk adds tiny slices, not
// parallelism.  Kept as the scratch-sizing bound: the fast arm's plan may use fewer slices than this, never more,
// so a scratch sized here always covers a launch.
static constexpr int kFlashMaxChunks = kFlashSplitMaxChunks;

// The SM count the split plan sizes from, read once a process (a decode step used to ask the driver a layer).
static int flash_sm_count() {
    static const int sm = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 46;
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 46;
        cudaGetLastError();
        return v > 0 ? v : 46;
    }();
    return sm;
}

int attend_flash_q4_split_chunks(int rows, int n_kv) {
    if (rows <= 0 || n_kv <= 0) return 1;
    const int blocks_per_chunk = rows * n_kv;   // one (row, KV head) a CTA slice
    int want = (flash_sm_count() + blocks_per_chunk - 1) / blocks_per_chunk;   // aim for one slice a SM
    if (want < 1) want = 1;
    if (want > kFlashMaxChunks) want = kFlashMaxChunks;
    return want;
}

// The chunks and the slice width a launcher uses.  `sel_stride` is the selection ceiling this call was sized for
// (kQsaTopBlocks), so the plan's arithmetic is the same for every token and no scratch is ever resized per call.
static FlashSplitPlan flash_split_for(int rows, int n_kv, int sel_stride, bool fast) {
    FlashSplitPlan plan = flash_split_plan(rows, n_kv, sel_stride, flash_sm_count(), fast);
    if (!fast) {
        // The control arm is the old shape exactly: SM-count chunks and the in-kernel slice cut.
        plan.chunks = attend_flash_q4_split_chunks(rows, n_kv);
        plan.slice_blocks = 0;
        plan.merges = 1;
        plan.split = true;
    }
    return plan;
}

// The merge launch.  The fast arm gives every query head its own CTA (rows*n_kv*8); the control arm keeps the
// (row, KV head) CTA.  Same arithmetic, different occupancy.
static void flash_launch_merge(const float* scratch, int rows, int n_head, int n_kv, int chunks, float* out,
                               bool fast, cudaStream_t s) {
    if (fast) {
        flash_detail::attend_flash_q4_merge_head_kernel<<<rows * n_kv * kFlashGroup, 128, 0, s>>>(
            scratch, rows, n_head, n_kv, chunks, out);
    } else {
        flash_detail::attend_flash_q4_merge_kernel<<<rows * n_kv, 128, 0, s>>>(scratch, rows, n_head, n_kv, chunks,
                                                                              out);
    }
}

size_t attend_flash_q4_split_scratch(int rows, int n_head, int n_kv, int head_dim) {
    if (rows <= 0 || n_kv <= 0 || head_dim != kFlashDim || n_head != kFlashGroup * n_kv) return 0;
    const int chunks = attend_flash_q4_split_chunks(rows, n_kv);
    return (size_t) rows * (size_t) n_kv * (size_t) chunks * (size_t) flash_detail::kFlashPart * sizeof(float);
}

void attend_flash_q4_split(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq,
                           const uint16_t* vs, int64_t pos, int rows, int dim, int n_head, int n_kv, float scale,
                           const int32_t* sel_block, int sel_stride, const int32_t* sel_tail, float* out,
                           void* scratch, void* stream, const long long* at, const int32_t* row_slot,
                           const RowTabWord* d_rows) {
    if (rows <= 0 || scratch == nullptr || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    const bool fast = attn_fast_enabled();
    const FlashSplitPlan plan = flash_split_for(rows, n_kv, sel_stride, fast);
    cudaStream_t s = (cudaStream_t) stream;
    if (!plan.split) {
        // One slice covers the selection: the one-launch kernel already normalises in place, so the split would
        // only add an output-sized scratch write and a dependent second launch for the same answer.
        flash_detail::attend_flash_kernel<flash_detail::kFmtQ4><<<rows * n_kv, 128, 0, s>>>(
            q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot,
            d_rows);
        return;
    }
    flash_detail::attend_flash_split_kernel<flash_detail::kFmtQ4><<<dim3(plan.chunks, rows * n_kv), 128, 0, s>>>(
        q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, (float*) scratch,
        plan.chunks, plan.slice_blocks, at, row_slot, d_rows);
    flash_launch_merge((const float*) scratch, rows, n_head, n_kv, plan.chunks, out, fast, s);
}

void attend_flash_q8_split(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc,
                           const uint16_t* vsc, int64_t pos, int rows, int dim, int n_head, int n_kv, float scale,
                           const int32_t* sel_block, int sel_stride, const int32_t* sel_tail, float* out,
                           void* scratch, void* stream, const long long* at, const int32_t* row_slot) {
    if (rows <= 0 || scratch == nullptr || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    const bool fast = attn_fast_enabled();
    const FlashSplitPlan plan = flash_split_for(rows, n_kv, sel_stride, fast);
    cudaStream_t s = (cudaStream_t) stream;
    if (!plan.split) {
        flash_detail::attend_flash_kernel<flash_detail::kFmtQ8><<<rows * n_kv, 128, 0, s>>>(
            q, kc, ksc, vc, vsc, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot,
            nullptr);
        return;
    }
    flash_detail::attend_flash_split_kernel<flash_detail::kFmtQ8><<<dim3(plan.chunks, rows * n_kv), 128, 0, s>>>(
        q, kc, ksc, vc, vsc, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, (float*) scratch,
        plan.chunks, plan.slice_blocks, at, row_slot, nullptr);
    flash_launch_merge((const float*) scratch, rows, n_head, n_kv, plan.chunks, out, fast, s);
}

void attend_flash_f16_split(const float* q, const uint16_t* kh, const uint16_t* vh, int64_t pos, int rows, int dim,
                            int n_head, int n_kv, float scale, const int32_t* sel_block, int sel_stride,
                            const int32_t* sel_tail, float* out, void* scratch, void* stream,
                            const long long* at, const int32_t* row_slot) {
    if (rows <= 0 || scratch == nullptr || !attend_flash_q4_supported(dim, n_head, n_kv)) return;
    const bool fast = attn_fast_enabled();
    const FlashSplitPlan plan = flash_split_for(rows, n_kv, sel_stride, fast);
    cudaStream_t s = (cudaStream_t) stream;
    if (!plan.split) {
        flash_detail::attend_flash_kernel<flash_detail::kFmtF16><<<rows * n_kv, 128, 0, s>>>(
            q, kh, nullptr, vh, nullptr, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at,
            row_slot, nullptr);
        return;
    }
    flash_detail::attend_flash_split_kernel<flash_detail::kFmtF16><<<dim3(plan.chunks, rows * n_kv), 128, 0, s>>>(
        q, kh, nullptr, vh, nullptr, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, (float*) scratch,
        plan.chunks, plan.slice_blocks, at, row_slot, nullptr);
    flash_launch_merge((const float*) scratch, rows, n_head, n_kv, plan.chunks, out, fast, s);
}

}  // namespace hyper::qwen4
