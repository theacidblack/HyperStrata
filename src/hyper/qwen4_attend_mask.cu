// src/hyper/qwen4_attend_mask.cu - see qwen4_attend_mask.hpp.
//
// One warp a (query row, query head).  A warp reads the selected positions' keys and values straight from the
// quantised cache and keeps an online (running max, running sum) softmax, so the result is the dense softmax
// restricted to the selected positions.  Eight warps a CUDA block.  The head width is a template: Qwen4's is
// 256, so the eight values a lane owns live in registers.
#include "qwen4_attend_mask.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::poly::qwen4 {
namespace {

__device__ __forceinline__ bool block_selected(const int32_t* sel, int n, int32_t b) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const int32_t v = sel[mid];
        if (v == b) return true;
        if (v < b) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float scale_at(const uint16_t* s) { return __half2float(__ushort_as_half(*s)); }

template <int D>
__global__ void attend_mask_q4_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq,
                                      const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vq,
                                      const uint16_t* __restrict__ vs, int64_t pos, int rows, int n_head, int n_kv,
                                      float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                                      const int32_t* __restrict__ sel_tail, float* __restrict__ out) {
    constexpr int kPer = D / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int who = blockIdx.x * (blockDim.x >> 5) + warp;  // row * n_head + head
    if (who >= rows * n_head) return;
    const int row = who / n_head, h = who % n_head;
    const int kvh = h / (n_head / n_kv);
    const float* base = q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) D;
    const int64_t here = pos + row;
    const int32_t* sel = sel_block + (size_t) row * (size_t) sel_stride;
    int n_sel = 0;
    while (n_sel < sel_stride && sel[n_sel] >= 0) ++n_sel;
    const bool dense = n_sel == 0;   // no selection: the whole causal prefix, the dense answer
    const int64_t t_first = sel_tail[2 * (size_t) row], t_last = sel_tail[2 * (size_t) row + 1];

    const size_t krow = (size_t) (n_kv * D / 2);          // quants bytes of one cache row
    const size_t srow = (size_t) (n_kv * D / 32);         // scales of one cache row
    const size_t kstride = (size_t) kvh * (size_t) (D / 2);
    const size_t sstride = (size_t) kvh * (size_t) (D / 32);

    float m = -INFINITY, l = 0.f;
    float acc[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) acc[i] = 0.f;

    for (int64_t p = 0; p <= here; ++p) {
        bool take;
        if (dense) {
            take = true;
        } else if (p >= t_first && p <= t_last) {
            take = true;
        } else {
            take = block_selected(sel, n_sel, (int32_t) (p >> 2));
        }
        if (!take) continue;
        const size_t kb = (size_t) p * krow + kstride;
        const size_t sb = (size_t) p * srow + sstride;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = lane + 32 * i;
            const int within = j & 31;
            const uint8_t byte = kq[kb + (size_t) ((j >> 5) * 16 + (within & 15))];
            const int code = (within < 16) ? (byte & 0x0F) : (byte >> 4);
            dot += base[j] * ((float) (code - 8) * scale_at(ks + sb + (j >> 5)));
        }
        dot = warp_sum(dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
        if (dot > m) {
            const float e = __expf(m - dot);
            l *= e;
#pragma unroll
            for (int i = 0; i < kPer; ++i) acc[i] *= e;
            m = dot;
        }
        const float w = __expf(dot - m);
        l += w;
        const size_t vb = (size_t) p * krow + kstride;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = lane + 32 * i;
            const int within = j & 31;
            const uint8_t byte = vq[vb + (size_t) ((j >> 5) * 16 + (within & 15))];
            const int code = (within < 16) ? (byte & 0x0F) : (byte >> 4);
            acc[i] += w * ((float) (code - 8) * scale_at(vs + sb + (j >> 5)));
        }
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int j = lane + 32 * i;
        out[((size_t) row * (size_t) n_head + (size_t) h) * (size_t) D + (size_t) j] = acc[i] * inv;
    }
}

}  // namespace

void attend_mask_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                    int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream) {
    if (rows <= 0) return;
    if (dim != 256) return;   // the only head width this architecture has; the caller keeps the dense path
    const int warps = 8;
    const int blocks = (rows * n_head + warps - 1) / warps;
    attend_mask_q4_kernel<256><<<blocks, 32 * warps, 0, (cudaStream_t) stream>>>(
        q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out);
}

void attend_mask_q8(const float*, const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int64_t, int, int,
                    int, int, float, const int32_t*, int, const int32_t*, float*, void*) {
    // q8_0 selection is not wired yet; the caller keeps the dense path for it.
}

}  // namespace strata::poly::qwen4
