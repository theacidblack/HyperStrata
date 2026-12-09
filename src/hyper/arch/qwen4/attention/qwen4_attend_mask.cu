// src/hyper/arch/qwen4/attention/qwen4_attend_mask.cu - see qwen4_attend_mask.hpp.
//
// One warp a (query row, query head).  A warp reads the selected positions' keys and values straight from the
// attention cache and keeps an online (running max, running sum) softmax, so the result is the dense softmax
// restricted to the selected positions.  Eight warps a CUDA block.  The head width is a template: Qwen4's is
// 256, so the eight values a lane owns live in registers.
//
// Three cache formats share the walk and the softmax: q4_0 (a byte carries values j and j + 16), q8_0 (one
// signed code a value, one half scale a 32) and fp16 (the half itself, no scale).  The format is a template
// parameter, so the dequant is resolved at compile time and the loop carries no branch.
#include "qwen4_attend_mask.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace hyper::qwen4 {
namespace {

constexpr int kFmtQ4 = 0;
constexpr int kFmtQ8 = 1;
constexpr int kFmtF16 = 2;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float scale_at(const uint16_t* s) { return __half2float(__ushort_as_half(*s)); }

// Value j of one cached position.  kc is the row's first key (codes, quants or halves), ks its scales.
template <int FMT>
__device__ __forceinline__ float mask_key(const void* kc, const uint16_t* ks, int j) {
    if constexpr (FMT == kFmtQ4) {
        const uint8_t byte = ((const uint8_t*) kc)[(j >> 5) * 16 + (j & 15)];
        const int code = (j & 31) < 16 ? (byte & 0x0F) : (byte >> 4);
        return (float) (code - 8) * scale_at(ks + (j >> 5));
    } else if constexpr (FMT == kFmtQ8) {
        return (float) ((const int8_t*) kc)[j] * scale_at(ks + (j >> 5));
    } else {
        return __half2float(((const half*) kc)[j]);
    }
}

// One cached position's first element.  The packed formats index bytes, fp16 indexes halves.
template <int FMT>
__device__ __forceinline__ const void* mask_row(const void* base, size_t off) {
    if constexpr (FMT == kFmtF16) return (const half*) base + off;
    else return (const uint8_t*) base + off;
}

template <int D, int FMT>
__global__ void attend_mask_kernel(const float* __restrict__ q, const void* __restrict__ kc,
                                   const uint16_t* __restrict__ ks, const void* __restrict__ vc,
                                   const uint16_t* __restrict__ vs, int64_t pos, int rows, int n_head, int n_kv,
                                   float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                                   const int32_t* __restrict__ sel_tail, float* __restrict__ out,
                                   const long long* __restrict__ at_pos,
                                   const int32_t* __restrict__ row_slot = nullptr) {
    constexpr int kPer = D / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int who = blockIdx.x * (blockDim.x >> 5) + warp;  // row * n_head + head
    if (who >= rows * n_head) return;
    const int row = who / n_head, h = who % n_head;
    const int kvh = h / (n_head / n_kv);
    const float* base = q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) D;
    const int64_t here = (at_pos ? (int64_t) at_pos[0] : pos) + row;
    const int32_t* sel = sel_block + (size_t) row * (size_t) sel_stride;
    const int64_t t_first = sel_tail[2 * (size_t) row], t_last = sel_tail[2 * (size_t) row + 1];
    // Walk the selection, not the prefix: the visible positions are the selected complete blocks plus the
    // trailing block, in ascending order.  Dense rows and any selection the walk cannot reproduce (see
    // AttendMaskWalk) keep the old per-position scan.
    AttendMaskWalk walk;
    walk.init(sel, sel_stride, here, t_first, t_last);

    // Strides of one cache row and of this KV head's slice, in the format's own element unit (bytes for the
    // packed formats, halves for fp16).
    size_t krow, srow, kstride, sstride;
    if constexpr (FMT == kFmtQ4) {
        krow = (size_t) (n_kv * D / 2);
        srow = (size_t) (n_kv * D / 32);
        kstride = (size_t) kvh * (size_t) (D / 2);
        sstride = (size_t) kvh * (size_t) (D / 32);
    } else if constexpr (FMT == kFmtQ8) {
        krow = (size_t) (n_kv * D);
        srow = (size_t) (n_kv * D / 32);
        kstride = (size_t) kvh * (size_t) D;
        sstride = (size_t) kvh * (size_t) (D / 32);
    } else {
        krow = (size_t) (n_kv * D);
        srow = 0;
        kstride = (size_t) kvh * (size_t) D;
        sstride = 0;
    }

    float m = -INFINITY, l = 0.f;
    float acc[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) acc[i] = 0.f;

    for (int64_t p; walk.next(p);) {
        // The host KV tier: this position's bytes are at row_slot[p], not at p. -1 is an overflowed block,
        // which the caller never takes this arm for (it reads that row from host instead).
        if (row_slot != nullptr) p = row_slot[p];
        const size_t off = (size_t) p * krow + kstride;
        const void* kb = mask_row<FMT>(kc, off);
        const void* vb = mask_row<FMT>(vc, off);
        const uint16_t* sb = FMT == kFmtF16 ? nullptr : ks + (size_t) p * srow + sstride;
        // V has its own per-block scales: K's must never decode the value blend.
        const uint16_t* sbv = FMT == kFmtF16 ? nullptr : vs + (size_t) p * srow + sstride;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = lane + 32 * i;
            dot += base[j] * mask_key<FMT>(kb, sb, j);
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
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int j = lane + 32 * i;
            acc[i] += w * mask_key<FMT>(vb, sbv, j);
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
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream, const long long* at,
                    const int32_t* row_slot) {
    if (rows <= 0) return;
    if (dim != 256) throw std::runtime_error("attend_mask_q4: the attend mask is written for dim 256, got " + std::to_string(dim));
    const int warps = 8;
    const int blocks = (rows * n_head + warps - 1) / warps;
    attend_mask_kernel<256, kFmtQ4><<<blocks, 32 * warps, 0, (cudaStream_t) stream>>>(
        q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot);
}

void attend_mask_q8(const float* q, const int8_t* kc, const uint16_t* ksc, const int8_t* vc, const uint16_t* vsc,
                    int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                    int sel_stride, const int32_t* sel_tail, float* out, void* stream, const long long* at,
                    const int32_t* row_slot) {
    if (rows <= 0) return;
    if (dim != 256) throw std::runtime_error("attend_mask_q8: the attend mask is written for dim 256, got " + std::to_string(dim));
    const int warps = 8;
    const int blocks = (rows * n_head + warps - 1) / warps;
    attend_mask_kernel<256, kFmtQ8><<<blocks, 32 * warps, 0, (cudaStream_t) stream>>>(
        q, kc, ksc, vc, vsc, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot);
}

void attend_mask_f16(const float* q, const uint16_t* kh, const uint16_t* vh, int64_t pos, int rows, int dim,
                     int n_head, int n_kv, float scale, const int32_t* sel_block, int sel_stride,
                     const int32_t* sel_tail, float* out, void* stream, const long long* at,
                     const int32_t* row_slot) {
    if (rows <= 0) return;
    if (dim != 256) throw std::runtime_error("attend_mask_f16: the attend mask is written for dim 256, got " + std::to_string(dim));
    const int warps = 8;
    const int blocks = (rows * n_head + warps - 1) / warps;
    attend_mask_kernel<256, kFmtF16><<<blocks, 32 * warps, 0, (cudaStream_t) stream>>>(
        q, kh, nullptr, vh, nullptr, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, out, at, row_slot);
}

}  // namespace hyper::qwen4
