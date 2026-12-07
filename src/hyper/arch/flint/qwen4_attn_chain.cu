// src/hyper/qwen4_attn_chain.cu - Qwen4's fused attention-chain launches.
//
// Both kernels here replace a pair (or a triple) of existing launches with one, and reproduce the existing
// kernels' bytes exactly.  The quantizers are copied, not shared: a change to the shared store or quantize
// kernel must not silently move this unit's cache bytes, and a change here must never move another arch.
#include "qwen4_attn_chain.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

#include "strata/kernels/q8_1_finite.hpp"

namespace strata::poly::qwen4 {
namespace {

// kernels.cu's warp_sum, the same XOR tree the RMS norm's block reduction uses.  The order is part of the
// contract: a serial sum would round differently and the stored normed row would not match head_norm_rope.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

// kernels.cu's block_sum: warp trees, then one serial pass over the warps' totals.
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / 32; ++k) s += part[k];
    __syncthreads();
    return s;
}

// store_q4_kernel's per-block math, copied expression for expression from kernels.cu: d = max / -8 with the
// signed extreme, truncation with an upper clamp only, and values j and j + 16 in byte j's two nibbles.
// One thread calls this, so the reads and the rounding are the ones the shared kernel's block thread makes.
__device__ __forceinline__ void store_q4_block(const float* __restrict__ xr, uint8_t* __restrict__ qr,
                                                half* __restrict__ scale_slot) {
    float amax = 0.0f;
    float max = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = xr[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            max = v;
        }
    }
    const float d = max / -8;
    const float id = d ? 1.0f / d : 0.0f;
    *scale_slot = __float2half(d);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float x0 = xr[j] * id;
        const float x1 = xr[j + 16] * id;
        const uint8_t xi0 = min(15, (int) (int8_t) (x0 + 8.5f));
        const uint8_t xi1 = min(15, (int) (int8_t) (x1 + 8.5f));
        qr[j] = xi0;
        qr[j] |= xi1 << 4;
    }
}

// One CTA a (row, KV head).  The first `dim` lanes' worth of the block norms and ropes the K head exactly as
// head_norm_rope_kernel does; the result is kept in shared memory so the q4_0 quantizer reads the same floats
// the shared kernel would have read from k_.  The same CTA then quantizes that K head and the row's V head.
__global__ void kv_norm_store_q4_pair_kernel(const float* __restrict__ kraw, const float* __restrict__ vraw,
                                             const float* __restrict__ w, uint8_t* __restrict__ kq,
                                             uint16_t* __restrict__ ks, uint8_t* __restrict__ vq,
                                             uint16_t* __restrict__ vs, int dim, int n_kv, int n_rot,
                                             float theta_scale, long long pos, int rows, float eps,
                                             const long long* __restrict__ p) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= rows) return;
    const int t = threadIdx.x;
    __shared__ float part[8];
    __shared__ float ksh[256];

    const float* kr = kraw + ((size_t) row * (size_t) n_kv + (size_t) head) * (size_t) dim;
    float ss = 0.0f;
    for (int i = t; i < dim; i += (int) blockDim.x) ss += kr[i] * kr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(dim) + eps);

    // head_norm_rope_kernel's position: the first token's place comes from `at` when it is given, else `pos`.
    const float own = float((p ? *p : pos) + row);
    const int half = n_rot / 2;
    for (int i = t; i < dim; i += (int) blockDim.x) {
        if (i >= n_rot) {
            ksh[i] = w ? kr[i] * scale * w[i] : kr[i] * scale;
            continue;
        }
        const int j = i < half ? i : i - half;
        const float turn = own * powf(theta_scale, float(j));
        const float x0 = w ? kr[j] * scale * w[j] : kr[j] * scale;
        const float x1 = w ? kr[j + half] * scale * w[j + half] : kr[j + half] * scale;
        ksh[i] = i < half ? x0 * cosf(turn) - x1 * sinf(turn) : x0 * sinf(turn) + x1 * cosf(turn);
    }
    __syncthreads();

    // The cache row is the position `at` holds when the launch runs (store_q4_at, ring 0), or pos + row.
    const long long crow = (p ? *p : pos) + row;
    const int width = n_kv * dim;
    const int nb_head = dim / 32;
    const int nb = width / 32;
    if (t < nb_head) {
        // This head's blocks of the K row: global block index head * nb_head + t.
        const int blk = head * nb_head + t;
        store_q4_block(ksh + t * 32, kq + (size_t) crow * (size_t) (width / 2) + (size_t) blk * 16,
                       (__half*) ks + (size_t) crow * (size_t) nb + (size_t) blk);
    } else if (t < 2 * nb_head) {
        // The same block index of the V row, read straight from the projection's output.
        const int b = t - nb_head;
        const int blk = head * nb_head + b;
        const float* vr = vraw + ((size_t) row * (size_t) n_kv + (size_t) head) * (size_t) dim + (size_t) b * 32;
        store_q4_block(vr, vq + (size_t) crow * (size_t) (width / 2) + (size_t) blk * 16,
                       (__half*) vs + (size_t) crow * (size_t) nb + (size_t) blk);
    }
}

// native_mmvq.cu's Q81Block: an fp16 scale and an fp16 sum, then 32 int8 codes.
struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4, "Q8_1 block layout");

// native_mmvq.cu's warp reductions: the same XOR order, so the block's scale, its sum and its codes match.
__device__ __forceinline__ float q8_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}
__device__ __forceinline__ float q8_warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

// One warp a 32-value block, as native_quantize_q8_1_kernel.  The gated value is written back to acc first, so
// the floats are mul_sigmoid's and the block bytes are native_quantize_q8_1's over those floats.
__global__ void attn_gate_mul_q8_kernel(float* __restrict__ acc, const float* __restrict__ g,
                                         Q81Block* __restrict__ y, int n, int rows, int g_stride,
                                         bool one_gate) {
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int nb = n / 32;
    const int blk = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (blk >= rows * nb) return;
    const int row = blk / nb;
    const int b = blk % nb;
    const int i = b * 32 + lane;

    const float gate = g[(size_t) row * (size_t) g_stride + (size_t) (one_gate ? 0 : i)];
    const float xi = acc[(size_t) row * (size_t) n + (size_t) i] * (1.0f / (1.0f + expf(-gate)));
    acc[(size_t) row * (size_t) n + (size_t) i] = xi;

    const float amax = q8_warp_max(fabsf(xi));
    const float sum = q8_warp_sum(xi);
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = kernels::q8_1_quant(xi, d, amax);
    y[blk].qs[lane] = q;
    if (lane == 0) y[blk].ds = kernels::q8_1_ds(d, sum);
}

}  // namespace

void kv_norm_store_q4_pair(const float* kraw, const float* vraw, const float* k_norm, uint8_t* kq, uint16_t* ks,
                           uint8_t* vq, uint16_t* vs, int dim, int n_kv, int n_rot, float theta_scale,
                           int64_t pos, int rows, float eps, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (dim > 256) throw std::invalid_argument("kv_norm_store_q4_pair: head_dim is wider than 256");
    if ((dim & 31) != 0) throw std::invalid_argument("kv_norm_store_q4_pair: head_dim is not a multiple of 32");
    if ((n_rot & 1) != 0) throw std::invalid_argument("kv_norm_store_q4_pair: n_rot is not even");
    // head_norm_rope_kernel's own launch shape: 256 threads at 256 and wider, 128 below it.  Matching it keeps
    // the RMS sum's block reduction in the same order, which is what makes the stored floats bit-identical.
    const unsigned threads = dim >= 256 ? 256u : 128u;
    const dim3 grid((unsigned) rows, (unsigned) n_kv);
    if (at)
        kv_norm_store_q4_pair_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
            kraw, vraw, k_norm, kq, ks, vq, vs, dim, n_kv, n_rot, theta_scale, (long long) pos, rows, eps, at);
    else
        kv_norm_store_q4_pair_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
            kraw, vraw, k_norm, kq, ks, vq, vs, dim, n_kv, n_rot, theta_scale, (long long) pos, rows, eps, nullptr);
}

void attn_gate_mul_q8(float* acc, const float* gate, void* q8, int n, int rows, int g_stride, bool one_gate,
                      void* stream) {
    if (rows <= 0) return;
    if ((n & 31) != 0) throw std::invalid_argument("attn_gate_mul_q8: n is not a multiple of 32");
    constexpr unsigned kThreads = 256;
    const int warps = (int) (kThreads >> 5);
    const int blocks = (rows * (n / 32) + warps - 1) / warps;
    attn_gate_mul_q8_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(acc, gate, (Q81Block*) q8, n, rows,
                                                                           g_stride, one_gate);
}

}  // namespace strata::poly::qwen4

