// src/hyper/arch/qwen4/experts/qwen4_shexp.cu - Qwen4's shared expert in one launch a decode row, inside the Qwen4 unit.
//
// The six calls of qwen4.cpp's moe_shared (gate lin, up lin, swiglu_clamp, down lin, gate_inp lin, mul_sigmoid)
// are six launches a block and forty blocks a token.  At decode the products are GEMVs, so the whole expert fits
// in one block: the gate and up GEMVs into shared memory, the swiglu in place, the down GEMV out to fo, and the
// gate_inp dot and the sigmoid on fo.  The chain in qwen4.cpp stays and is still what a prompt batch calls.
//
// Arithmetic, read from the shared kernels and reproduced here:
//   - Q8_0 x Q8_1 per block is d_w * d_x * sum(q_w * q_x), codes as integers (native_mmvq.cu, small_q8_dot for
//     Q80Block).  A Q8_0 block is one fp16 scale then 32 int8 codes (34 bytes); a Q8_1 block is one fp16 scale,
//     one fp16 sum, then 32 int8 codes (36 bytes).
//   - swiglu_clamp_kernel (src/hyper/kernels.cu): g = min(g, limit); u = min(max(u, -limit), limit);
//     h = g / (1 + exp(-g)) * u.  The limit is clamp_shexp_[il].
//   - the down product's input is quantised to Q8_1 first, as lin() does when it is given no xq: the block's
//     d = amax / 127 from the f32 value, the codes with roundf, the stored scale as fp16 (q8_1_finite.hpp).
//   - mul_sigmoid_kernel with one_gate: fo[i] *= sigmoid(sg), one gate a row.
//
// Provenance: the fused shape follows the reference engines' fused MoE idea, reimplemented here; no code was
// copied.
#include "qwen4_shexp.hpp"

#include <cstddef>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::poly::qwen4 {
namespace {

/// An fp16 scale of a Q8_0 or Q8_1 block.  The Q8_1 sum is the second half and is never read by a Q8_0 dot.
__device__ __forceinline__ float shexp_block_scale(const unsigned char* blk) {
    const unsigned short s16 = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
    return __half2float(__ushort_as_half(s16));
}

/// Q8_0 scale and sum as fp16, clamped finite (q8_1_finite.hpp's arithmetic, copied into this unit so the arch
/// owns its convention).  A NaN stays NaN.
__device__ __forceinline__ float shexp_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

/// The block's quantised value for the full-precision scale d, amax = 0 meaning an all-zero block.
__device__ __forceinline__ signed char shexp_q8_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (signed char) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ float shexp_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

__device__ __forceinline__ float shexp_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

/// One Q8_0 row's dot with one Q8_1 row, a block at a time: the block's codes summed as integers, then scaled by
/// both fp16 scales.  Same reader as qwen4_hc.cu's hc_q8_dot and the engine's Q8_0 dot.
__device__ __forceinline__ float shexp_q8_dot(const unsigned char* __restrict__ wrow,
                                              const unsigned char* __restrict__ xrow, int n) {
    float acc = 0.f;
    for (int b = 0; b < n / kShexpQ8BlockValues; ++b) {
        const unsigned char* wb = wrow + (std::size_t) b * kShexpQ8_0BlockBytes;
        const unsigned char* xb = xrow + (std::size_t) b * kShexpQ8_1BlockBytes;
        const signed char* qw = (const signed char*) (wb + 2);
        const signed char* qx = (const signed char*) (xb + 4);
        int sum = 0;
        for (int j = 0; j < kShexpQ8BlockValues; ++j) sum += (int) qw[j] * (int) qx[j];
        acc += shexp_block_scale(wb) * shexp_block_scale(xb) * (float) sum;
    }
    return acc;
}

/// One row: the two GEMVs, the swiglu, the down GEMV, and the gate_inp sigmoid on fo.  256 threads.
__global__ void shexp_fused_kernel(const unsigned char* __restrict__ xq, const float* __restrict__ xn,
                                   const unsigned char* __restrict__ gate_q8,
                                   const unsigned char* __restrict__ up_q8,
                                   const unsigned char* __restrict__ down_q8,
                                   const float* __restrict__ gate_inp, float clamp, float* __restrict__ fo,
                                   int e, int hid) {
    const int t = blockIdx.x;
    extern __shared__ float smem[];
    float* g = smem;             // hid: the gate's GEMV
    float* u = g + hid;          // hid: the up GEMV
    float* h = u + hid;          // hid: the swiglu, then the down GEMV's input
    unsigned char* hq = (unsigned char*) (h + hid);   // (hid / 32) Q8_1 blocks of h
    __shared__ float red[256];   // one partial a thread, as hc_read_fused_kernel's reduction

    const int nb_x = e / kShexpQ8BlockValues;
    const int nb_h = hid / kShexpQ8BlockValues;
    const std::size_t wrow = (std::size_t) nb_x * kShexpQ8_0BlockBytes;
    const std::size_t drow = (std::size_t) nb_h * kShexpQ8_0BlockBytes;
    const unsigned char* xrow = xq + (std::size_t) t * nb_x * kShexpQ8_1BlockBytes;
    const float* xr = xn + (std::size_t) t * e;
    float* orow = fo + (std::size_t) t * e;

    // Phase A: the gate and up GEMVs.  One thread an output row, the row's blocks walked in order, as the
    // engine's own Q8_0 dot reads them.
    for (int k = threadIdx.x; k < hid; k += blockDim.x)
        g[k] = shexp_q8_dot(gate_q8 + (std::size_t) k * wrow, xrow, e);
    for (int k = threadIdx.x; k < hid; k += blockDim.x)
        u[k] = shexp_q8_dot(up_q8 + (std::size_t) k * wrow, xrow, e);
    __syncthreads();

    // Phase B: swiglu_clamp_kernel's expression, in place in h.
    for (int i = threadIdx.x; i < hid; i += blockDim.x) {
        const float gv = fminf(g[i], clamp);
        const float uv = fminf(fmaxf(u[i], -clamp), clamp);
        h[i] = gv / (1.0f + expf(-gv)) * uv;
    }
    __syncthreads();

    // Phase C: h to Q8_1, a warp a block, as native_quantize_q8_1_kernel does it (the codes from d = amax / 127,
    // the stored scale fp16).  The sum is written too, so the block is a whole Q8_1 block.
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    for (int b = warp; b < nb_h; b += warps) {
        const float x = h[(std::size_t) b * kShexpQ8BlockValues + lane];
        const float amax = shexp_warp_max(fabsf(x));
        const float d = shexp_finite(amax / 127.0f);
        const float sum = shexp_warp_sum(x);
        unsigned char* blk = hq + (std::size_t) b * kShexpQ8_1BlockBytes;
        if (lane == 0) {
            const unsigned short dh = __half_as_ushort(__float2half(d));
            const unsigned short sh = __half_as_ushort(__float2half(shexp_finite(sum)));
            blk[0] = (unsigned char) (dh & 0xFFu);
            blk[1] = (unsigned char) (dh >> 8);
            blk[2] = (unsigned char) (sh & 0xFFu);
            blk[3] = (unsigned char) (sh >> 8);
        }
        ((signed char*) (blk + 4))[lane] = shexp_q8_code(x, d, amax);
    }
    __syncthreads();

    // Phase D: the down GEMV, overwriting fo as the down lin does.
    for (int i = threadIdx.x; i < e; i += blockDim.x)
        orow[i] = shexp_q8_dot(down_q8 + (std::size_t) i * drow, hq, hid);

    // Phase E: the gate_inp dot over the f32 row (that weight is F32, so lin reads xn, not the Q8_1 codes), one
    // gate a row, then mul_sigmoid's multiply.  A thread multiplies back the same fo entries it wrote above.
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += gate_inp[i] * xr[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float sig = 1.0f / (1.0f + expf(-red[0]));
    for (int i = threadIdx.x; i < e; i += blockDim.x) orow[i] *= sig;
}

}  // namespace

void shexp_fused(const void* xq_q8_1, const float* xn, const void* gate_q8, const void* up_q8, const void* down_q8,
                 const float* gate_inp, float clamp, float* fo, int e, int hid, int rows, void* stream) {
    if (!shexp_fused_fits(e, hid, rows)) return;
    // g, u and h, then the Q8_1 image of h: 3 * hid floats and (hid / 32) 36-byte blocks.
    const std::size_t smem = (std::size_t) (3 * hid) * sizeof(float) +
                             (std::size_t) (hid / kShexpQ8BlockValues) * kShexpQ8_1BlockBytes;
    if (smem > 48u * 1024u) return;   // the default shared-memory budget; e 2048, hid 512 is 6720 bytes
    shexp_fused_kernel<<<rows, 256, smem, (cudaStream_t) stream>>>(
        (const unsigned char*) xq_q8_1, xn, (const unsigned char*) gate_q8, (const unsigned char*) up_q8,
        (const unsigned char*) down_q8, gate_inp, clamp, fo, e, hid);
}

}  // namespace strata::poly::qwen4
