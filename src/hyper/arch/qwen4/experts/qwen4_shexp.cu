// src/hyper/arch/qwen4/experts/qwen4_shexp.cu - Qwen4's shared expert in three tiled launches a decode row,
// inside the Qwen4 unit.
//
// The six calls of qwen4.cpp's moe_shared (gate lin, up lin, swiglu_clamp, down lin, gate_inp lin, mul_sigmoid)
// are six launches a block and forty blocks a token.  At decode the products are GEMVs, so four of the six fold
// into three launches: gate and up with the swiglu and h's Q8_1 image, the gate_inp dot with its sigmoid, then
// the down GEMV times that sigmoid.  Each one is tiled over its output rows, 32 rows a block, because one block
// on a 3.1 M-multiply call leaves 45 of the card's 46 SMs idle.  The chain in qwen4.cpp stays and is still what
// a prompt batch calls.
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

namespace hyper::qwen4 {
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

/// The gate and up GEMVs, the swiglu and the Q8_1 image of h, one 32-row tile of h a block.  A block is one
/// warp: lane l owns h row tile*32 + l, so the block's 32 values are one whole Q8_1 block and the XOR-tree max
/// and sum below read the same 32 values in the same lane order the one-block kernel read them in.  Each h row's
/// dot walks the input's blocks in order inside its own thread, so the image bytes are the old launch's bytes.
__global__ void shexp_gate_up_kernel(const unsigned char* __restrict__ xq, const unsigned char* __restrict__ gate_q8,
                                     const unsigned char* __restrict__ up_q8, float clamp,
                                     unsigned char* __restrict__ hq, int e, int hid) {
    const int t = blockIdx.y;
    const int tile = blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int k = tile * kShexpTileRows + lane;
    const int nb_x = e / kShexpQ8BlockValues;
    const int nb_h = hid / kShexpQ8BlockValues;
    const std::size_t wrow = (std::size_t) nb_x * kShexpQ8_0BlockBytes;
    const unsigned char* xrow = xq + (std::size_t) t * nb_x * kShexpQ8_1BlockBytes;

    // Phase A and B of the one-block kernel, for this row alone: the gate and up GEMVs, then the swiglu in h.
    const float g = shexp_q8_dot(gate_q8 + (std::size_t) k * wrow, xrow, e);
    const float u = shexp_q8_dot(up_q8 + (std::size_t) k * wrow, xrow, e);
    const float gv = fminf(g, clamp);
    const float uv = fminf(fmaxf(u, -clamp), clamp);
    const float h = gv / (1.0f + expf(-gv)) * uv;

    // Phase C: h to Q8_1, the same warp max and sum over the same 32 values (native_quantize_q8_1's arithmetic).
    const float amax = shexp_warp_max(fabsf(h));
    const float d = shexp_finite(amax / 127.0f);
    const float sum = shexp_warp_sum(h);
    unsigned char* blk = hq + ((std::size_t) t * nb_h + tile) * kShexpQ8_1BlockBytes;
    if (lane == 0) {
        const unsigned short dh = __half_as_ushort(__float2half(d));
        const unsigned short sh = __half_as_ushort(__float2half(shexp_finite(sum)));
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
    }
    ((signed char*) (blk + 4))[lane] = shexp_q8_code(h, d, amax);
}

/// The gate_inp dot over the f32 row and its sigmoid, one block a row, 256 threads: 2048 multiplies, and this
/// exact 256-thread stride and tree is the sum lin(..., xn_, ...) and mul_sigmoid take, so it stays one block.
__global__ void shexp_gate_inp_kernel(const float* __restrict__ gate_inp, const float* __restrict__ xn,
                                      float* __restrict__ sig, int e) {
    const int t = blockIdx.x;
    const float* xr = xn + (std::size_t) t * e;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += gate_inp[i] * xr[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) sig[t] = 1.0f / (1.0f + expf(-red[0]));
}

/// The down GEMV and the multiply by sigmoid(sg), one 32-row tile of fo a block.  A thread owns one output row
/// and walks its h image in block order, as the one-block kernel's thread did, so orow[i] is the same product
/// times the same sigmoid.
__global__ void shexp_down_kernel(const unsigned char* __restrict__ down_q8, const unsigned char* __restrict__ hq,
                                  const float* __restrict__ sig, float* __restrict__ fo, int e, int hid) {
    const int t = blockIdx.y;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= e) return;
    const int nb_h = hid / kShexpQ8BlockValues;
    const std::size_t drow = (std::size_t) nb_h * kShexpQ8_0BlockBytes;
    const unsigned char* hrow = hq + (std::size_t) t * nb_h * kShexpQ8_1BlockBytes;
    fo[(std::size_t) t * e + i] = shexp_q8_dot(down_q8 + (std::size_t) i * drow, hrow, hid) * sig[t];
}

}  // namespace

void shexp_fused(const void* xq_q8_1, const float* xn, const void* gate_q8, const void* up_q8, const void* down_q8,
                 const float* gate_inp, float clamp, float* fo, void* hq, float* sig, int e, int hid, int rows,
                 void* stream) {
    if (!shexp_fused_fits(e, hid, rows)) return;
    if (hq == nullptr || sig == nullptr) return;   // the gate/up launch needs h's image and the sigmoid's row
    cudaStream_t s = (cudaStream_t) stream;
    const int nb_h = hid / kShexpQ8BlockValues;
    // Three launches over the output rows: hid/32 + 1 + e/32 blocks a row where the fused launch used one block
    // on one SM.  The chain between them is the stream's own order, so no host waits are added.
    shexp_gate_up_kernel<<<dim3(nb_h, rows), kShexpTileRows, 0, s>>>(
        (const unsigned char*) xq_q8_1, (const unsigned char*) gate_q8, (const unsigned char*) up_q8, clamp,
        (unsigned char*) hq, e, hid);
    shexp_gate_inp_kernel<<<rows, 256, 0, s>>>(gate_inp, xn, sig, e);
    shexp_down_kernel<<<dim3(e / kShexpQ8BlockValues, rows), kShexpTileRows, 0, s>>>(
        (const unsigned char*) down_q8, (const unsigned char*) hq, sig, fo, e, hid);
}

}  // namespace hyper::qwen4
