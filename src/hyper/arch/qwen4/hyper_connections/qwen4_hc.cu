// src/hyper/arch/qwen4/hyper_connections/qwen4_hc.cu - Qwen4's hyper-connection kernels, inside the Qwen4 unit.
//
// Four streams of 2048 are held per token as one 8192 vector, stream-major.  The five-call module is the first
// four launches here: grouped RMSNorm, the down/inject epilogues, the gated mean, and the write-back.  The two
// matrix products go through the unit's existing lin() (Q8_0 weights).  See qwen4_hc.hpp for the formulas.
//
// At decode row counts that chain is launch-bound, so two fused kernels sit beside it: hc_read_fused_kernel
// (the norm, the down GEMV over Q8_0, the epilogues and the up GEMV folded into the gated mean, one launch a
// row) and hc_combine_norm_kernel (the write-back and the next norm, one launch a (row, stream)).  Two more pair
// the Q8_1 images into those launches: hc_mean_q8_kernel (the gated mean and h0's image) and
// hc_combine_norm_q8_kernel (the write-back, the next norm and xh's image), which delete the separate
// native_quantize_q8_1 launches per read.  The chain stays and is still what prefill calls.  Provenance: the fused
// shape follows the reference engines' hc_fused idea, reimplemented here; no code was copied.
#include "qwen4_hc.hpp"

#include <algorithm>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::poly::qwen4 {
namespace {

__global__ void hc_norm_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                               float* __restrict__ xh, int hc, int e, float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const float* xs = x + (size_t) t * hc * e + (size_t) s * e;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xs[i] * xs[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    const float* g = gamma + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = xs[i] * inv * g[i];
}

__global__ void hc_pre_kernel(const float* __restrict__ u, float* __restrict__ lo, float* __restrict__ b,
                              int hc, int lr, int stride) {
    const int t = blockIdx.x;
    const float* row = u + (size_t) t * stride;
    if (threadIdx.x < lr) lo[(size_t) t * lr + threadIdx.x] = hc_silu_scaled(row[threadIdx.x], hc);
    if (b && threadIdx.x < hc) b[(size_t) t * hc + threadIdx.x] = hc_inject_weight(row[lr + threadIdx.x], hc);
}

// One block a (row, 256-channel group): every output channel is independent, so the group split changes no sum
// and lets the row use several SMs instead of one, which is what a one-block-a-row launch costs at decode.
__global__ void hc_mean_kernel(const float* __restrict__ gate, const float* __restrict__ xh,
                               float* __restrict__ h0, int hc, int e, int per_row) {
    const int t = blockIdx.x / per_row;
    const int i = (int) (blockIdx.x - t * per_row) * (int) blockDim.x + (int) threadIdx.x;
    if (i >= e) return;
    const float* g = gate + (size_t) t * hc * e;
    const float* x = xh + (size_t) t * hc * e;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], x[(size_t) s * e + i], hc);
    h0[(size_t) t * e + i] = acc;
}

__global__ void hc_combine_kernel(float* __restrict__ r, const float* __restrict__ h,
                                  const float* __restrict__ b, int hc, int e, size_t total) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t t = i / (size_t) (hc * e);
        const int rem = (int) (i - t * (size_t) (hc * e));
        const int s = rem / e, d = rem - s * e;
        r[i] = hc_apply(r[i], h[(size_t) t * e + d], b[t * hc + s]);
    }
}

// --------------------------------------------------------------------- the fused decode path (one launch each)
//
// A Q8_0 block is one fp16 scale then 32 int8 codes, 34 bytes; value j of a block is q[j] * d.  That is the
// unit's own reader's arithmetic (qwen4_ple.cpp, ple_dequant_row / kPleQ8_0) and the engine's Q8_0 convention.
constexpr int kHcQ8BlockBytes = 34;
constexpr int kHcQ8BlockValues = 32;

/// One Q8_0 row's dot with `vec`, block b landing on lane b, b + lanes, ...  The block's codes are summed first
/// and then scaled, so the value is the block's own dot times its own scale.
__device__ inline float hc_q8_dot(const unsigned char* __restrict__ row, const float* __restrict__ vec, int n,
                                  int lane, int lanes) {
    float acc = 0.f;
    const int nb = n / kHcQ8BlockValues;
    for (int b = lane; b < nb; b += lanes) {
        const unsigned char* blk = row + (size_t) b * kHcQ8BlockBytes;
        const unsigned short s16 = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
        const float d = __half2float(__ushort_as_half(s16));
        const signed char* q = (const signed char*) (blk + 2);
        const float* v = vec + (size_t) b * kHcQ8BlockValues;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kHcQ8BlockValues; ++j) s += (float) q[j] * v[j];
        acc += s * d;
    }
    return acc;
}

/// One row of the whole read.  Phase A is hc_norm_kernel's arithmetic exactly (256 threads, the same thread
/// stride, the same pairwise tree), one stream after another, so xh is that kernel's result bit for bit.
__global__ void hc_read_fused_kernel(const float* __restrict__ resid, const float* __restrict__ gamma,
                                     const unsigned char* __restrict__ down_q8,
                                     const unsigned char* __restrict__ up_q8, float* __restrict__ xh,
                                     float* __restrict__ b, float* __restrict__ h0, int hc, int e,
                                     int lr_stored, float eps) {
    const int t = blockIdx.x;
    const int d = hc * e;
    const int lr = lr_stored - hc;
    extern __shared__ float smem[];
    float* xs = smem;                // hc*e floats: the normed streams, kept here so phases B and D stay local
    float* u = xs + d;               // lr_stored floats: the down projection, lr rank rows then hc inject rows
    float* lo = u + lr_stored;       // lr floats: the SiLU of the rank rows, the up GEMV's input
    __shared__ float red[256];       // one partial a thread; the launch is 256 threads, as hc_norm_kernel is

    const float* x = resid + (size_t) t * d;
    float* xout = xh + (size_t) t * d;

    for (int s = 0; s < hc; ++s) {
        const float* xs_in = x + (size_t) s * e;
        float* xs_out = xs + (size_t) s * e;
        float ss = 0.f;
        for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xs_in[i] * xs_in[i];
        red[threadIdx.x] = ss;
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
            __syncthreads();
        }
        const float inv = hc_rms_inv(red[0], e, eps);
        const float* g = gamma + (size_t) s * e;
        for (int i = threadIdx.x; i < e; i += blockDim.x) {
            const float v = xs_in[i] * inv * g[i];
            xs_out[i] = v;
            xout[(size_t) s * e + i] = v;
        }
        __syncthreads();
    }

    // Phase B: the down GEMV, lr_stored outputs, a warp a row, the row's blocks split across the warp's lanes.
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const size_t down_row = (size_t) (d / kHcQ8BlockValues) * kHcQ8BlockBytes;
    for (int k = warp; k < lr_stored; k += warps) {
        float s = hc_q8_dot(down_q8 + (size_t) k * down_row, xs, d, lane, 32);
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) u[k] = s;
    }
    __syncthreads();

    // Phase C: the epilogues, straight from the down vector, nothing written beside xh/b/h0.
    for (int k = threadIdx.x; k < lr; k += blockDim.x) lo[k] = hc_silu_scaled(u[k], hc);
    if (b != nullptr) {
        for (int s = threadIdx.x; s < hc; s += blockDim.x)
            b[(size_t) t * hc + s] = hc_inject_weight(u[lr + s], hc);
    }
    __syncthreads();

    // Phase D: the up GEMV folded into the gated mean.  One thread an output channel i, the hc stream rows
    // s*e+i in order, so the 8192-value gate is never materialised.
    const size_t up_row = (size_t) (lr / kHcQ8BlockValues) * kHcQ8BlockBytes;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) {
            const float gate = hc_q8_dot(up_q8 + (size_t) (s * e + i) * up_row, lo, lr, 0, 1);
            acc = hc_gate_mean_add(acc, gate, xs[(size_t) s * e + i], hc);
        }
        h0[(size_t) t * e + i] = acc;
    }
}

/// One (row, stream): r = hc_apply(r, h, b) in place, then the same grouped RMS into xh, in hc_norm_kernel's
/// order, so xh is that kernel's answer for the written r.
__global__ void hc_combine_norm_kernel(float* __restrict__ r, const float* __restrict__ h,
                                      const float* __restrict__ b, const float* __restrict__ gamma,
                                      float* __restrict__ xh, int hc, int e, float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    float* rs = r + (size_t) t * hc * e + (size_t) s * e;
    const float* hs = h + (size_t) t * e;
    __shared__ float red[256];
    const float bs = b != nullptr ? b[(size_t) t * hc + s] : 1.f;

    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float v = hc_apply(rs[i], hs[i], bs);
        rs[i] = v;
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    const float* g = gamma + (size_t) s * e;
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = rs[i] * inv * g[i];
}

// ---------------------------------------------------------- the decode fast path's Q8_1 emitters (one launch)
//
// native_quantize_q8_1_kernel (src/kernels/cuda/native_mmvq.cu) is one warp a 32-value block: the XOR-tree max
// and sum, d = amax / 127 kept finite, the codes roundf(x / d) clamped to +-127, the block's scale and sum as
// fp16 (q8_1_finite.hpp).  These helpers repeat it exactly, so the bytes are the ones the engine's lin() would
// have written, and the GEMV reads the same input either way.
__device__ __forceinline__ float hc_q8_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ signed char hc_q8_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (signed char) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ float hc_q8_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

__device__ __forceinline__ float hc_q8_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

/// One 32-block of `v` (lane already picked) to the Q8_1 block at `blk`, in native_quantize_q8_1_kernel's layout.
__device__ __forceinline__ void hc_q8_block(const float v, unsigned char* blk, int lane) {
    const float amax = hc_q8_warp_max(fabsf(v));
    const float sum = hc_q8_warp_sum(v);
    const float d = hc_q8_finite(amax / 127.0f);
    if (lane == 0) {
        const unsigned short dh = __half_as_ushort(__float2half(d));
        const unsigned short sh = __half_as_ushort(__float2half(hc_q8_finite(sum)));
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        blk[2] = (unsigned char) (sh & 0xFFu);
        blk[3] = (unsigned char) (sh >> 8);
    }
    ((signed char*) (blk + 4))[lane] = hc_q8_code(v, d, amax);
}

/// hc_norm_kernel's grouped RMS into xh, then the Q8_1 image of each (row, stream) slice.  e a whole 32-blocks.
__global__ void hc_norm_q8_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                  float* __restrict__ xh, unsigned char* __restrict__ xh_q8, int hc, int e,
                                  float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const float* xs = x + (size_t) t * hc * e + (size_t) s * e;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) ss += xs[i] * xs[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    const float* g = gamma + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = xs[i] * inv * g[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const int nb = e >> 5;
    unsigned char* qs = xh_q8 + (size_t) (t * hc + s) * (size_t) nb * kHcQ8_1Bytes;
    for (int b = warp; b < nb; b += warps)
        hc_q8_block(out[(size_t) b * 32 + lane], qs + (size_t) b * kHcQ8_1Bytes, lane);
}

/// hc_mean_kernel's gated mean, then the Q8_1 image of h0.  The grid is hc_mean's: one block a (row, 256-channel
/// group), so the per-channel sum and the stored h0 value are that kernel's bit for bit.  The image is the flat
/// rows*e layout native_quantize_q8_1 makes, read at this block's own group: 256 channels are eight whole 32-blocks,
/// and a warp writes one block with hc_q8_block, so each group quantizes independently of the others and in the
/// same block order.  e (and so each row's offset) must be a whole 32-blocks; the host refuses otherwise.
__global__ void hc_mean_q8_kernel(const float* __restrict__ gate, const float* __restrict__ xh,
                                  float* __restrict__ h0, unsigned char* __restrict__ h0_q8, int hc, int e,
                                  int per_row) {
    const int t = blockIdx.x / per_row;
    const int group = (int) (blockIdx.x - t * per_row);
    const int base = group * (int) blockDim.x;
    const int i = base + (int) threadIdx.x;
    if (i < e) {
        const float* g = gate + (size_t) t * hc * e;
        const float* x = xh + (size_t) t * hc * e;
        float acc = 0.f;
        for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], x[(size_t) s * e + i], hc);
        h0[(size_t) t * e + i] = acc;
    }
    __syncthreads();   // every h0 value of the group is written before any lane reads one back to quantize it
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    // This block owns one 256-channel group and quantizes only its own 32-blocks.  Reading past its group would
    // quantize channels another block has not written yet; the old width (e - base) did that at every group.
    int span = e - base;
    if (span > (int) blockDim.x) span = (int) blockDim.x;
    const int nb = span >> 5;
    unsigned char* q = h0_q8 + ((size_t) t * e + base) / 32 * kHcQ8_1Bytes;
    for (int b = warp; b < nb; b += warps)
        hc_q8_block(h0[(size_t) t * e + base + (size_t) b * 32 + lane], q + (size_t) b * kHcQ8_1Bytes, lane);
}

/// hc_pre_kernel's SiLU and inject epilogues, then the Q8_1 image of lo.  lr a whole 32-blocks, at most 256.
__global__ void hc_pre_q8_kernel(const float* __restrict__ u, float* __restrict__ lo, float* __restrict__ b,
                                 unsigned char* __restrict__ lo_q8, int hc, int lr, int stride) {
    const int t = blockIdx.x;
    const float* row = u + (size_t) t * stride;
    float* lr_row = lo + (size_t) t * lr;
    if (threadIdx.x < lr) lr_row[threadIdx.x] = hc_silu_scaled(row[threadIdx.x], hc);
    if (b && threadIdx.x < hc) b[(size_t) t * hc + threadIdx.x] = hc_inject_weight(row[lr + threadIdx.x], hc);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const int nb = lr >> 5;
    unsigned char* qs = lo_q8 + (size_t) t * (size_t) nb * kHcQ8_1Bytes;
    for (int blk_i = warp; blk_i < nb; blk_i += warps)
        hc_q8_block(lr_row[(size_t) blk_i * 32 + lane], qs + (size_t) blk_i * kHcQ8_1Bytes, lane);
}

/// hc_combine_norm_kernel's write-back and grouped RMS, then the Q8_1 image of xh.  One block a (row, stream), the
/// same 256-thread tree in the same order, so xh is hc_norm_kernel's answer for the written r bit for bit; the image
/// is native_quantize_q8_1's flat rows*(hc*e) layout, one warp a 32-block, so this is hc_norm_q8_kernel's bytes.
/// e a whole 32-blocks; the host refuses otherwise.
__global__ void hc_combine_norm_q8_kernel(float* __restrict__ r, const float* __restrict__ h,
                                         const float* __restrict__ b, const float* __restrict__ gamma,
                                         float* __restrict__ xh, unsigned char* __restrict__ xh_q8, int hc, int e,
                                         float eps) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    float* rs = r + (size_t) t * hc * e + (size_t) s * e;
    const float* hs = h + (size_t) t * e;
    __shared__ float red[256];
    const float bs = b != nullptr ? b[(size_t) t * hc + s] : 1.f;

    float ss = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float v = hc_apply(rs[i], hs[i], bs);
        rs[i] = v;
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
        __syncthreads();
    }
    const float inv = hc_rms_inv(red[0], e, eps);
    const float* g = gamma + (size_t) s * e;
    float* out = xh + (size_t) t * hc * e + (size_t) s * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) out[i] = rs[i] * inv * g[i];
    __syncthreads();   // the whole stream is in xh before a warp reads it back to quantize it
    const int lane = threadIdx.x & 31, warp = (int) (threadIdx.x >> 5), warps = (int) (blockDim.x >> 5);
    const int nb = e >> 5;
    unsigned char* qs = xh_q8 + ((size_t) t * hc + s) * (size_t) nb * kHcQ8_1Bytes;
    for (int blk_i = warp; blk_i < nb; blk_i += warps)
        hc_q8_block(out[(size_t) blk_i * 32 + lane], qs + (size_t) blk_i * kHcQ8_1Bytes, lane);
}

}  // namespace

void hc_norm(const float* x, const float* gamma, float* xh, int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid(hc, rows);
    hc_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, gamma, xh, hc, e, eps);
}

void hc_pre(const float* u, float* lo, float* b, int hc, int lr, int stride, int rows, void* stream) {
    if (rows <= 0) return;
    hc_pre_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(u, lo, b, hc, lr, stride);
}

void hc_mean(const float* gate, const float* xh, float* h0, int hc, int e, int rows, void* stream) {
    if (rows <= 0 || e <= 0) return;
    const int per_row = (e + 255) / 256;
    hc_mean_kernel<<<rows * per_row, 256, 0, (cudaStream_t) stream>>>(gate, xh, h0, hc, e, per_row);
}

void hc_combine(float* r, const float* h, const float* b, int hc, int e, int rows, void* stream) {
    const size_t total = (size_t) rows * hc * e;
    if (total == 0) return;
    const int grid = (int) std::min<size_t>(65535, (total + 255) / 256);
    hc_combine_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, h, b, hc, e, total);
}

void hc_read_fused(const float* resid, const float* gamma, const void* down_q8, const void* up_q8, float* xh,
                   float* b, float* h0, int hc, int e, int lr_stored, int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || lr_stored <= hc) return;
    const int d = hc * e, lr = lr_stored - hc;
    if (d % kHcQ8BlockValues != 0 || lr % kHcQ8BlockValues != 0) return;   // both rows must be whole Q8_0 blocks
    const size_t smem = (size_t) (d + lr_stored + lr) * sizeof(float);
    hc_read_fused_kernel<<<rows, 256, smem, (cudaStream_t) stream>>>(
        resid, gamma, (const unsigned char*) down_q8, (const unsigned char*) up_q8, xh, b, h0, hc, e, lr_stored,
        eps);
}

void hc_combine_norm(float* r, const float* h, const float* b, const float* gamma, float* xh, int hc, int e,
                     int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0) return;
    dim3 grid(hc, rows);
    hc_combine_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, h, b, gamma, xh, hc, e, eps);
}

bool hc_combine_norm_q8(float* r, const float* h, const float* b, const float* gamma, float* xh, void* xh_q8,
                        int hc, int e, int rows, float eps, void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || (e & 31) != 0 || xh_q8 == nullptr) return false;
    dim3 grid(hc, rows);
    hc_combine_norm_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        r, h, b, gamma, xh, (unsigned char*) xh_q8, hc, e, eps);
    return true;
}

void hc_mean_q8(const float* gate, const float* xh, float* h0, void* h0_q8, int hc, int e, int rows, void* stream) {
    if (rows <= 0 || e <= 0 || (e & 31) != 0 || h0_q8 == nullptr) return;
    const int per_row = (e + 255) / 256;
    hc_mean_q8_kernel<<<rows * per_row, 256, 0, (cudaStream_t) stream>>>(
        gate, xh, h0, (unsigned char*) h0_q8, hc, e, per_row);
}

bool hc_fast_enabled() {
    // Read once: the default is the six-launch read, STRATA_QWEN4_HC_FAST=0 keeps the eight-launch control.
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_HC_FAST");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool hc_norm_q8(const float* x, const float* gamma, float* xh, void* xh_q8, int hc, int e, int rows, float eps,
                void* stream) {
    if (rows <= 0 || hc <= 0 || e <= 0 || (e & 31) != 0 || xh_q8 == nullptr) return false;
    dim3 grid(hc, rows);
    hc_norm_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, gamma, xh, (unsigned char*) xh_q8, hc, e, eps);
    return true;
}

bool hc_pre_q8(const float* u, float* lo, float* b, void* lo_q8, int hc, int lr, int stride, int rows,
               void* stream) {
    if (rows <= 0 || hc <= 0 || lr <= 0 || lr > 256 || (lr & 31) != 0 || lo_q8 == nullptr) return false;
    hc_pre_q8_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(u, lo, b, (unsigned char*) lo_q8, hc, lr, stride);
    return true;
}

}  // namespace strata::poly::qwen4
