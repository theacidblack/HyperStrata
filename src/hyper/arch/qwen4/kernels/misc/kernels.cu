// src/hyper/arch/qwen4/kernels/kernels.cu - see the header.  The reference for every formula is llama.cpp's graph of the model and the
// ggml ops it builds.  Where a kernel takes several tokens, blockIdx.y is the token unless it says otherwise.
#include "kernels/misc/kernels.hpp"
#include "kernels/misc/fwht.hpp"
#include "platform/gpu_tier.hpp"
#include "experts/qwen4_row_table.hpp"
#include "kernels/misc/dp4a.hpp"
#ifdef HYPER_GDN_MMA_KERNELS
#include "kernels/gdn/gdn_mma.hpp"
#include "kernels/gdn/gdn_mma_policy.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace hyper {
namespace {

constexpr int WARP = 32;
// attn_score_kernel: a block's warps, a row and a group each; the values of a key a thread reads at a step; the
// queries a key's values are kept for; attn_score_reg_kernel's rows a warp
constexpr int SCORE_WARPS = 8, SCORE_VALUES = 4, SCORE_QUERIES = 4, SCORE_KEYS = 8;
// attend_batch(): the bytes of a chunk's results, which every block of rows reads and writes once more: in the
// card's L2 cache (32 MiB on the 4070 Laptop's AD106) that costs little, from its memory a lot
constexpr size_t kAttendResults = size_t(8) << 20;
// attn_value_kernel: a block's value dimensions, a sum's shares, a block's queries
constexpr int VALUE_DIMS = 32, VALUE_SHARES = 32, VALUE_QUERIES = 8;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

// One value per thread summed over the block.  blockDim.x is a multiple of 32, and `part` has a float a warp: 8
// where a block is 256 threads at most, 32 where it can be 1024.
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();   // part is free again
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float ldw(const float* w, size_t i) { return w[i]; }
__device__ __forceinline__ float ldw(const uint16_t* w, size_t i) { return __uint_as_float(uint32_t(w[i]) << 16); }

template<typename W>
__global__ void gemv_kernel(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                            int n_out, int rows_per_x) {
    __shared__ float part[32];
    const int o = blockIdx.x;
    const size_t tok = blockIdx.y;
    const W* wr = w + size_t(o) * n_in;
    const float* xr = x + (tok * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += ldw(wr, i) * xr[i];
    acc = block_sum(acc, part);
    if (threadIdx.x == 0) y[tok * n_out + o] = acc;
}

}  // namespace

// The threads of a block that sums over n values.  A thread reads its values one after the other, and a kernel
// this small takes as long as those reads in a row: four a thread at most, while a block has the threads.  With
// 256 threads for 4096 values, a recorded model's layer norms, small products and stream mixing were 2.7 of the 11
// ms a token its card worked before a layer's router had its scores.
int sum_threads(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

namespace {

template<typename W>
void gemv(const W* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    const int threads = n_in >= 128 ? sum_threads(n_in) : 32;
    gemv_kernel<W><<<dim3(n_out, rows), threads, 0, (cudaStream_t) stream>>>(w, x, y, n_in, n_out, rows_per_x);
}

// A prompt batch's product with a matrix of few rows (a gate a head, the indexer's weights).  cuBLAS cuts such a
// product into a few blocks that each walk all of n_in: 0.44 ms for 1,024 tokens of 2,048 values and 32 outputs on
// an RTX 5090, a quarter of what a recorded recurrent read took.  A block here has SMALL_TOK tokens
// and SMALL_OUT outputs, a warp a token and a lane an output, and takes the inputs SMALL_K values at a time.
constexpr int SMALL_TOK = 8, SMALL_OUT = 32, SMALL_K = 64;

__global__ void __launch_bounds__(SMALL_TOK * WARP)
gemm_small_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                  int rows) {
    constexpr int THREADS = SMALL_TOK * WARP, XS = SMALL_TOK * SMALL_K / THREADS, WS = SMALL_OUT * SMALL_K / THREADS;
    __shared__ float sx[SMALL_TOK][SMALL_K + 1], sw[SMALL_OUT][SMALL_K + 1];
    const int t0 = blockIdx.x * SMALL_TOK, o0 = blockIdx.y * SMALL_OUT;
    const int tt = threadIdx.x / WARP, oo = threadIdx.x % WARP;
    // the next step's inputs and weights, read while this one is worked on
    float xr[XS], wr[WS];
    const auto fetch = [&](int k0) {
        for (int j = 0; j < XS; ++j) {
            const int i = threadIdx.x + j * THREADS, t = t0 + i / SMALL_K, k = k0 + i % SMALL_K;
            xr[j] = t < rows && k < n_in ? x[size_t(t) * n_in + k] : 0.0f;
        }
        for (int j = 0; j < WS; ++j) {
            const int i = threadIdx.x + j * THREADS, o = o0 + i / SMALL_K, k = k0 + i % SMALL_K;
            wr[j] = o < n_out && k < n_in ? w[size_t(o) * n_in + k] : 0.0f;
        }
    };
    fetch(0);
    float acc = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += SMALL_K) {
        for (int j = 0; j < XS; ++j) {
            const int i = threadIdx.x + j * THREADS;
            sx[i / SMALL_K][i % SMALL_K] = xr[j];
        }
        for (int j = 0; j < WS; ++j) {
            const int i = threadIdx.x + j * THREADS;
            sw[i / SMALL_K][i % SMALL_K] = wr[j];
        }
        __syncthreads();
        if (k0 + SMALL_K < n_in) fetch(k0 + SMALL_K);
#pragma unroll 16
        for (int c = 0; c < SMALL_K; ++c) acc = fmaf(sx[tt][c], sw[oo][c], acc);
        __syncthreads();
    }
    const int t = t0 + tt, o = o0 + oo;
    if (t < rows && o < n_out) y[size_t(t) * n_out + o] = acc;
}

// gemm_small_kernel for more outputs (a router's 128 or 256): a block TILE_TOK tokens and TILE_OUT outputs, a thread
// 4 of each, so a value read from shared memory serves 4 products where it served one.  For 2,048 tokens of 2,048
// values and 256 outputs gemm_small_kernel took 0.34 ms on an RTX 5090, 241 ms of a 3.7 s prompt read of
// 29,816 tokens in.  Each output is still one fmaf after the other in the inputs' order: the same bits.
constexpr int TILE_TOK = 32, TILE_OUT = 64, TILE_K = 32;

__global__ void __launch_bounds__(TILE_TOK * TILE_OUT / 16)
gemm_tile_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                 int rows) {
    constexpr int THREADS = TILE_TOK * TILE_OUT / 16;
    // a step's inputs and weights by input, so a thread reads its 4 tokens' and 4 outputs' values as one float4
    __shared__ __align__(16) float sx[TILE_K][TILE_TOK + 4], sw[TILE_K][TILE_OUT + 4];
    const int t0 = blockIdx.x * TILE_TOK, o0 = blockIdx.y * TILE_OUT;
    const int to = 4 * (threadIdx.x / (TILE_OUT / 4)), oo = 4 * (threadIdx.x % (TILE_OUT / 4));
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += TILE_K) {
        for (int i = threadIdx.x; i < TILE_TOK * TILE_K; i += THREADS) {
            const int t = t0 + i / TILE_K, k = k0 + i % TILE_K;
            sx[i % TILE_K][i / TILE_K] = t < rows && k < n_in ? x[size_t(t) * n_in + k] : 0.0f;
        }
        for (int i = threadIdx.x; i < TILE_OUT * TILE_K; i += THREADS) {
            const int o = o0 + i / TILE_K, k = k0 + i % TILE_K;
            sw[i % TILE_K][i / TILE_K] = o < n_out && k < n_in ? w[size_t(o) * n_in + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int c = 0; c < TILE_K; ++c) {
            const float4 a = *reinterpret_cast<const float4*>(&sx[c][to]);
            const float4 b = *reinterpret_cast<const float4*>(&sw[c][oo]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + to + i, o = o0 + oo + j;
            if (t < rows && o < n_out) y[size_t(t) * n_out + o] = acc[i][j];
        }
}

// Where a row's Q8_1 blocks would keep a sum past the halves' range: a power of two to divide the row by, 1 for
// most.  The test is on runs of 16 (Q2_K's blocks keep sums of 16, the others of 32) against a quarter of 65504,
// so a block of 32 stays under half of it, and on the largest value, whose block delta is a half too.
__global__ void guard_half_sums_kernel(float* x, size_t ld, int width, float* __restrict__ factor) {
    __shared__ float part[8];
    float* row = x + size_t(blockIdx.x) * ld;
    float most = 0.0f;
    for (int g = threadIdx.x; g < width / 16; g += blockDim.x) {
        float s = 0.0f, big = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = row[g * 16 + j];
            s += v;
            big = fmaxf(big, fabsf(v));
        }
        most = fmaxf(most, fmaxf(2.0f * fabsf(s), big / 64.0f));
    }
    most = block_max(most, part);
    const int k = most > 32768.0f ? (int) ceilf(log2f(most / 32768.0f)) : 0;
    if (threadIdx.x == 0) factor[blockIdx.x] = ldexpf(1.0f, k);
    if (k == 0) return;
    for (int i = threadIdx.x; i < width; i += blockDim.x) row[i] = ldexpf(row[i], -k);
}

// Rows of y (row r at place[r] when place is given) times their factor, or divided by it.
__global__ void scale_rows_kernel(float* y, size_t ld, int width, const int32_t* __restrict__ place,
                                  const float* __restrict__ factor, bool divide) {
    const float f = factor[blockIdx.y];
    if (f == 1.0f) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float* row = y + size_t(place ? place[blockIdx.y] : blockIdx.y) * ld;
    row[i] = divide ? row[i] / f : row[i] * f;
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ w, float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ldw(w, i);
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* y, int n,
                                float eps, int y_stride) {
    __shared__ float part[32];
    const float* xr = x + size_t(blockIdx.x) * n;
    float* yr = y + size_t(blockIdx.x) * y_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
}

__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ b, float* y, int n, float eps) {
    __shared__ float part[8];
    const float* xr = x + size_t(blockIdx.x) * n;
    float* yr = y + size_t(blockIdx.x) * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, part) / float(n);
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float scale = 1.0f / sqrtf(block_sum(v, part) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
}

__global__ void store_f16_kernel(const float* __restrict__ x, half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(x[i]);
}

// Rows from the position the card holds when the launch runs.
__global__ void store_f16_at_kernel(const float* __restrict__ x, half* __restrict__ cache, int n, int rows,
                                    const long long* __restrict__ at, int ring) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    const long long row = ring > 0 ? (*at + i / n) % ring : *at + i / n;
    cache[size_t(row) * n + i % n] = __float2half(x[i]);
}

// Q8_0: d = amax/127 a 32-value block; codes = clamp(rint(x/d), -127, 127); scale stored fp16.
__global__ void store_q8_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                                half* __restrict__ scales, int n, int rows, int nb) {
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= nb * rows) return;
    const int row = gb / nb, blk = gb % nb;
    const float* xr = x + (size_t) row * n + blk * 32;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = amax / 127.0f;
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    scales[(size_t) row * nb + blk] = __float2half(d);
    int8_t* cr = codes + (size_t) row * n + blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float q = rintf(xr[j] * id);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        cr[j] = (int8_t) q;
    }
}

// Rows from the position the card holds when the launch runs.
__global__ void store_q8_at_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                                   half* __restrict__ scales, int n, int rows, int nb,
                                   const long long* __restrict__ at, int ring) {
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= nb * rows) return;
    const int trow = gb / nb, blk = gb % nb;
    const long long row = ring > 0 ? (*at + trow) % ring : *at + trow;
    const float* xr = x + (size_t) trow * n + blk * 32;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = amax / 127.0f;
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    scales[(size_t) row * nb + blk] = __float2half(d);
    int8_t* cr = codes + (size_t) row * n + blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float q = rintf(xr[j] * id);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        cr[j] = (int8_t) q;
    }
}

// Q4_0, transcribed from llama.cpp's quantize_row_q4_0_ref (ggml/src/ggml-quants.c:113-148): a 32-value
// block's scale is d = max / -8 where max is the value with the largest |v|, its sign kept, so d may be
// negative; each code is min(15, (int)(x / d + 8.5f)) with C truncation and no lower clamp.  Values j and
// j + 16 (j < 16) share byte j as the low and high nibbles.  Only the per-block math follows ggml: the
// split quants/scales planes are this engine's own, for the fused readers.  One thread a block.
__global__ void store_q4_kernel(const float* __restrict__ x, uint8_t* __restrict__ quants,
                                half* __restrict__ scales, int n, int rows, int nb) {
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= nb * rows) return;
    const int row = gb / nb, blk = gb % nb;
    const float* xr = x + (size_t) row * n + blk * 32;
    float amax = 0.0f;   // ggml-quants.c:121-122: the largest |v|, and the value that has it
    float max = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {   // ggml-quants.c:124-130: the signed extreme, not the absolute max
        const float v = xr[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            max = v;
        }
    }
    const float d = max / -8;   // ggml-quants.c:132: max keeps its sign, so d may be negative
    const float id = d ? 1.0f / d : 0.0f;   // ggml-quants.c:133
    scales[(size_t) row * nb + blk] = __float2half(d);   // ggml-quants.c:135: stored as is
    uint8_t* qr = quants + (size_t) row * (n / 2) + blk * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {   // ggml-quants.c:137-146: truncation, upper clamp only
        const float x0 = xr[j] * id;
        const float x1 = xr[j + 16] * id;
        const uint8_t xi0 = min(15, (int) (int8_t) (x0 + 8.5f));
        const uint8_t xi1 = min(15, (int) (int8_t) (x1 + 8.5f));
        qr[j] = xi0;
        qr[j] |= xi1 << 4;
    }
}

// Rows from the position the card holds when the launch runs.  The per-block math is quantize_row_q4_0_ref's
// (ggml/src/ggml-quants.c:113-148), as store_q4_kernel's: d = max / -8 with the signed extreme (d may be
// negative, stored as is), truncation with an upper clamp only, values j and j + 16 in byte j's nibbles.
__global__ void store_q4_at_kernel(const float* __restrict__ x, uint8_t* __restrict__ quants,
                                    half* __restrict__ scales, int n, int rows, int nb,
                                    const long long* __restrict__ at, int ring) {
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= nb * rows) return;
    const int trow = gb / nb, blk = gb % nb;
    const long long row = ring > 0 ? (*at + trow) % ring : *at + trow;
    const float* xr = x + (size_t) trow * n + blk * 32;
    float amax = 0.0f;   // ggml-quants.c:121-122: the largest |v|, and the value that has it
    float max = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {   // ggml-quants.c:124-130: the signed extreme, not the absolute max
        const float v = xr[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            max = v;
        }
    }
    const float d = max / -8;   // ggml-quants.c:132: max keeps its sign, so d may be negative
    const float id = d ? 1.0f / d : 0.0f;   // ggml-quants.c:133
    scales[(size_t) row * nb + blk] = __float2half(d);   // ggml-quants.c:135: stored as is
    uint8_t* qr = quants + (size_t) row * (n / 2) + blk * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {   // ggml-quants.c:137-146: truncation, upper clamp only
        const float x0 = xr[j] * id;
        const float x1 = xr[j + 16] * id;
        const uint8_t xi0 = min(15, (int) (int8_t) (x0 + 8.5f));
        const uint8_t xi1 = min(15, (int) (int8_t) (x1 + 8.5f));
        qr[j] = xi0;
        qr[j] |= xi1 << 4;
    }
}

__global__ void swiglu_clamp_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    out[i] = g / (1.0f + expf(-g)) * u;
}

__global__ void axpy_kernel(const float* __restrict__ x, float a, float* __restrict__ acc, int n, bool add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = add ? acc[i] + x[i] * a : x[i] * a;
}

__global__ void copy2_kernel(const uint32_t* __restrict__ x0, uint32_t* __restrict__ y0, int n0,
                             const uint32_t* __restrict__ x1, uint32_t* __restrict__ y1, int n1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0) y0[i] = x0[i];
    else if (i < n0 + n1) y1[i - n0] = x1[i - n0];
}

// The sums may be one and the same, so a thread adds its value of each vector in turn.
__global__ void add_scaled_kernel(ScaledRows rows, int count, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = 0; k < count; ++k) rows.acc[k][i] = rows.acc[k][i] + rows.x[k][i] * rows.w[k];
}

// a row's gate and up scales; 1 (exact) where there is none
__device__ __forceinline__ float2 row_scales(const ExpertScales& s, int row) {
    if (!s.gate && !s.up) return make_float2(1.0f, 1.0f);
    const int e = s.ids ? s.ids[row] : s.e[row];
    return make_float2(s.gate ? s.gate[e] : 1.0f, s.up ? s.up[e] : 1.0f);
}

__global__ void swiglu_clamp_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int n,
                                         float limit, ExpertScales s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = row_scales(s, blockIdx.y);
    const float g = fminf(row[i] * sc.x, limit);
    const float u = fminf(fmaxf(row[n + i] * sc.y, -limit), limit);
    out[size_t(blockIdx.y) * n + i] = g / (1.0f + expf(-g)) * u;
}

__global__ void expert_weights_kernel(float* __restrict__ w, const float* __restrict__ scale,
                                      const int32_t* __restrict__ ids, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) w[r] *= scale[ids[r]];
}

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

__global__ void geglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu(gate[i]) * up[i];
}

__global__ void geglu_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int n, ExpertScales s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = row_scales(s, blockIdx.y);
    out[size_t(blockIdx.y) * n + i] = gelu(row[i] * sc.x) * (row[n + i] * sc.y);
}

// A warp a token, a lane every 32nd expert.  The pick is the host's: the n_used largest of the probabilities plus
// the bias, the lower expert first among equals, one after the other.
constexpr int ROUTE_PER = 16;   // experts a lane: up to 512
// The kernel takes PER experts a lane, the fewest that hold the model's: a slot past them is a -inf that changes no
// pick and no sum, and walking all sixteen made a token's routing 3.5 us on an RTX 5090.
template<int PER>

__global__ void route_kernel(const float* __restrict__ logits, int n_expert, int n_used, int rows, int gate,
                             float in_scale, const float* __restrict__ bias, const float* __restrict__ escale,
                             bool norm, float w_scale, int32_t* __restrict__ ids, float* __restrict__ w) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
    if (row >= rows) return;
    const float* lg = logits + size_t(row) * n_expert;
    float p[PER], pick[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int e = lane + k * WARP;
        p[k] = e < n_expert ? lg[e] * in_scale : -INFINITY;
        mx = fmaxf(mx, p[k]);
    }
    if (gate == 0) {   // softmax
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o, WARP));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            p[k] = lane + k * WARP < n_expert ? expf(p[k] - mx) : 0.0f;
            sum += p[k];
        }
        const float inv = 1.0f / warp_sum(sum);
#pragma unroll
        for (int k = 0; k < PER; ++k) p[k] *= inv;
    } else if (gate == 3) {   // sigmoid_logit_add (Kolibri 1): the weights are the sigmoid of the scores, but the
                              // pick is on the scores and the bias, so it is taken before the scores turn to weights
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
            p[k] = e < n_expert ? 1.0f / (1.0f + expf(-p[k])) : -INFINITY;
        }
    } else {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float x = p[k];
            p[k] = gate == 1 ? 1.0f / (1.0f + expf(-x)) : sqrtf(x > 20.0f ? x : logf(1.0f + expf(x)));
        }
    }
    if (gate != 3) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
        }
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < n_used; ++j) {
        float best = -INFINITY;
        int at = n_expert;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            if (pick[k] > best) best = pick[k], at = lane + k * WARP;
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) {
            const float b = __shfl_xor_sync(0xffffffff, best, o, WARP);
            const int a = __shfl_xor_sync(0xffffffff, at, o, WARP);
            if (b > best || (b == best && a < at)) best = b, at = a;
        }
        float pw = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            if (lane + k * WARP == at) pw = p[k], pick[k] = -INFINITY;
        pw = __shfl_sync(0xffffffff, pw, at % WARP, WARP);
        sum += pw;
        if (lane == j) mine = pw, my_id = at;
    }
    if (lane >= n_used) return;
    float v = mine;
    if (norm) v /= fmaxf(sum, 6.103515625e-5f);   // the floor ggml's MoE graph puts under the gate sum
    if (escale) v *= escale[my_id];
    if (w_scale != 0.0f) v *= w_scale;
    ids[size_t(row) * n_used + lane] = my_id;
    w[size_t(row) * n_used + lane] = v;
}

__global__ void moe_sum_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ acc,
                               int n, int n_used) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t first = size_t(blockIdx.y) * n_used;
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) s += w[first + k] * x[(first + k) * n + i];
    acc[size_t(blockIdx.y) * n + i] += s;
}

__global__ void add_bias_kernel(const float* __restrict__ b, float* __restrict__ acc, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[size_t(blockIdx.y) * n + i] += b[i];
}

// One block per head and token.  The pairs of the rotation are i and i + n_rot / 2 for i below n_rot / 2.  With
// axes, a token has a position on each of three axes, and pair j turns by the one on axis (j % sections) % 3.
// With `at`, the first token's position is what the card holds there when the launch runs.
// The transform of one head that a whole block holds in shared memory, done by the block's first warp in registers:
// the head crosses shared once on the way in and once on the way out, and the butterfly turns inside the warp, so a
// W of 128 costs three barriers here instead of fourteen.  Only warp 0 may call it.
__device__ __forceinline__ void fwht_head_warp_shared(float* s, int width) {
    const int lane = (int) (threadIdx.x & 31);
    if (width == 64) {
        float v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) v[k] = s[lane + 32 * k];
        hyper::fwht_head_warp<2>(v, 64);
#pragma unroll
        for (int k = 0; k < 2; ++k) s[lane + 32 * k] = v[k];
    } else if (width == 128) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s[lane + 32 * k];
        hyper::fwht_head_warp<4>(v, 128);
#pragma unroll
        for (int k = 0; k < 4; ++k) s[lane + 32 * k] = v[k];
    } else {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = s[lane + 32 * k];
        hyper::fwht_head_warp<8>(v, 256);
#pragma unroll
        for (int k = 0; k < 8; ++k) s[lane + 32 * k] = v[k];
    }
}

__global__ void head_norm_rope_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                                      float* __restrict__ y, int dim, int heads, int n_rot, float theta_scale,
                                      const float* __restrict__ freq, long long pos, float eps,
                                      const int* __restrict__ axes, int sections,
                                      const long long* __restrict__ at, bool rotate) {
    __shared__ float part[8];
    __shared__ float head[256];   // one head, for the fused --kv-rotate transform
    const float* xr = x + size_t(blockIdx.x) * x_stride;
    float* yr = y + size_t(blockIdx.x) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
    const int tok = blockIdx.x / heads;
    const float own = float((at ? *at : pos) + tok);
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        if (i >= n_rot) {
            yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
            continue;
        }
        const int j = i < half ? i : i - half;
        const float p = axes ? float(axes[size_t(tok) * 3 + (j % sections) % 3]) : own;
        const float turn = p * powf(theta_scale, float(j));
        const float theta = freq ? turn / freq[j] : turn;
        const float x0 = w ? xr[j] * scale * w[j] : xr[j] * scale;
        const float x1 = w ? xr[j + half] * scale * w[j + half] : xr[j + half] * scale;
        yr[i] = i < half ? x0 * cosf(theta) - x1 * sinf(theta) : x0 * sinf(theta) + x1 * cosf(theta);
    }
    // --kv-rotate, fused: the head is normed and turned in this kernel already, so the rotation is one register pass
    // by the block's first warp instead of a second kernel reading and writing y again.
    if (rotate) {
        __syncthreads();
        if (threadIdx.x < dim) head[threadIdx.x] = yr[threadIdx.x];
        __syncthreads();
        if (threadIdx.x < 32) fwht_head_warp_shared(head, dim);
        __syncthreads();
        if (threadIdx.x < dim) yr[threadIdx.x] = head[threadIdx.x];
    }
}

// A launch's `last` as attn_rows() takes it: -2 is a whole call of one launch whose position is on the card (attend()),
// which ends at the launch's last token.  p0 is the launch's first token's position.
__device__ __forceinline__ long long attn_last(long long p0, int tokens, long long last) {
    return last == -2 ? p0 + tokens - 1 : last;
}

// The rows the token at position p attends: how many, and the first of them.  They end at its own row, or at row
// `last` when that is given: the tokens of the call then see each other.
__device__ __forceinline__ int attn_rows(long long p, int window, long long last, long long* lo) {
    *lo = window > 0 && p >= window ? p - window + 1 : 0;
    return int((last < 0 ? p : last) - *lo) + 1;
}

// The rows the `tokens` tokens from position p attend between them: how many, and the first of them.  A launch's
// scores lie in that order, so that its tokens read a row of the caches once between them.
__device__ __forceinline__ int attn_span(long long p, int tokens, int window, long long last, long long* lo) {
    long long lo_last;
    const int n = attn_rows(p + tokens - 1, window, last, &lo_last);
    attn_rows(p, window, last, lo);
    return int(lo_last - *lo) + n;
}

// The scores of the key k with N queries that lie one after the other from q, for the warp of attn_score_kernel.
// score: where the first of them has its score of the key's row; the others lie n_keys floats apart.
template <int N, bool Q8 = false, bool Q4 = false>
__device__ __forceinline__ void attn_scores(const float* __restrict__ q, const half* __restrict__ k,
                                            const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
                                            float* __restrict__ score, int n_keys, int dim, float scale,
                                            const uint8_t* __restrict__ quants = nullptr,
                                            const uint16_t* __restrict__ qscales = nullptr) {
    static_assert(!(Q8 && Q4), "a key is q8 or q4, never both");
    static_assert(SCORE_VALUES == 4, "a step is four halves of the key in one read and a float4 of a query");
    const int lane = threadIdx.x % WARP;
    const float* qi[N];
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        qi[i] = q + size_t(i) * dim;
        acc[i] = 0.0f;
    }
    for (int d = SCORE_VALUES * lane; d < dim; d += SCORE_VALUES * WARP) {
        float x[SCORE_VALUES];
        if constexpr (Q8) {
            // kcodes/kscales point at the row's (group's) first code and scale: a 32-value block holds one scale,
            // so the step's block is (SCORE_VALUES * lane) / 32, one scale per 8 lanes of the warp.
            const float sc = __half2float(__ushort_as_half(kscales[d / 32]));
#pragma unroll
            for (int j = 0; j < SCORE_VALUES; ++j) x[j] = (float) kcodes[d + j] * sc;
        } else if constexpr (Q4) {
            // quants/qscales point at the row's (group's) first byte and scale, the group starting on a block
            // (dim is a multiple of 32): value d + j is nibble ((d + j) & 31) < 16 ? low : high of byte
            // ((d + j) >> 5) * 16 + (((d + j) & 31) & 15), minus 8 times the block's scale.  The four values
            // share one block, as with q8: d is a multiple of 4, so (d + j) >> 5 is constant over the step.
            const int blk = d >> 5;
            const float sc = __half2float(__ushort_as_half(qscales[blk]));
            const uint8_t* qb = quants + size_t(blk) * 16;
#pragma unroll
            for (int j = 0; j < SCORE_VALUES; ++j) {
                const int p = (d + j) & 31, byte = qb[p & 15];
                x[j] = (float) ((p < 16 ? (byte & 0xF) : (byte >> 4)) - 8) * sc;
            }
        } else {
            const unsigned long long bits = *reinterpret_cast<const unsigned long long*>(k + d);
#pragma unroll
            for (int j = 0; j < SCORE_VALUES; ++j)
                x[j] = __half2float(__ushort_as_half((unsigned short) (bits >> 16 * j)));
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float4 y = *reinterpret_cast<const float4*>(qi[i] + d);
            acc[i] += y.x * x[0];
            acc[i] += y.y * x[1];
            acc[i] += y.z * x[2];
            acc[i] += y.w * x[3];
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        for (int off = WARP / 2; off > 0; off >>= 1) acc[i] += __shfl_down_sync(0xffffffffu, acc[i], off);
        if (lane == 0) score[size_t(i) * n_keys] = acc[i] * scale;
    }
}

// attn_scores() for n queries: N at a time, then what is left by halves of N.
template <int N, bool Q8 = false, bool Q4 = false>
__device__ __forceinline__ void attn_scores_by(int n, const float* __restrict__ q, const half* __restrict__ k,
                                               const int8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
                                               float* __restrict__ score, int n_keys, int dim, float scale,
                                               const uint8_t* __restrict__ quants = nullptr,
                                               const uint16_t* __restrict__ qscales = nullptr) {
    for (; n >= N; n -= N, q += size_t(N) * dim, score += size_t(N) * n_keys)
        attn_scores<N, Q8, Q4>(q, k, kcodes, kscales, score, n_keys, dim, scale, quants, qscales);
    if constexpr (N > 1) attn_scores_by<N / 2, Q8, Q4>(n, q, k, kcodes, kscales, score, n_keys, dim, scale, quants,
                                                      qscales);
}

// score[token][head][i] = scale * (q[token][head] . the key of the head's group in the i-th row of the launch's
// span).  A warp has a row and one of the row's groups of heads.  Its threads read the key side by side,
// SCORE_VALUES values each a step, so that a step reads one place of the cache, and the launch's tokens read it
// once between them: the cache of a long context is what the kernel waits for.  A thread sums its products with
// a query, for up to SCORE_QUERIES heads of a token at a time, and a query's 32 sums are added in pairs.  A
// token gets scores for the rows of the span it does not attend as well, which the softmax leaves out.
template <bool Q8 = false, bool Q4 = false>
__global__ void attn_score_kernel(const float* __restrict__ q, const half* __restrict__ kcache,
                                  float* __restrict__ score, int n_keys, int dim, int n_head, int kv_heads,
                                  long long pos, int first, int tokens, float scale, int window, int ring,
                                  long long last, const long long* __restrict__ at,
                                  const int8_t* __restrict__ kcodes = nullptr,
                                  const uint16_t* __restrict__ kscales = nullptr,
                                  const uint8_t* __restrict__ quants = nullptr,
                                  const uint16_t* __restrict__ qscales = nullptr) {
    static_assert(!(Q8 && Q4), "a key is q8 or q4, never both");
    const int unit = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;   // a row and a group
    const int key = unit / kv_heads, g = unit % kv_heads, per = n_head / kv_heads;
    last = attn_last((at ? *at : pos) + first, tokens, last);
    long long lo;
    if (key >= attn_span((at ? *at : pos) + first, tokens, window, last, &lo)) return;
    const long long row = ring > 0 ? (lo + key) % ring : lo + key;
    // the row's key of this group: the codes use the fp16 cache's index, the scales block a 32-value block
    const size_t base = (size_t(row) * kv_heads + g) * dim;
    const half* k = kcache + base;
    const int8_t* kc = kcodes + base;
    const uint16_t* ks = kscales + base / 32;
    // the q4 read: the packed bytes use the fp16 cache's index halved (base is a multiple of 32, so base / 2 is
    // a whole number of bytes), the scales block a 32-value block like the q8 ones
    const uint8_t* qq = quants + base / 2;
    const uint16_t* qs = qscales + base / 32;
    q += (size_t(first) * n_head + g * per) * dim;   // the group's heads of the launch's first token
    score += size_t(g) * per * n_keys + key;         // and their scores of the row
    for (int t = 0; t < tokens; ++t, q += size_t(n_head) * dim, score += size_t(n_head) * n_keys)
        attn_scores_by<SCORE_QUERIES, Q8, Q4>(per, q, k, kc, ks, score, n_keys, dim, scale, qq, qs);
}

// The sums of N scores a lane holds parts of, added over the warp in the tree attn_scores() adds one score in: at
// each of its steps a lane adds the part a lane `off` away has.  While a lane holds more than one score it keeps
// half of them and gives the other half away, so one exchange serves two scores; then the four lanes of a score
// finish it.  A sum is the other tree's to the bit, since a + b is b + a.  Returns the lane's score, `which` of the N.
template <int N, int FROM = WARP / 2>
__device__ __forceinline__ float scores_sum(float* v, int lane, int* which) {
    int idx = 0;
#pragma unroll
    for (int off = FROM, m = N; off > 0; off >>= 1) {
        if (m > 1) {
            const int half = m / 2;
            const bool upper = lane & off;
#pragma unroll
            for (int i = 0; i < half; ++i) {
                const float send = upper ? v[i] : v[i + half], keep = upper ? v[i + half] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
            }
            idx = 2 * idx + (upper ? 1 : 0);
            m = half;
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], off);
        }
    }
    *which = idx;
    return v[0];
}

// attn_score_kernel for heads of 128 * STEPS values, N of a group's heads at a time: the same products in the same
// order and the same sums, but a warp has SCORE_KEYS rows of a group, and a token's queries stay in its registers
// while it goes through them.  The other kernel read them again for every row, and passed every score's parts from lane to
// lane on its own: those reads and moves were what it waited for.
template <int N, int STEPS, bool Q8 = false, bool Q4 = false>
__global__ void __launch_bounds__(SCORE_WARPS * WARP)
attn_score_reg_kernel(const float* __restrict__ q, const half* __restrict__ kcache, float* __restrict__ score,
                      int n_keys, int n_head, int kv_heads, long long pos, int first, int tokens, float scale,
                      int window, int ring, long long last, const long long* __restrict__ at,
                      const int8_t* __restrict__ kcodes = nullptr, const uint16_t* __restrict__ kscales = nullptr,
                      const uint8_t* __restrict__ quants = nullptr,
                      const uint16_t* __restrict__ qscales = nullptr) {
    static_assert(!(Q8 && Q4), "a key is q8 or q4, never both");
    static_assert(SCORE_VALUES == 4, "a step is four halves of the key in one read and a float4 of a query");
    constexpr int dim = SCORE_VALUES * WARP * STEPS;
    const int unit = blockIdx.x * SCORE_WARPS + threadIdx.x / WARP;   // a group's block of rows
    const int g = unit % kv_heads, k0 = unit / kv_heads * SCORE_KEYS, lane = threadIdx.x % WARP;
    last = attn_last((at ? *at : pos) + first, tokens, last);
    long long lo;
    const int span = attn_span((at ? *at : pos) + first, tokens, window, last, &lo);
    if (k0 >= span) return;
    const int rows = min(SCORE_KEYS, span - k0), per = n_head / kv_heads;
    for (int th = 0; th < tokens * per; th += N) {   // N heads of a token
        const int t = th / per, h = g * per + th % per;
        const float* qt = q + ((size_t(first) + t) * n_head + h) * dim + SCORE_VALUES * lane;
        float4 y[N][STEPS];
#pragma unroll
        for (int i = 0; i < N; ++i)
#pragma unroll
            for (int s = 0; s < STEPS; ++s) y[i][s] = *reinterpret_cast<const float4*>(qt + i * dim + 128 * s);
        float* st = score + (size_t(t) * n_head + h) * n_keys + k0;
        long long row = ring > 0 ? (lo + k0) % ring : lo + k0;
        for (int r = 0; r < rows; ++r) {
            // the row's key of this group: the codes use the fp16 cache's index, the scales block a 32-value block
            const size_t base = (size_t(row) * kv_heads + g) * dim;
            const half* k = kcache + base + SCORE_VALUES * lane;
            float acc[N];
#pragma unroll
            for (int i = 0; i < N; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                float x[SCORE_VALUES];
                if constexpr (Q8) {
                    const int off = SCORE_VALUES * lane + 128 * s;
                    const float d = __half2float(__ushort_as_half(kscales[(base + off) / 32]));
#pragma unroll
                    for (int j = 0; j < SCORE_VALUES; ++j) x[j] = (float) kcodes[base + off + j] * d;
                } else if constexpr (Q4) {
                    // base is a multiple of 32, so (base + off) >> 5 is the value's block and the nibble math
                    // is attn_scores()' q4 branch with the group's base added
                    const int off = SCORE_VALUES * lane + 128 * s;
                    const size_t blk = (base + off) >> 5;
                    const float d = __half2float(__ushort_as_half(qscales[blk]));
                    const uint8_t* qb = quants + blk * 16;
#pragma unroll
                    for (int j = 0; j < SCORE_VALUES; ++j) {
                        const int p = (off + j) & 31, byte = qb[p & 15];
                        x[j] = (float) ((p < 16 ? (byte & 0xF) : (byte >> 4)) - 8) * d;
                    }
                } else {
                    const unsigned long long bits = *reinterpret_cast<const unsigned long long*>(k + 128 * s);
#pragma unroll
                    for (int j = 0; j < SCORE_VALUES; ++j)
                        x[j] = __half2float(__ushort_as_half((unsigned short) (bits >> 16 * j)));
                }
#pragma unroll
                for (int i = 0; i < N; ++i) {
                    acc[i] += y[i][s].x * x[0];
                    acc[i] += y[i][s].y * x[1];
                    acc[i] += y[i][s].z * x[2];
                    acc[i] += y[i][s].w * x[3];
                }
            }
            int which;
            const float sum = scores_sum<N>(acc, lane, &which);
            if ((lane & (WARP / N - 1)) == 0) st[size_t(which) * n_keys + r] = sum * scale;
            if (++row == ring) row = 0;
        }
    }
}

// Softmax in place over a head's scores of the rows its token attends; the other rows of the launch's span get
// zero, which adds nothing to the token's values.  One block per head and token.  With `wt` the weights go there
// instead, in the order attn_value_t_kernel reads them: for each of the span's rows, the VALUE_QUERIES queries of
// a block of the group's queries side by side (per: the group's heads).
__global__ void attn_softmax_kernel(float* score, int n_keys, long long pos, int first, int tokens, int window,
                                    long long last, const long long* __restrict__ at, float* __restrict__ wt,
                                    int per, const float* __restrict__ sinks) {
    __shared__ float part[8];
    const long long p = (at ? *at : pos) + first;
    last = attn_last(p, tokens, last);
    long long lo, lo0;
    const int span = attn_span(p, tokens, window, last, &lo0);
    const int n = attn_rows(p + blockIdx.y, window, last, &lo), own = int(lo - lo0);
    float* all = score + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * n_keys;
    float* row = all + own;   // the token's rows of the span
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, part);
    if (sinks) mx = fmaxf(mx, sinks[blockIdx.x]);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        row[j] = expf(row[j] - mx);
        sum += row[j];
    }
    sum = block_sum(sum, part);
    if (sinks) sum += expf(sinks[blockIdx.x] - mx);
    const float inv = 1.0f / sum;
    if (!wt) {
        for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] *= inv;
        for (int j = threadIdx.x; j < own; j += blockDim.x) all[j] = 0.0f;
        for (int j = own + n + threadIdx.x; j < span; j += blockDim.x) all[j] = 0.0f;
        return;
    }
    const int h = blockIdx.x, query = blockIdx.y * per + h % per;   // the query among its group's
    const int blocks = (tokens * per + VALUE_QUERIES - 1) / VALUE_QUERIES;
    float* o = wt + (size_t(h / per) * blocks + query / VALUE_QUERIES) * n_keys * VALUE_QUERIES + query % VALUE_QUERIES;
    for (int j = threadIdx.x; j < own; j += blockDim.x) o[size_t(j) * VALUE_QUERIES] = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) o[size_t(own + j) * VALUE_QUERIES] = row[j] * inv;
    for (int j = own + n + threadIdx.x; j < span; j += blockDim.x) o[size_t(j) * VALUE_QUERIES] = 0.0f;
}

// A thread's sums of attn_value_kernel for N queries: over its share of the span's rows from `row` of the cache
// on, of a row's value with each query's weight there.  w: the weights of the lane's query; the warp's first N
// lanes have the N queries between them.
template <int N, bool Q8, bool Q4 = false>
__device__ __forceinline__ void attn_values(const float* __restrict__ w, const half* __restrict__ v,
                                            const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                            size_t width, size_t width_sc, long long row, int ring, int span,
                                            float* sums, const uint8_t* __restrict__ quants = nullptr,
                                            const uint16_t* __restrict__ qscales = nullptr, int qpar = 0) {
    static_assert(!(Q8 && Q4), "a value is q8 or q4, never both");
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) acc[i] = 0.0f;
    v += size_t(row) * width;
    if constexpr (Q8) {
        codes += size_t(row) * width;
        scales += size_t(row) * width_sc;
    }
    if constexpr (Q4) {
        quants += size_t(row) * (width >> 1);
        qscales += size_t(row) * width_sc;
    }
    for (int j = threadIdx.x / VALUE_DIMS; j < span; j += VALUE_SHARES) {
        float x;
        if constexpr (Q8) x = (float) (*codes) * __half2float(__ushort_as_half(*scales));
        else if constexpr (Q4) {
            const uint8_t byte = *quants;
            x = (float) ((qpar ? (byte >> 4) : (byte & 0xF)) - 8) *
                __half2float(__ushort_as_half(*qscales));
        } else x = __half2float(*v);
        const float weight = w[j];
#pragma unroll
        for (int i = 0; i < N; ++i) acc[i] += __shfl_sync(0xffffffffu, weight, i) * x;
        v += VALUE_SHARES * width;
        if constexpr (Q8) {
            codes += VALUE_SHARES * width;
            scales += VALUE_SHARES * width_sc;
        }
        if constexpr (Q4) {
            quants += VALUE_SHARES * (width >> 1);
            qscales += VALUE_SHARES * width_sc;
        }
        row += VALUE_SHARES;
        if (ring > 0 && row >= ring) {
            row -= ring;
            v -= size_t(ring) * width;
            if constexpr (Q8) {
                codes -= size_t(ring) * width;
                scales -= size_t(ring) * width_sc;
            }
            if constexpr (Q4) {
                quants -= size_t(ring) * (width >> 1);
                qscales -= size_t(ring) * width_sc;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) sums[i] = acc[i];
}

// attn_values() for n queries, with N if no smaller power of two holds them.
template <int N, bool Q8, bool Q4 = false>
__device__ __forceinline__ void attn_values_for(int n, const float* __restrict__ w, const half* __restrict__ v,
                                                const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                                size_t width, size_t width_sc, long long row, int ring, int span,
                                                float* sums, const uint8_t* __restrict__ quants = nullptr,
                                                const uint16_t* __restrict__ qscales = nullptr, int qpar = 0) {
    if constexpr (N > 1)
        if (n <= N / 2)
            return attn_values_for<N / 2, Q8, Q4>(n, w, v, codes, scales, width, width_sc, row, ring, span, sums,
                                                 quants, qscales, qpar);
    attn_values<N, Q8, Q4>(w, v, codes, scales, width, width_sc, row, ring, span, sums, quants, qscales, qpar);
}

// out[token][head][d] = sum over the rows of score[token][head][row] * the value of the head's group in that
// row.  A block has a group of heads, VALUE_DIMS value dimensions (blockIdx.x) and up to VALUE_QUERIES of the
// group's queries (blockIdx.y): the group's heads of the launch's first token, then of its second, and so on.
// A thread has one of the dimensions and one of VALUE_SHARES shares of the span's rows, every VALUE_SHARES-th
// row from its own, so that many reads of the cache are on their way at a time.  It reads a row's value once
// for the block's queries; their weights of the row come in one read as well, a lane a query, and the warp
// passes them around.  A token's shares are counted from its own first row and added in their order, so that it
// comes out the same whatever tokens the launch has beside it.
template <bool Q8 = false, bool Q4 = false>
__global__ void attn_value_kernel(const float* __restrict__ score, const half* __restrict__ vcache,
                                  float* __restrict__ out, int n_keys, int dim, int n_head, int kv_heads,
                                  long long pos, int first, int tokens, int window, int ring, long long last,
                                  const long long* __restrict__ at, const int8_t* __restrict__ vcodes = nullptr,
                                  const uint16_t* __restrict__ vscales = nullptr,
                                  const uint8_t* __restrict__ vquants = nullptr,
                                  const uint16_t* __restrict__ vqscales = nullptr) {
    static_assert(!(Q8 && Q4), "a value is q8 or q4, never both");
    static_assert(VALUE_DIMS == WARP && VALUE_QUERIES <= WARP, "a warp is a share and reads a query's weight a lane");
    __shared__ float share[VALUE_QUERIES][VALUE_SHARES][VALUE_DIMS];
    const int per = n_head / kv_heads, dims = (dim + VALUE_DIMS - 1) / VALUE_DIMS;
    const int g = blockIdx.x / dims, q0 = blockIdx.y * VALUE_QUERIES;
    const int live = min(VALUE_QUERIES, tokens * per - q0);   // the block's queries
    const int lane = threadIdx.x % VALUE_DIMS, s = threadIdx.x / VALUE_DIMS;
    const int d = (blockIdx.x % dims) * VALUE_DIMS + lane;
    const long long p = (at ? *at : pos) + first;
    last = attn_last(p, tokens, last);
    long long lo;
    const int span = attn_span(p, tokens, window, last, &lo);
    // the lane's query, and for a lane past the head's last value a value to read all the same
    const int mine = q0 + min(lane % VALUE_QUERIES, live - 1);
    const int dd = min(d, dim - 1);   // a lane past the last value reads one all the same
    // the q4 read: ggml Q4_0 blocks (values j and j + 16 share byte j as low/high nibble), the scales
    // a 32-value block like q8's; g * dim is a multiple of 32, so the byte is (dd >> 5) * 16 + ((dd & 31) & 15)
    const int qpar = (dd & 31) >= 16;
    float sums[VALUE_QUERIES];
    attn_values_for<VALUE_QUERIES, Q8, Q4>(
        live, score + (size_t(mine / per) * n_head + g * per + mine % per) * n_keys,
        vcache + size_t(g) * dim + dd, vcodes + size_t(g) * dim + dd,
        vscales + size_t(g) * (dim / 32) + dd / 32, size_t(kv_heads) * dim, size_t(kv_heads) * (dim / 32),
        ring > 0 ? (lo + s) % ring : lo + s, ring, span, sums,
        vquants + size_t(g) * (dim / 2) + (dd >> 5) * 16 + ((dd & 31) & 15),
        vqscales + size_t(g) * (dim / 32) + dd / 32, qpar);
    for (int i = 0; i < live; ++i) {
        long long own;   // the first row of the query's token: the thread's rows are this share of the token's
        attn_rows(p + (q0 + i) / per, window, last, &own);
        share[i][(s + VALUE_SHARES - int((own - lo) % VALUE_SHARES)) % VALUE_SHARES][lane] = sums[i];
    }
    __syncthreads();
    if (s != 0 || d >= dim) return;
    for (int i = 0; i < live; ++i) {
        float sum = share[i][0][lane];
        for (int k = 1; k < VALUE_SHARES; ++k) sum += share[i][k][lane];
        const int query = q0 + i;
        out[((size_t(first) + query / per) * n_head + g * per + query % per) * dim + d] = sum;
    }
}

// attend() for a few tokens over the whole conversation, for heads of 64 values in groups of 4 or of 128
// in groups of 8: the keys in blocks of `split` (SPLIT_KEYS unless HYPER_Q4_SPLIT_KEYS says otherwise), a
// launch block each with a group and a token, which scores them (half a warp a row of 64 values, a warp one of 128),
// takes the softmax's exponentials of its block for each head (a warp a head) and their values; attn_join_kernel adds
// the blocks up.  For a token of these shapes the score, softmax and value kernels launch 16 to 32 blocks, each walking
// the whole conversation.  A block's rows are counted from the cache's first, so a token comes out the same whatever
// tokens the call has beside it.
constexpr int SPLIT_KEYS = 64;
// HYPER_Q4_SPLIT_KEYS: the keys a block takes, 16 to 128.  Unset, a block takes SPLIT_KEYS as it always has.  The
// array that holds a block's scores is sized for the largest the variable may ask for, so the setting moves only the
// block size and the number of blocks a launch has, and no kernel works out a different number.
constexpr int SPLIT_KEYS_MAX = 128;

// The keys a block takes: HYPER_Q4_SPLIT_KEYS clamped to 16..128, or SPLIT_KEYS when it is unset.
int split_keys() {
    static const int sk = [] {
        const char* e = std::getenv("HYPER_Q4_SPLIT_KEYS");
        if (!e || !*e) return SPLIT_KEYS;
        const int v = std::atoi(e), c = std::min(SPLIT_KEYS_MAX, std::max(16, v));
        std::fprintf(stderr, "hyper: HYPER_Q4_SPLIT_KEYS=%d: %d keys a block of the split attention\n", v, c);
        return c;
    }();
    return sk;
}

bool split_keys_given() {
    static const bool given = [] {
        const char* e = std::getenv("HYPER_Q4_SPLIT_KEYS");
        return e && *e;
    }();
    return given;
}

// Heads of 128 values in groups of 8 take more keys a block as the call grows.  Every block
// writes its rows of DIM + 2 floats and pays its own launch and both reductions, so a long call's blocks cost
// bandwidth and scheduling that the keys already spent; a short call keeps 64 so its launch still fills the card.
// 512 keys leaves 48 KiB of static shared a block, the most a block may take without opting in, and still puts
// over a thousand blocks in a 131072-row launch.
int split_keys_128(long long span) {
    if (span <= 16384) return SPLIT_KEYS;
    if (span <= 49152) return 128;
    if (span <= 98304) return 256;
    return 512;
}

template <int DIM, int G>
__global__ void __launch_bounds__(G * WARP)
attn_split_kernel(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                  float* __restrict__ part, int n_head, int kv_heads, long long pos, int first, int tokens, float scale,
                  int blocks, int split, const long long* __restrict__ at, const uint8_t* __restrict__ kq4 = nullptr,
                  const uint16_t* __restrict__ kq4s = nullptr, const uint8_t* __restrict__ vq4 = nullptr,
                  const uint16_t* __restrict__ vq4s = nullptr) {
    constexpr int ROW = DIM / SCORE_VALUES, ROWS = WARP / ROW, WARPS = G, VALS = DIM / WARP;
    constexpr int MAXKEYS = DIM == 128 ? 512 : SPLIT_KEYS_MAX;
    static_assert(ROW * ROWS == WARP && ROW % G == 0 && VALS % 2 == 0, "a row is half a warp or a warp, a warp a head");
    // A block's scores of a head and its values' sums are never live together, so a head of 128 values
    // keeps them in one buffer, its larger.  That is 32 KiB a block, one more block a multiprocessor.  The scores
    // are a row MAXKEYS + 1 wide there: eight lanes store eight heads of one key, and 512 floats a head would put
    // all eight in the same bank.  A head of 64 values keeps the two buffers side by side, as it always has.
    constexpr int ESTRIDE = DIM == 128 ? MAXKEYS + 1 : MAXKEYS;
    constexpr int E_FLOATS = G * ESTRIDE, S_FLOATS = WARPS * G * DIM;
    constexpr int SMEM_FLOATS = DIM == 128 ? (E_FLOATS > S_FLOATS ? E_FLOATS : S_FLOATS) : E_FLOATS + S_FLOATS;
    __shared__ float smem[SMEM_FLOATS];
    float(*const e)[ESTRIDE] = reinterpret_cast<float(*)[ESTRIDE]>(smem);
    float(*const sums)[G][DIM] = DIM == 128 ? reinterpret_cast<float(*)[G][DIM]>(smem)
                                            : reinterpret_cast<float(*)[G][DIM]>(smem + E_FLOATS);
    const int g = blockIdx.y, b = blockIdx.x, t = blockIdx.z, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const int side = lane / ROW, rl = lane % ROW;
    const long long p = (at ? *at : pos) + first;
    const int k0 = b * split, span = int(p) + tokens;   // the call's tokens attend rows [0, span)
    if (k0 >= span) return;
    const int nk = min(split, span - k0);
    const int own = int(p) + t + 1;   // the token attends rows [0, own)
    const float* qt = q + ((size_t(first) + t) * n_head + g * G) * DIM + SCORE_VALUES * rl;
    float4 y[G];
#pragma unroll
    for (int i = 0; i < G; ++i) y[i] = *reinterpret_cast<const float4*>(qt + i * DIM);
#pragma unroll 2
    for (int pair = w; ROWS * pair < nk; pair += WARPS) {   // every lane of the warp goes round alike
        const int r = ROWS * pair + side, key = k0 + r;
        float acc[G];
#pragma unroll
        for (int i = 0; i < G; ++i) acc[i] = 0.0f;
        if (r < nk && key < own) {
            float x[SCORE_VALUES];
            if (kq4) {
                // ggml Q4_0: values j and j + 16 share byte j as the low and high nibbles; a lane's SCORE_VALUES
                // values are that many bytes of one half of a 32-value block.  A lane of four reads its four
                // bytes as one word.
                const int off = SCORE_VALUES * rl;
                const uint8_t* kb =
                    kq4 + (size_t(key) * kv_heads + g) * (DIM / 2) + (off >> 5) * 16 + ((off & 31) & 15);
                const float sc = __half2float(
                    __ushort_as_half(kq4s[(size_t(key) * kv_heads + g) * (DIM / 32) + off / 32]));
                const bool hi = (off & 31) >= 16;
                if constexpr (SCORE_VALUES == 4) {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(kb);
#pragma unroll
                    for (int j = 0; j < SCORE_VALUES; ++j)
                        x[j] = (float((w >> (8 * j + (hi ? 4 : 0))) & 0xFu) - 8.f) * sc;
                } else {
#pragma unroll
                    for (int j = 0; j < SCORE_VALUES; ++j)
                        x[j] = (float(hi ? (kb[j] >> 4) : (kb[j] & 0xF)) - 8.f) * sc;
                }
            } else {
                const half* k = kcache + (size_t(key) * kv_heads + g) * DIM + SCORE_VALUES * rl;
                const unsigned long long bits = *reinterpret_cast<const unsigned long long*>(k);
#pragma unroll
                for (int j = 0; j < SCORE_VALUES; ++j)
                    x[j] = __half2float(__ushort_as_half((unsigned short) (bits >> 16 * j)));
            }
#pragma unroll
            for (int i = 0; i < G; ++i) {
                acc[i] += y[i].x * x[0];
                acc[i] += y[i].y * x[1];
                acc[i] += y[i].z * x[2];
                acc[i] += y[i].w * x[3];
            }
        }
        int which;
        const float sum = scores_sum<G, ROW / 2>(acc, lane, &which);
        if (r < nk && (rl & (ROW / G - 1)) == 0) e[which][r] = key < own ? sum * scale : -INFINITY;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = lane; j < nk; j += WARP) m = fmaxf(m, e[w][j]);
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.0f;
    for (int j = lane; j < nk; j += WARP) {
        const float x = m == -INFINITY ? 0.0f : expf(e[w][j] - m);   // a block the token sees none of: 0
        e[w][j] = x;
        l += x;
    }
    l = warp_sum(l);
    __syncthreads();
    // the values: warp w takes every WARPS-th row for all the heads, a lane VALS values of a row, so a row of the
    // cache is read once; then warp w adds the warps' sums of head w
    float o[G][VALS];
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
        for (int u = 0; u < VALS; ++u) o[i][u] = 0.0f;
    const half* v = vcache + (size_t(k0) * kv_heads + g) * DIM + VALS * lane;
    // a q4 value row's byte and scale of the lane's first value
    const int voff = VALS * lane;
    const int vbyte = (voff >> 5) * 16 + ((voff & 31) & 15);
    const int vblk = voff / 32;
    const bool vhi = (voff & 31) >= 16;
    for (int j = w; j < nk; j += WARPS) {
        float x[VALS];
        if (vq4) {
            // a lane's values are back-to-back nibbles of its own bytes: one read of all of them, not one of each pair
            const size_t rowq = size_t(k0 + j) * kv_heads + g;
            const float sc = __half2float(__ushort_as_half(vq4s[rowq * (DIM / 32) + vblk]));
            const uint8_t* pb = vq4 + rowq * (DIM / 2) + vbyte;
            if constexpr (VALS == 4) {
                const uint32_t four = *reinterpret_cast<const uint32_t*>(pb);   // vbyte is 4-aligned
#pragma unroll
                for (int u = 0; u < VALS; ++u)
                    x[u] = (float((four >> (8 * u + (vhi ? 4 : 0))) & 0xFu) - 8.f) * sc;
            } else {
                const uint16_t two = *reinterpret_cast<const uint16_t*>(pb);    // a head of 64: two values
#pragma unroll
                for (int u = 0; u < VALS; ++u)
                    x[u] = (float((two >> (8 * u + (vhi ? 4 : 0))) & 0xFu) - 8.f) * sc;
            }
        } else {
#pragma unroll
            for (int u = 0; u < VALS; u += 2) {
                const float2 v2 = __half22float2(*reinterpret_cast<const half2*>(v + size_t(j) * kv_heads * DIM + u));
                x[u] = v2.x;
                x[u + 1] = v2.y;
            }
        }
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const float wgt = e[i][j];
#pragma unroll
            for (int u = 0; u < VALS; ++u) o[i][u] += wgt * x[u];
        }
    }
    if constexpr (DIM == 128) __syncthreads();   // the scores are dead: the sums take their room
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
        for (int u = 0; u < VALS; ++u) sums[w][i][VALS * lane + u] = o[i][u];
    __syncthreads();
    float r[VALS];
#pragma unroll
    for (int u = 0; u < VALS; ++u) r[u] = 0.0f;
#pragma unroll
    for (int k = 0; k < WARPS; ++k)
#pragma unroll
        for (int u = 0; u < VALS; ++u) r[u] += sums[k][w][VALS * lane + u];
    float* out = part + ((size_t(t) * n_head + g * G + w) * blocks + b) * (DIM + 2);
#pragma unroll
    for (int u = 0; u < VALS; ++u) out[VALS * lane + u] = r[u];
    if (lane == 0) {
        out[DIM] = m;
        out[DIM + 1] = l;
    }
}

// The blocks of attn_split_kernel added up for a head of a token: each block's sums scaled to the largest score.  A
// warp takes every JOIN_WARPS-th block, a lane DIM / 32 values, and the warps' sums are added in their order; a block
// past the token's own rows has none it attends and is skipped, so the sums are the same whatever tokens the call
// has.  A head's sink, with `sinks`, takes its share of the weight as one more score that weighs no value.
constexpr int JOIN_WARPS = 16;

template <int DIM>
__global__ void __launch_bounds__(JOIN_WARPS * WARP)
attn_join_kernel(const float* __restrict__ part, float* __restrict__ out, int n_head, long long pos, int first,
                 int tokens, int blocks, int split, const long long* __restrict__ at, const float* __restrict__ sinks) {
    constexpr int VALS = DIM / WARP;
    __shared__ float top[JOIN_WARPS], sl[JOIN_WARPS], so[JOIN_WARPS][DIM];
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const long long p = (at ? *at : pos) + first;
    const int used = int((p + tokens + split - 1) / split);   // the blocks the split kernel wrote
    const float* pb = part + (size_t(t) * n_head + h) * blocks * (DIM + 2);
    float mx = -INFINITY;
    for (int b = threadIdx.x; b < used; b += JOIN_WARPS * WARP) mx = fmaxf(mx, pb[size_t(b) * (DIM + 2) + DIM]);
    mx = block_max(mx, top);
    if (sinks) mx = fmaxf(mx, sinks[h]);
    float l = 0.0f, o[VALS];
#pragma unroll
    for (int u = 0; u < VALS; ++u) o[u] = 0.0f;
#pragma unroll 4
    for (int b = w; b < used; b += JOIN_WARPS) {
        const float* x = pb + size_t(b) * (DIM + 2);
        if (x[DIM] == -INFINITY) continue;
        const float f = expf(x[DIM] - mx);
        l += f * x[DIM + 1];
#pragma unroll
        for (int u = 0; u < VALS; ++u) o[u] += f * x[VALS * lane + u];
    }
#pragma unroll
    for (int u = 0; u < VALS; ++u) so[w][VALS * lane + u] = o[u];
    if (lane == 0) sl[w] = l;
    __syncthreads();
    if (w != 0) return;
    float s[VALS], sum = 0.0f;
#pragma unroll
    for (int u = 0; u < VALS; ++u) s[u] = 0.0f;
    for (int k = 0; k < JOIN_WARPS; ++k) {
#pragma unroll
        for (int u = 0; u < VALS; ++u) s[u] += so[k][VALS * lane + u];
        sum += sl[k];
    }
    if (sinks) sum += expf(sinks[h] - mx);
    float* y = out + ((size_t(first) + t) * n_head + h) * DIM;
#pragma unroll
    for (int u = 0; u < VALS; ++u) y[VALS * lane + u] = s[u] / sum;
}

// attn_value_kernel with the weights as attn_softmax_kernel leaves them with `wt`: a row's queries side by side,
// so a warp reads a row's weights in two loads that every lane makes alike, where the other passes them from lane
// to lane, and so waited on the passing (Nsight Compute).  A block has TILES of the blocks of VALUE_QUERIES
// queries, which read the cache's values once between them.  The products go in the rows' order: the sums are
// the other kernel's to the bit.
template <int TILES, bool Q8 = false, bool Q4 = false>
__global__ void __launch_bounds__(VALUE_DIMS * VALUE_SHARES)
attn_value_t_kernel(const float* __restrict__ wt, const half* __restrict__ vcache, float* __restrict__ out, int n_keys,
                    int dim, int n_head, int kv_heads, long long pos, int first, int tokens, int window, int ring,
                    long long last, const long long* __restrict__ at,
                    const int8_t* __restrict__ vcodes = nullptr, const uint16_t* __restrict__ vscales = nullptr,
                    const uint8_t* __restrict__ vquants = nullptr, const uint16_t* __restrict__ vqscales = nullptr) {
    static_assert(!(Q8 && Q4), "a value is q8 or q4, never both");
    static_assert(VALUE_DIMS == WARP && VALUE_QUERIES == 8, "a warp is a share, and a row's weights are two float4");
    __shared__ float share[VALUE_QUERIES][VALUE_SHARES][VALUE_DIMS];
    const int per = n_head / kv_heads, dims = (dim + VALUE_DIMS - 1) / VALUE_DIMS;
    const int blocks = (tokens * per + VALUE_QUERIES - 1) / VALUE_QUERIES;   // the group's blocks of queries
    const int g = blockIdx.x / dims, b0 = blockIdx.y * TILES;
    const int lane = threadIdx.x % VALUE_DIMS, s = threadIdx.x / VALUE_DIMS;
    const int d = (blockIdx.x % dims) * VALUE_DIMS + lane;
    const long long p = (at ? *at : pos) + first;
    last = attn_last(p, tokens, last);
    long long lo;
    const int span = attn_span(p, tokens, window, last, &lo);
    const size_t width = size_t(kv_heads) * dim;
    const int dd = min(d, dim - 1);   // a lane past the last value reads one all the same
    const half* v = vcache + size_t(g) * dim + dd;
    // the q8 read: the codes use the fp16 cache's index, the scales a 32-value block (width / 32, one a row's block)
    const int8_t* vc = vcodes + size_t(g) * dim + dd;
    const uint16_t* vs = vscales + size_t(g) * (dim / 32) + dd / 32;
    // the q4 read: ggml Q4_0 blocks (values j and j + 16 share byte j as low/high nibble), the scales the same
    // blocks as q8's; g * dim is a multiple of 32, so the byte is (dd >> 5) * 16 + ((dd & 31) & 15)
    const uint8_t* vq = vquants + size_t(g) * (dim / 2) + (dd >> 5) * 16 + ((dd & 31) & 15);
    const uint16_t* vqs = vqscales + size_t(g) * (dim / 32) + dd / 32;
    const int qpar = (dd & 31) >= 16;
    const float* w[TILES];   // a tile past the group's last reads the block's first again, for nothing
#pragma unroll
    for (int t = 0; t < TILES; ++t)
        w[t] = wt + (size_t(g) * blocks + (b0 + t < blocks ? b0 + t : b0)) * n_keys * VALUE_QUERIES;
    float acc[TILES][VALUE_QUERIES];
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
        for (int i = 0; i < VALUE_QUERIES; ++i) acc[t][i] = 0.0f;
    long long row = ring > 0 ? (lo + s) % ring : lo + s;
    for (int j = s; j < span; j += VALUE_SHARES) {
        float x;
        if constexpr (Q8)
            x = (float) vc[size_t(row) * width] * __half2float(__ushort_as_half(vs[size_t(row) * (width / 32)]));
        else if constexpr (Q4) {
            const uint8_t byte = vq[size_t(row) * (width >> 1)];
            x = (float) ((qpar ? (byte >> 4) : (byte & 0xF)) - 8) *
                __half2float(__ushort_as_half(vqs[size_t(row) * (width >> 5)]));
        } else
            x = __half2float(v[size_t(row) * width]);
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
            const float4 a = *reinterpret_cast<const float4*>(w[t] + size_t(j) * VALUE_QUERIES);
            const float4 b = *reinterpret_cast<const float4*>(w[t] + size_t(j) * VALUE_QUERIES + 4);
            acc[t][0] += a.x * x;
            acc[t][1] += a.y * x;
            acc[t][2] += a.z * x;
            acc[t][3] += a.w * x;
            acc[t][4] += b.x * x;
            acc[t][5] += b.y * x;
            acc[t][6] += b.z * x;
            acc[t][7] += b.w * x;
        }
        row += VALUE_SHARES;
        if (ring > 0 && row >= ring) row -= ring;
    }
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
        const int q0 = (b0 + t) * VALUE_QUERIES, live = min(VALUE_QUERIES, tokens * per - q0);
        if (live <= 0) break;
        if (t > 0) __syncthreads();   // the tile before has its sums out of share
        for (int i = 0; i < live; ++i) {
            long long own;   // the first row of the query's token: the thread's rows are this share of the token's
            attn_rows(p + (q0 + i) / per, window, last, &own);
            share[i][(s + VALUE_SHARES - int((own - lo) % VALUE_SHARES)) % VALUE_SHARES][lane] = acc[t][i];
        }
        __syncthreads();
        if (s == 0 && d < dim)
            for (int i = 0; i < live; ++i) {
                float sum = share[i][0][lane];
                for (int k = 1; k < VALUE_SHARES; ++k) sum += share[i][k][lane];
                const int query = q0 + i;
                out[((size_t(first) + query / per) * n_head + g * per + query % per) * dim + d] = sum;
            }
    }
}

// A chunk's queries and its results lie in two orders: the engine's (token, head) and the one a product per
// group of heads takes (group, token, head of the group).  This is where the engine's `row` lies in the second.
__device__ __forceinline__ size_t attn_by_group(int row, int n_head, int kv_heads, int tokens) {
    const int per = n_head / kv_heads, t = row / n_head, h = row % n_head;
    return (size_t(h / per) * tokens + t) * per + h % per;
}

// The queries to the order of the groups, as the halves the products take.  blockIdx.y is the token and the head.
__global__ void attn_group_kernel(const float* __restrict__ src, half* __restrict__ dst, int dim, int n_head,
                                  int kv_heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float x = src[size_t(blockIdx.y) * dim + i];
    dst[attn_by_group(blockIdx.y, n_head, kv_heads, tokens) * dim + i] = __float2half(x);
}

// The results back to the engine's order.
__global__ void attn_ungroup_kernel(const float* __restrict__ src, float* __restrict__ dst, int dim, int n_head,
                                    int kv_heads, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    dst[size_t(blockIdx.y) * dim + i] = src[attn_by_group(blockIdx.y, n_head, kv_heads, tokens) * dim + i];
}

// A softmax over a chunk's rows a block of rows at a time, for scores in the order of the groups: blockIdx.x
// counts (group, token, head of the group), and the block's rows start at row0 of the sequence.  A score's weight
// is its exp against the largest its token and head have had (top), zero for a row the token does not attend, as
// the half the values' product takes.  sum is the sum of the weights against that top, and shrink what the
// weights of the blocks before are worth against it.  With `fresh` there was no block before.
__global__ void attn_softmax_block_kernel(const float* __restrict__ score, half* __restrict__ weight, int n_keys,
                                          long long row0, long long pos, int first, int window, int tokens, int per,
                                          long long last, float* top, float* sum, float* shrink, bool fresh) {
    __shared__ float part[8];
    const int tok = first + (blockIdx.x % (tokens * per)) / per;
    long long lo;
    const int n = attn_rows(pos + tok, window, last, &lo);
    const long long end = lo + n;   // the token attends the sequence's rows from lo to before end
    const int j0 = lo > row0 ? int(lo - row0) : 0, j1 = end - row0 < n_keys ? int(end - row0) : n_keys;
    const float* row = score + size_t(blockIdx.x) * n_keys;
    half* w = weight + size_t(blockIdx.x) * n_keys;
    float mx = -INFINITY;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, part);
    const float before = fresh ? -INFINITY : top[blockIdx.x], now = fmaxf(before, mx);
    float s = 0.0f;
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) {
        w[j] = __float2half(j >= j0 && j < j1 ? expf(row[j] - now) : 0.0f);
        s += __half2float(w[j]);   // the sum is of the weights as the values get them
    }
    s = block_sum(s, part);
    if (threadIdx.x != 0) return;
    const float f = mx == -INFINITY ? 1.0f : expf(before - now);   // none of the block's rows: nothing changes
    top[blockIdx.x] = now;
    sum[blockIdx.x] = (fresh ? 0.0f : sum[blockIdx.x] * f) + s;
    shrink[blockIdx.x] = f;
}

// A head's sink in a token's softmax sum, against the top its rows reached: a logit with no value of its own, which
// only takes weight from the rows.  b counts as attn_softmax_block_kernel's blocks do, a group's columns together.
__global__ void attn_sink_sum_kernel(float* sum, const float* __restrict__ top, const float* __restrict__ sinks,
                                     int n, int per, int cols) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    sum[b] += expf(sinks[(b / cols) * per + b % per] - top[b]);
}

// A chunk's results in the order of the groups, `dim` values a token and head: times its factor, or divided by it.
__global__ void attn_scale_kernel(float* out, const float* __restrict__ factor, int dim, bool divide) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float f = factor[blockIdx.y];
    // a row whose largest score this block of keys did not raise is times 1: it is not read or written
    if (!divide && f == 1.0f) return;
    out[size_t(blockIdx.y) * dim + i] *= divide ? 1.0f / f : f;
}

// attend_batch(): the bytes of a chunk's results, which every block of rows reads and writes once more: in the

// The tensor cores' m16n8k16 step and ldmatrix need Turing; AMD builds have neither, and the host keeps the cuBLAS
// products there (tensor_cores()).  Turing runs the step as two of k = 8 on the same registers.
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750)
#define HYPER_MMA_KERNELS 0
#else
#define HYPER_MMA_KERNELS 1
#endif

#if HYPER_MMA_KERNELS
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 16 bytes from global to shared memory, or zeros where `whole` is false; asynchronous from Ampere on (cp.async: a
// thread's copies are a group from flash_commit() on, waited for by flash_wait()), a plain load and store on Turing.
__device__ __forceinline__ void flash_copy(half* dst, const half* src, bool whole) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) = whole ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void flash_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// Wait until at most `ahead` of the thread's groups are still on their way.
template <int ahead> __device__ __forceinline__ void flash_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
#endif
}
#endif

// attend_batch() for heads of 64 values in groups of 4, the way FlashAttention-2 goes: a launch block takes
// FLASH_TOKENS tokens of a group, 64 rows of queries with a token's 4 heads side by side, a warp 16 of them, and walks
// the keys FLASH_KEYS at a time on the tensor cores, keeping each row's softmax as it goes, so no score leaves the
// registers.  The queries and the weights are rounded to halves and the products sum floats, as with the cuBLAS
// products.  Fragment layouts are PTX's for mma.m16n8k16: a thread holds rows gid and gid + 8, columns 2 tig and
// 2 tig + 1 of each block of 8.  The next block of keys and values is copied in while one is worked on, two buffers
// in turn.
constexpr int FLASH_TOKENS = 16;
__global__ void __launch_bounds__(4 * WARP)
attn_flash64_kernel(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                    float* __restrict__ out, int rows, int n_head, int kv_heads, long long pos, float scale_log2) {
#if HYPER_MMA_KERNELS
    // FLASH_ROW: a cache row in shared memory, in halves; 16-byte aligned, and ldmatrix's eight rows on different
    // banks.
    constexpr int DIM = 64, G = 4, FLASH_KEYS = 64, FLASH_ROW = 64 + 8;
    __shared__ __align__(16) half ks[2][FLASH_KEYS][FLASH_ROW], vs[2][FLASH_KEYS][FLASH_ROW];
    const int g = blockIdx.y, t0 = blockIdx.x * FLASH_TOKENS, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const int gid = lane / 4, tig = lane % 4;
    int tok[2], head[2];   // the thread's rows gid and gid + 8 of the warp's
    for (int i = 0; i < 2; ++i) {
        const int r = w * 16 + gid + 8 * i;
        tok[i] = t0 + r / G;
        head[i] = g * G + r % G;
    }
    uint32_t qa[4][4];   // a block of 16 values a step, in log2 units
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok[i]) * n_head + head[i]) * DIM + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
    float o[8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    const int n_keys = int(pos) + min(t0 + FLASH_TOKENS, rows);   // the block's last token attends rows [0, n_keys)
    const auto fetch = [&](int buf, int k0) {
        for (int i = threadIdx.x; i < FLASH_KEYS * DIM / 8; i += 4 * WARP) {
            const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
            const bool whole = k0 + r < n_keys;
            const size_t at = whole ? (size_t(k0 + r) * kv_heads + g) * DIM + c : 0;
            flash_copy(&ks[buf][r][c], kcache + at, whole);
            flash_copy(&vs[buf][r][c], vcache + at, whole);
        }
        flash_commit();
    };
    fetch(0, 0);
    for (int k0 = 0, buf = 0; k0 < n_keys; k0 += FLASH_KEYS, buf ^= 1) {
        __syncthreads();   // the buffer the last block was worked on in is free
        if (k0 + FLASH_KEYS < n_keys) {
            fetch(buf ^ 1, k0 + FLASH_KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        float s[8][4];
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 4; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ldmatrix_x4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        for (int i = 0; i < 2; ++i) {
            const int own = int(pos) + tok[i];   // the row's token attends rows [0, own]
            float mx = -INFINITY;
            for (int n = 0; n < 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    if (k0 + 8 * n + 2 * tig + j % 2 > own) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f;
            for (int n = 0; n < 8; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
            }
        }
        for (int k = 0; k < 4; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ldmatrix_x4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= rows) continue;
        float* y = out + (size_t(tok[i]) * n_head + head[i]) * DIM + 2 * tig;
        for (int n = 0; n < 8; ++n)
            *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] / l[i], o[n][2 * i + 1] / l[i]);
    }
#else
    (void) q, (void) kcache, (void) vcache, (void) out, (void) rows, (void) n_head, (void) kv_heads, (void) pos,
        (void) scale_log2;   // a card without the tensor cores' steps never launches it (tensor_cores())
#endif
}

// The eight values a batch's line of eight reads from a q4_0 cache row, dequantized exactly as dequant_q4_kernel()
// dequantizes a row into the fp16 workspace: (nibble - 8) * __half2float(scale), the low nibble of byte (col & 15)
// for a column in the block's first 16 values and the high one for the second (Kvq4's layout).  `row` is a whole KV
// row of `width` values and `col` a multiple of 8, so eight bytes and one scale cover the line.
__device__ __forceinline__ uint4 q4_line(const uint8_t* __restrict__ quants, const uint16_t* __restrict__ scales,
                                         size_t row, int col, int width) {
    const int blk = col >> 5, p = col & 31;
    const unsigned long long b = *reinterpret_cast<const unsigned long long*>(
        quants + row * (size_t) (width >> 1) + (size_t) blk * 16 + (p & 15));
    const float d = __half2float(__ushort_as_half(scales[row * (size_t) (width >> 5) + blk]));
    const int sh = p < 16 ? 0 : 4;   // a block's two halves of 16 values differ only in their nibble
    uint32_t r[4];
    for (int j = 0; j < 4; ++j) {
        const int a = (int) ((b >> (8 * (2 * j) + sh)) & 0xF), c = (int) ((b >> (8 * (2 * j + 1) + sh)) & 0xF);
        const __half2 h = __floats2half2_rn((float) (a - 8) * d, (float) (c - 8) * d);
        r[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}

// The q8_0 line, as dequant_q8_kernel(): (float) code * __half2float(scale), 32 codes to a block.
__device__ __forceinline__ uint4 q8_line(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                         size_t row, int col, int width) {
    const unsigned long long b =
        *reinterpret_cast<const unsigned long long*>(codes + row * (size_t) width + col);
    const float d = __half2float(__ushort_as_half(scales[row * (size_t) (width >> 5) + (col >> 5)]));
    uint32_t r[4];
    for (int j = 0; j < 4; ++j) {
        const int a = (int8_t) (b >> (8 * (2 * j))), c = (int8_t) (b >> (8 * (2 * j + 1)));
        const __half2 h = __floats2half2_rn((float) a * d, (float) c * d);
        r[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}

// attend_batch() for heads of 128 values in groups of 8, the way attn_flash64_kernel goes, with a window
// over a ring of rows and a sink a head: a launch block takes FLASH128_TOKENS tokens of a group, 64 rows of queries
// with a token's 8 heads side by side, a warp two tokens, and walks the keys KEYS at a time.  The walk starts at a
// multiple of KEYS, so a token's keys go in the same blocks whatever tokens the call has beside it: a block it
// attends none of changes none of its sums.  KEYS is 64, 32 or 16: the two buffers of keys and values take
// 4 * KEYS * FLASH128_ROW bytes, 68 KiB at 64, past the 48 a block has without asking (attend_batch() asks), and
// 34 KiB at 32, two blocks to a multiprocessor where the card's carveout allows it.
// QFMT names what the caches hold: 0 the fp16 halves where they lie, 1 a q4_0 row, 2 a q8_0 row.  A quantized row is
// dequantized in registers into the same shared buffers by the same arithmetic the dequant + cuBLAS path used
// (dequant_q4_kernel() / dequant_q8_kernel()), so only the read of a row changes: the blocks, window, ring, sink and
// mask below are one code for every format.
constexpr int FLASH128_TOKENS = 8, FLASH128_ROW = 128 + 8;
constexpr int FLASH128_KEYS_MAX = 64;
constexpr int flash128_smem(int keys) { return 2 * 2 * keys * FLASH128_ROW * int(sizeof(half)); }
constexpr int FLASH128_SMEM = flash128_smem(FLASH128_KEYS_MAX);

template <int QFMT, int KEYS>
__global__ void __launch_bounds__(4 * WARP)
attn_flash128_kernel(const float* __restrict__ q, const half* __restrict__ kcache, const half* __restrict__ vcache,
                     const uint8_t* __restrict__ kcodes, const uint16_t* __restrict__ kscales,
                     const uint8_t* __restrict__ vcodes, const uint16_t* __restrict__ vscales, float* __restrict__ out,
                     int rows, int n_head, int kv_heads, long long pos, float scale_log2, int window, int ring,
                     const float* __restrict__ sinks) {
#if HYPER_MMA_KERNELS
    constexpr int DIM = 128, G = 8, ROW = FLASH128_ROW;
    extern __shared__ __align__(16) half flash_sm[];
    half(*ks)[KEYS][ROW] = reinterpret_cast<half(*)[KEYS][ROW]>(flash_sm);
    half(*vs)[KEYS][ROW] = reinterpret_cast<half(*)[KEYS][ROW]>(flash_sm + 2 * KEYS * ROW);
    const int g = blockIdx.y, t0 = blockIdx.x * FLASH128_TOKENS, lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
    const int gid = lane / 4, tig = lane % 4, head = g * G + gid;
    const int tok[2] = {t0 + 2 * w, t0 + 2 * w + 1};   // the thread's rows gid and gid + 8: a head of two tokens
    uint32_t qa[8][4];   // a block of 16 values a step, in log2 units
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 2; ++i)
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < rows)
                    x = *reinterpret_cast<const float2*>(q + (size_t(tok[i]) * n_head + head) * DIM + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = half2_bits(x.x * scale_log2, x.y * scale_log2);
            }
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = pos + min(t0 + FLASH128_TOKENS, rows);
    const long long lo = window > 0 ? max(0LL, pos + t0 - window + 1) : 0;
    const auto fetch = [&](int buf, long long k0) {
        if constexpr (QFMT == 0) {
            for (int i = threadIdx.x; i < KEYS * DIM / 8; i += 4 * WARP) {
                const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
                const long long key = k0 + r;
                const bool whole = key >= lo && key < hi;   // the others are zeros, which no weight reads
                const size_t at = whole ? (size_t(ring > 0 ? key % ring : key) * kv_heads + g) * DIM + c : 0;
                flash_copy(&ks[buf][r][c], kcache + at, whole);
                flash_copy(&vs[buf][r][c], vcache + at, whole);
            }
        } else {
            // A quantized row keeps its own layout, so it is read and dequantized in registers and stored as the
            // halves the products read: no cp.async.  The row and the column are the fp16 path's `at`, so a value
            // that path reads is the one read here, and a row the walk excludes is zeros here too.
            const int width = kv_heads * DIM;   // a cache row's values, which a quantized row's blocks cover
            for (int i = threadIdx.x; i < KEYS * DIM / 8; i += 4 * WARP) {
                const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
                const long long key = k0 + r;
                const bool whole = key >= lo && key < hi;
                const size_t row = (size_t) (ring > 0 ? key % ring : key);
                const int col = g * DIM + c;
                const uint4 zero = make_uint4(0, 0, 0, 0);
                if constexpr (QFMT == 1) {
                    *reinterpret_cast<uint4*>(&ks[buf][r][c]) =
                        whole ? q4_line(kcodes, kscales, row, col, width) : zero;
                    *reinterpret_cast<uint4*>(&vs[buf][r][c]) =
                        whole ? q4_line(vcodes, vscales, row, col, width) : zero;
                } else {
                    *reinterpret_cast<uint4*>(&ks[buf][r][c]) =
                        whole ? q8_line(kcodes, kscales, row, col, width) : zero;
                    *reinterpret_cast<uint4*>(&vs[buf][r][c]) =
                        whole ? q8_line(vcodes, vscales, row, col, width) : zero;
                }
            }
        }
        flash_commit();
    };
    const long long first = lo / KEYS * KEYS;
    fetch(0, first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += KEYS, buf ^= 1) {
        __syncthreads();   // the buffer the last block was worked on in is free
        if (k0 + KEYS < hi) {
            fetch(buf ^ 1, k0 + KEYS);
            flash_wait<1>();
        } else {
            flash_wait<0>();
        }
        __syncthreads();
        float s[KEYS / 8][4];
        for (int n = 0; n < KEYS / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ldmatrix_x4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                mma16816(s[n], qa[k], b);
                mma16816(s[n], qa[k + 1], b + 2);
            }
        }
        for (int i = 0; i < 2; ++i) {
            const long long own = pos + tok[i];   // the row's token attends positions (own - window, own]
            float mx = -INFINITY;
            for (int n = 0; n < KEYS / 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    if (key > own || (window > 0 && key <= own - window)) s[n][j] = -INFINITY;
                    mx = fmaxf(mx, s[n][j]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = exp2f(m[i] - base);
            m[i] = now;
            l[i] *= f;
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
            for (int n = 0; n < KEYS / 8; ++n)
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = exp2f(s[n][j] - base);
                    l[i] += s[n][j];
                }
        }
        for (int k = 0; k < KEYS / 16; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {half2_bits(s[2 * k][0], s[2 * k][1]), half2_bits(s[2 * k][2], s[2 * k][3]),
                                    half2_bits(s[2 * k + 1][0], s[2 * k + 1][1]),
                                    half2_bits(s[2 * k + 1][2], s[2 * k + 1][3])};
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ldmatrix_x4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                mma16816(o[n], pa, b);
                mma16816(o[n + 1], pa, b + 2);
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        float f = 1.0f;
        if (sinks) {   // the sink, in log2 units like the scores, as one more weight of no value
            const float sink = sinks[head] * 1.44269504f, now = fmaxf(m[i], sink);
            f = exp2f(m[i] - now);
            l[i] = l[i] * f + exp2f(sink - now);
        }
        if (tok[i] >= rows) continue;
        float* y = out + (size_t(tok[i]) * n_head + head) * DIM + 2 * tig;
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(y + 8 * n) = make_float2(o[n][2 * i] * f / l[i], o[n][2 * i + 1] * f / l[i]);
    }
#else
    (void) q, (void) kcache, (void) vcache, (void) kcodes, (void) kscales, (void) vcodes, (void) vscales, (void) out,
        (void) rows, (void) n_head, (void) kv_heads, (void) pos, (void) scale_log2, (void) window, (void) ring,
        (void) sinks;   // never launched without the tensor cores
#endif
}

__global__ void softcap_kernel(float* x, size_t n, float cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] * (1.0f / cap)) * cap;
}

// One block of 1024; a thread has every 1024th value.
__global__ void likeliest_kernel(const float* __restrict__ x, int n, Likeliest* __restrict__ out) {
    __shared__ float part[32];
    __shared__ int first[32];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    m = block_max(m, part);
    int at = n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] == m) at = min(at, i);
        if (x[i] > m - 20.0f) sum += expf(x[i] - m);
    }
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffff, at, o, WARP));
    if ((threadIdx.x & 31) == 0) first[threadIdx.x >> 5] = at;
    sum = block_sum(sum, part);   // and first is written
    if (threadIdx.x != 0) return;
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) at = min(at, first[k]);
    out->token = at < n ? at : 0;
    out->prob = 1.0f / sum;
}

__global__ void mul_sigmoid_kernel(float* __restrict__ acc, const float* __restrict__ g, int n, int g_stride,
                                   bool one_gate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[size_t(blockIdx.y) * n + i] *= sigmoid(g[size_t(blockIdx.y) * g_stride + (one_gate ? 0 : i)]);
}

// --kv-rotate, fused into the gate: the un-rotate and the multiply are one pass over acc instead of a transform pass
// and then a gate pass.  A warp a group (a head), the group in that warp's registers, four warps to a block, no
// barrier and no shared memory.
template <int R>
__global__ void mul_sigmoid_rot_kernel(float* __restrict__ acc, const float* __restrict__ g, int rows, int g_stride,
                                       bool one_gate) {
    constexpr int W = 32 * R;
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int r = (int) (blockIdx.x * (blockDim.x >> 5) + warp);
    if (r >= rows) return;
    float* a = acc + (size_t) r * W;
    const float* gp = g + (size_t) r * g_stride;
    float v[R];
#pragma unroll
    for (int k = 0; k < R; ++k) v[k] = a[lane + 32 * k];
    hyper::fwht_head_warp<R>(v, W);
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const int i = lane + 32 * k;
        a[i] = v[k] * sigmoid(one_gate ? gp[0] : gp[i]);
    }
}

// Where a token leaves the recurrent state as it is after it: `snaps` has a bit for each of a call's tokens that
// does, and their states lie in the tokens' order, `stride` floats apart.  Null for a token that leaves none.
__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride : nullptr;
}

// Three past inputs per channel, then the new one.  A thread is a channel and walks the tokens.  The state as it
// is after a token of `snaps` goes to snap (snap_of()).
__global__ void conv4_silu_kernel(const float* __restrict__ x, float* __restrict__ state,
                                  const float* __restrict__ w, float* __restrict__ out, int channels, int rows,
                                  float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* wc = w + 4 * size_t(c);
    float* st = state + size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (int row = 0; row < rows; ++row) {
        const size_t at = size_t(row) * channels + c;
        const float v = x[at];
        const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
        s0 = s1;
        s1 = s2;
        s2 = v;
        out[at] = y * sigmoid(y);
        if (float* m = snap_of(snap, stride, snaps, row)) {
            m += size_t(c) * 3;
            m[0] = s0;
            m[1] = s1;
            m[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// From this many tokens a causal convolution takes them all at once: a walk is one launch, and the two launches of
// the parallel way cost a token alone more than its walk.
constexpr int CONV_ROWS = 16;

// conv4_silu_kernel for a call that leaves no snapshots: a thread a channel of a token, the inputs before the call's
// first token from the state, the same sum in the same order.  A thread that walked a channel's tokens waited for
// each token's input in turn: most of the time a recurrent read of a prompt took.
__global__ void conv4_silu_rows_kernel(const float* __restrict__ x, const float* __restrict__ state,
                                       const float* __restrict__ w, float* __restrict__ out, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int row = blockIdx.y;
    const float* wc = w + 4 * size_t(c);
    const float* st = state + size_t(c) * 3;
    auto in = [&](int r) { return r >= 0 ? x[size_t(r) * channels + c] : st[3 + r]; };
    const float s0 = in(row - 3), s1 = in(row - 2), s2 = in(row - 1), v = x[size_t(row) * channels + c];
    const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
    out[size_t(row) * channels + c] = y * sigmoid(y);
}

// The state after the call: its last three inputs, the state's own where the call has fewer.
__global__ void conv4_state_kernel(const float* __restrict__ x, float* __restrict__ state, int channels, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = state + size_t(c) * 3;
    auto in = [&](int r) { return r >= 0 ? x[size_t(r) * channels + c] : st[3 + r]; };
    const float a = in(rows - 3), b = in(rows - 2), d = in(rows - 1);
    st[0] = a;
    st[1] = b;
    st[2] = d;
}

// The gated delta net's step, in four launches.  A token's queries and keys are normed without the state, its
// decay and its share of the error are a head's alone, and its output is normed without the tokens after it: all
// of that is done for every token at once, and only the state's update walks the tokens.
//
// One block a token and key head: the head's q and k, normed in place.
__global__ void gdn_norm_kernel(float* __restrict__ qkv, int dim, int k_heads, size_t row_n, float norm_eps) {
    __shared__ float part[8];
    const int hk = blockIdx.x % k_heads, j = threadIdx.x;
    float* x = qkv + size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + size_t(hk) * dim + j;
    float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
    const float q = *qp, k = *kp;
    const float qs = block_sum(q * q, part);
    const float ks = block_sum(k * k, part);
    *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(dim)));
    *kp = k / sqrtf(ks + norm_eps);
}

// A token's decay and its share of the error for each head, in place of alpha and beta.
__global__ void gdn_gates_kernel(float* __restrict__ alpha, float* __restrict__ beta, const float* __restrict__ dt,
                                 const float* __restrict__ a, int n_head, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const int h = at % n_head;
    const float g = alpha[at] + dt[h];
    alpha[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
    beta[at] = sigmoid(beta[at]);
}

#ifdef HYPER_GDN_MMA_KERNELS
__global__ void gdn_log_gates_kernel(float* __restrict__ alpha, float* __restrict__ beta, const float* __restrict__ dt,
                                 const float* __restrict__ a, int n_head, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const int h = at % n_head;
    const float g = alpha[at] + dt[h];
    alpha[at] = (g > 20.0f ? g : logf(1.0f + expf(g))) * a[h];
    beta[at] = sigmoid(beta[at]);
}

#endif

// The state's update, a warp a column: the blocks of a head share its columns among their warps, and a lane holds
// every 32nd value of its warp's column, so a column is read and written as whole lines and its two sums are a
// few terms a lane and a sum over the warp.  The block walks the tokens, and no warp waits for another.
// s[i + dim * j] holds key dimension i of column j.  out gets the output before its norm.  decay and share are
// what gdn_gates_kernel left.  dim is a multiple of 32.
__global__ void gdn_state_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                 const float* __restrict__ share, float* __restrict__ s, float* __restrict__ out,
                                 int dim, int n_head, int k_heads, int rows, float* __restrict__ snap, size_t stride,
                                 unsigned snaps) {
    const int per_head = dim / int(blockDim.x / WARP);   // blocks a head
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;   // a whole warp: the last block of a head whose columns do not fill it
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, row_n = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j) * dim;
    float* col = s + mine;
    for (int row = 0; row < rows; ++row) {
        const float* x = qkv + size_t(row) * row_n;
        const float* qn = x + size_t(hk) * dim;
        const float* kn = x + keys + size_t(hk) * dim;
        const float v = x[2 * keys + size_t(h) * dim + j];
        const float dc = decay[size_t(row) * n_head + h];
        float sk = 0.0f;
        for (int i = lane; i < dim; i += WARP) sk += col[i] * dc * kn[i];
        sk = warp_sum(sk);
        const float d = (v - sk) * share[size_t(row) * n_head + h];
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
        for (int i = lane; i < dim; i += WARP) {
            const float n = col[i] * dc + kn[i] * d;
            col[i] = n;
            if (m) m[i] = n;
            o += n * qn[i];
        }
        o = warp_sum(o);
        if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
    }
}

// gdn_state_kernel with the warp's column in registers, PER values a lane, for the whole walk over the tokens:
// a token reads and writes no state.  The sums go in the same order, so the result is the same to the bit.  A
// token's inputs are read while the token before is computed: a walk that waited for each token's reads took
// about a microsecond a token, the latency of those reads.  A block is 32 warps, so the bound: without it PER 8
// took 79 registers a thread on sm_70 and 71 on sm_75, more than a 1024-thread launch can have.
template <int PER>
__global__ void __launch_bounds__(1024)
gdn_state_reg_kernel(const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
                     float* __restrict__ s, float* __restrict__ out, int dim, int n_head, int k_heads, int rows,
                     float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, row_n = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];
    // a token's inputs: its query and key values of this lane, its value of the column, its decay and share
    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[size_t(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
        }
        v = x[2 * keys + size_t(h) * dim + j];
        dc = decay[size_t(row) * n_head + h];
        sh = share[size_t(row) * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        // the products and sums as gdn_state_kernel's compiled code has them, so that the result is the same bits
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = __fmaf_rn(__fmul_rn(da, c[k]), ka[k], sk);
        sk = warp_sum(sk);
        const float d = __fmul_rn(__fsub_rn(va, sk), sa);
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float n = __fmaf_rn(da, c[k], __fmul_rn(ka[k], d));
            c[k] = n;
            if (m) m[i] = n;
            o = __fmaf_rn(n, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb, da = db, sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// One block a token and value head: the output's norm, its weights and the gate.
__global__ void gdn_out_kernel(float* __restrict__ out, const float* __restrict__ z,
                               const float* __restrict__ o_norm, int dim, float norm_eps) {
    __shared__ float part[8];
    const size_t at = size_t(blockIdx.x) * dim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum(o * o, part);
    const float gate = z[at];
    out[at] = o / sqrtf(os / float(dim) + norm_eps) * o_norm[threadIdx.x] * (gate * sigmoid(gate));
}

inline cudaStream_t cs(void* stream) { return (cudaStream_t) stream; }
inline int grid(size_t n, int block) { return int((n + block - 1) / block); }

// The PTX version the kernels run from here, 0 under HIP: a card running an older card's PTX has only that card's
// instructions.
int kernels_ptx() {
#if defined(__HIPCC__)
    return 0;
#else
    cudaFuncAttributes a{};
    return cudaFuncGetAttributes(&a, attn_flash64_kernel) == cudaSuccess ? a.ptxVersion : 0;
#endif
}

// Whether the tensor-core kernels run as such here: built for Turing or newer (HYPER_MMA_KERNELS), and not from a PTX
// of an older card compiled for this one.  The lane's rule lives in hyper/core/gpu_tier.hpp, one row per GPU,
// so a dispatch site never repeats the floor and HYPER_KERNEL_TIER=off pins the portable tier everywhere.
namespace {
hyper::core::TierFlags tier_flags() {
    static const hyper::core::TierFlags f = hyper::core::tier_flags_from(std::getenv("HYPER_KERNEL_TIER"));
    return f;
}
void say_tier_once() {
    static bool said = false;
    if (said) return;
    said = true;
    const int ptx = kernels_ptx();
    const hyper::core::TierFlags f = tier_flags();
    const hyper::core::LaneRules* lane = hyper::core::lane_rules_for_ptx(ptx);
    std::fprintf(stderr, "hyper: kernels: lane %s (PTX %d): flash %s, fp16 tensor cores %s, int8 tensor cores %s%s\n",
                 lane ? std::to_string(lane->cc).c_str() : "unknown", ptx,
                 hyper::core::feature_on(hyper::core::Feature::flash, lane, f) ? "on" : "portable",
                 hyper::core::feature_on(hyper::core::Feature::mma_fp16, lane, f) ? "on" : "portable",
                 hyper::core::feature_on(hyper::core::Feature::mma_int8, lane, f) ? "on" : "portable",
                 f.forced_off ? " (HYPER_KERNEL_TIER=off)" : "");
}
bool flash_kernels() {
    say_tier_once();
    return hyper::core::feature_on(hyper::core::Feature::flash, kernels_ptx(), tier_flags());
}
}  // namespace

bool tensor_cores() {
    say_tier_once();
    return hyper::core::feature_on(hyper::core::Feature::mma_fp16, kernels_ptx(), tier_flags());
}

void blas_ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) s));
}

}  // namespace

void* blas_create(void* stream) {
    cublasHandle_t h = nullptr;
    blas_ck(cublasCreate(&h), "cublasCreate");
    if (const cublasStatus_t s = cublasSetStream(h, cs(stream)); s != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        blas_ck(s, "cublasSetStream");
    }
    // cuBLAS takes 75 ms over a process's first product of halves, whatever its size: a prompt batch's attention
    // would wait for it.  A product that fails here fails again where its status is read.
    const int n = 16;
    void* p = nullptr;
    if (cudaMalloc(&p, n * n * (2 * sizeof(half) + sizeof(float))) != cudaSuccess) {
        cudaGetLastError();   // or the next launch's check reports it
        return h;
    }
    cudaMemsetAsync(p, 0, n * n * (2 * sizeof(half) + sizeof(float)), cs(stream));
    const float one = 1.0f, zero = 0.0f;
    const half* a = (const half*) p;
    cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16F, n, n * n, a + n * n,
                               CUDA_R_16F, n, n * n, &zero, (float*) (a + 2 * n * n), CUDA_R_32F, n, n * n, 1,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cudaStreamSynchronize(cs(stream));
    cudaFree(p);
    return h;
}

void blas_destroy(void* blas) {
    if (blas) cublasDestroy((cublasHandle_t) blas);
}

void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream) {
    gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

// A buffer of rows is its transpose to cuBLAS, so y[row] = w x[row] is Y = W^T X.  A group's rows of w, its part
// of every token's x and of every token's y are each a matrix with a stride.
void gemm_f32(void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows) {
    const cublasHandle_t h = (cublasHandle_t) blas;
    const float one = 1.0f, zero = 0.0f;
    const int groups = n_out / rows_per_x;
    if (groups == 1 && n_out <= 8 * SMALL_OUT) {
        cudaStream_t stream = nullptr;
        blas_ck(cublasGetStream(h, &stream), "cublasGetStream");
        if (n_out > 2 * SMALL_OUT)
            gemm_tile_kernel<<<dim3((rows + TILE_TOK - 1) / TILE_TOK, (n_out + TILE_OUT - 1) / TILE_OUT),
                               TILE_TOK * TILE_OUT / 16, 0, stream>>>(w, x, y, n_in, n_out, rows);
        else
            gemm_small_kernel<<<dim3((rows + SMALL_TOK - 1) / SMALL_TOK, (n_out + SMALL_OUT - 1) / SMALL_OUT),
                                SMALL_TOK * WARP, 0, stream>>>(w, x, y, n_in, n_out, rows);
        return;
    }
    if (groups == 1) {
        blas_ck(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one, w, n_in, x, n_in, &zero, y, n_out),
                "a batch's projection");
        return;
    }
    blas_ck(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, rows_per_x, rows, n_in, &one, w, n_in,
                                      (long long) rows_per_x * n_in, x, groups * n_in, n_in, &zero, y, n_out,
                                      rows_per_x, groups),
            "a batch's projections");
}

void guard_half_sums(float* x, int64_t ld, int width, int rows, float* factor, void* stream) {
    if (rows > 0) guard_half_sums_kernel<<<rows, 256, 0, cs(stream)>>>(x, size_t(ld), width, factor);
}

void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream) {
    for (int r = 0; r < rows; r += 65535)   // a grid has at most 65535 rows
        scale_rows_kernel<<<dim3(grid(width, 256), std::min(65535, rows - r)), 256, 0, cs(stream)>>>(
            place ? y : y + size_t(r) * ld, size_t(ld), width, place ? place + r : nullptr, factor + r, divide);
}

void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    bf16_to_f32_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(w, out, n);
}

void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride) {
    rms_norm_kernel<<<rows, sum_threads(n), 0, cs(stream)>>>(x, w, y, n, eps, y_stride ? y_stride : n);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("rms_norm: ") + cudaGetErrorString(e));
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int rows, float eps, void* stream) {
    layer_norm_kernel<<<rows, 128, 0, cs(stream)>>>(x, w, b, y, n, eps);
}

// --kv-rotate, fused into the store: a warp a head, the rotation in that warp's registers (fwht_head_warp), the
// quantise from the same registers, and four warps to a block.  Nothing reads x twice, no separate transform launch
// exists, and no barrier is taken: a one-warp block would cap the card at 16 warps, so four heads share a block.
// Each warp is exactly the head's 32-value blocks, so its scale and its signed extreme come from a warp reduction,
// and the plane layouts are the plain kernels' to the byte: d first in `scales`, the codes back to back, and for
// q4_0 values j and j + 16 in byte j's nibbles.  `at` non-null reads the row from the card.
enum { kRotF16 = 0, kRotQ8 = 1, kRotQ4 = 2 };

template <int Fmt, int R>
__global__ void store_rot_kernel(const float* __restrict__ x, void* __restrict__ c0, void* __restrict__ c1,
                                 int n, int rows, const long long* __restrict__ at, int ring) {
    constexpr int W = 32 * R;                  // the head's width: 64, 128 or 256
    const int lane = (int) (threadIdx.x & 31);
    const int warp = (int) (threadIdx.x >> 5);
    const int per = n / W;                     // heads in a row
    const int hd = (int) (blockIdx.x * (blockDim.x >> 5) + warp);
    if (hd >= rows * per) return;
    const int trow = hd / per;
    const int h = hd - trow * per;
    const long long row = at ? (ring > 0 ? (*at + trow) % ring : *at + trow) : (long long) trow;
    const float* src = x + (size_t) trow * n + (size_t) h * W;
    float v[R];
#pragma unroll
    for (int k = 0; k < R; ++k) v[k] = src[lane + 32 * k];
    hyper::fwht_head_warp<R>(v, W);
    if (Fmt == kRotF16) {
        half* dst = (half*) c0 + (size_t) row * n + (size_t) h * W;
#pragma unroll
        for (int k = 0; k < R; ++k) dst[lane + 32 * k] = __float2half(v[k]);
        return;
    }
    half* sc = (half*) c1 + (size_t) row * (n / 32) + (size_t) h * R;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        // one warp a 32-value block: its largest |v| and the value that has it, as quantize_row_q4_0_ref scans them
        // (ascending j, first extreme wins); lane order is j order, so this is the block version's reduction
        float amax = fabsf(v[k]), mx = v[k];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float oa = __shfl_down_sync(0xffffffffu, amax, off);
            const float om = __shfl_down_sync(0xffffffffu, mx, off);
            if (oa > amax) { amax = oa; mx = om; }
        }
        amax = __shfl_sync(0xffffffffu, amax, 0);
        mx = __shfl_sync(0xffffffffu, mx, 0);
        if (Fmt == kRotQ8) {
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            if (lane == 0) sc[k] = __float2half(d);
            const float q = rintf(v[k] * id);
            ((int8_t*) c0)[(size_t) row * n + (size_t) h * W + lane + 32 * k] =
                (int8_t) fminf(fmaxf(q, -127.0f), 127.0f);
        } else {
            const float d = mx / -8;           // ggml-quants.c:132: max keeps its sign, so d may be negative
            const float id = d ? 1.0f / d : 0.0f;
            if (lane == 0) sc[k] = __float2half(d);
            // value j + 16 of this block comes from the lane 16 above, for the byte j's high nibble
            const float partner = __shfl_down_sync(0xffffffffu, v[k], 16);
            if (lane < 16) {                   // values j and j + 16 share byte j, as store_q4_kernel's
                const uint8_t xi0 = min(15, (int) (int8_t) (v[k] * id + 8.5f));
                const uint8_t xi1 = min(15, (int) (int8_t) (partner * id + 8.5f));
                uint8_t* qr = (uint8_t*) c0 + (size_t) row * (n / 2) + (size_t) h * (W / 2) + (size_t) k * 16;
                qr[lane] = (uint8_t) (xi0 | (xi1 << 4));
            }
        }
    }
}

// Launches the fused store above at the head width, or throws when it is not a KV head width.
static bool store_rot(int fmt, const float* x, void* c0, void* c1, int n, int rotate_width, int rows,
                      const long long* at, int ring, void* stream) {
    if (rotate_width <= 0) return false;
    if (rotate_width != 64 && rotate_width != 128 && rotate_width != 256)
        throw std::invalid_argument("store: a rotation head of " + std::to_string(rotate_width) +
                                    " values; it is 64, 128 or 256");
    if (n % rotate_width != 0) throw std::invalid_argument("store: n is not a whole number of heads");
    const cudaStream_t s = cs(stream);
    // Four warps a block, a warp a head: the rotation turns in that warp's registers and no barrier is taken.  The
    // width picks the register count and the format the store, both compile-time, so each kernel stays small.
    constexpr int kWarpHeads = 4;
    const int heads = rows * (n / rotate_width);
    const int grid_n = (heads + kWarpHeads - 1) / kWarpHeads;
    #define HYPER_STORE_ROT(F, R) \
        store_rot_kernel<F, R><<<grid_n, 32 * kWarpHeads, 0, s>>>(x, c0, c1, n, rows, at, ring)
    #define HYPER_STORE_ROT_W(F) \
        do { \
            if (rotate_width == 64) HYPER_STORE_ROT(F, 2); \
            else if (rotate_width == 128) HYPER_STORE_ROT(F, 4); \
            else HYPER_STORE_ROT(F, 8); \
        } while (0)
    switch (fmt) {
        case kRotF16: HYPER_STORE_ROT_W(kRotF16); break;
        case kRotQ8:  HYPER_STORE_ROT_W(kRotQ8); break;
        default:      HYPER_STORE_ROT_W(kRotQ4); break;
    }
    #undef HYPER_STORE_ROT_W
    #undef HYPER_STORE_ROT
    return true;
}

void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream, int rotate_width) {
    const size_t all = size_t(n) * rows;
    if (store_rot(kRotF16, x, (half*) cache + size_t(pos) * n, nullptr, n, rotate_width, rows, nullptr, 0, stream)) return;
    store_f16_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, (half*) cache + size_t(pos) * n, int(all));
}

void store_f16_at(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring, void* stream,
                  int rotate_width) {
    if (store_rot(kRotF16, x, (half*) cache, nullptr, n, rotate_width, rows, at, ring, stream)) return;
    store_f16_at_kernel<<<grid(size_t(n) * rows, 256), 256, 0, cs(stream)>>>(x, (half*) cache, n, rows, at, ring);
}

void store_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void* stream,
              int rotate_width) {
    if ((n & 31) != 0) throw std::invalid_argument("store_q8: n is not a multiple of 32");
    const int nb = n >> 5;
    const size_t all = (size_t) nb * rows;
    if (!all) return;
    if (store_rot(kRotQ8, x, codes + (size_t) pos * n, scales + (size_t) pos * nb, n, rotate_width, rows, nullptr, 0,
                  stream))
        return;
    store_q8_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, codes + (size_t) pos * n,
                                                            (half*) scales + (size_t) pos * nb, n, rows, nb);
}

void store_q8_at(const float* x, int8_t* codes, uint16_t* scales, int n, const long long* at, int rows, int ring,
                 void* stream, int rotate_width) {
    if ((n & 31) != 0) throw std::invalid_argument("store_q8_at: n is not a multiple of 32");
    const int nb = n >> 5;
    const size_t all = (size_t) nb * rows;
    if (!all) return;
    if (store_rot(kRotQ8, x, codes, scales, n, rotate_width, rows, at, ring, stream)) return;
    store_q8_at_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, codes, (half*) scales, n, rows, nb, at, ring);
}

void store_q4(const float* x, uint8_t* quants, uint16_t* scales, int n, int64_t pos, int rows, void* stream,
              int rotate_width) {
    if ((n & 31) != 0) throw std::invalid_argument("store_q4: n is not a multiple of 32");
    const int nb = n >> 5;
    const size_t all = (size_t) nb * rows;
    if (!all) return;
    if (store_rot(kRotQ4, x, quants + (size_t) pos * (n / 2), scales + (size_t) pos * nb, n, rotate_width, rows,
                  nullptr, 0, stream))
        return;
    store_q4_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, quants + (size_t) pos * (n / 2),
                                                            (half*) scales + (size_t) pos * nb, n, rows, nb);
}

void store_q4_at(const float* x, uint8_t* quants, uint16_t* scales, int n, const long long* at, int rows, int ring,
                 void* stream, int rotate_width) {
    if ((n & 31) != 0) throw std::invalid_argument("store_q4_at: n is not a multiple of 32");
    const int nb = n >> 5;
    const size_t all = (size_t) nb * rows;
    if (!all) return;
    if (store_rot(kRotQ4, x, quants, scales, n, rotate_width, rows, at, ring, stream)) return;
    store_q4_at_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, quants, (half*) scales, n, rows, nb, at, ring);
}


void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream) {
    swiglu_clamp_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(gate, up, out, n, limit);
}

void axpy(const float* x, float a, float* acc, int n, bool add, void* stream) {
    axpy_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(x, a, acc, n, add);
}

void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream) {
    copy2_kernel<<<grid(n0 + n1, 256), 256, 0, cs(stream)>>>((const uint32_t*) x0, (uint32_t*) y0, n0,
                                                             (const uint32_t*) x1, (uint32_t*) y1, n1);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("copy2: ") + cudaGetErrorString(e));
}

void add_scaled(const ScaledRows& rows, int count, int n, void* stream) {
    if (count < 1 || count > 32) throw std::invalid_argument("add_scaled: 1 to 32 vectors");
    add_scaled_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(rows, count, n);
}

void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream,
                       const ExpertScales* scales) {
    swiglu_clamp_rows_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, out, n, limit,
                                                                                scales ? *scales : ExpertScales{});
}

void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream) {
    if (rows > 0) expert_weights_kernel<<<grid(rows, 256), 256, 0, cs(stream)>>>(w, scale, ids, rows);
}

void geglu(const float* gate, const float* up, float* out, int n, void* stream) {
    geglu_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(gate, up, out, n);
}

void geglu_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales) {
    geglu_rows_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, out, n,
                                                                        scales ? *scales : ExpertScales{});
}

// A prompt batch's row table on the card: one block an expert, its places split over the block in increasing
// order.  A thread's first row is the sum of the counts of the threads before it, so the rows come out in the
// host builder's order (experts/qwen4_row_table.hpp) without a host pass and without a copy back.
__global__ void moe_rows_table_kernel(const int32_t* __restrict__ ids, const float* __restrict__ wts, int rr, int n_used,
                                     const int32_t* __restrict__ first, const float* __restrict__ down,
                                     int32_t* __restrict__ tok, int32_t* __restrict__ place, int32_t* __restrict__ ex) {
    const int e = (int) blockIdx.x;
    const int chunk = (rr + (int) blockDim.x - 1) / (int) blockDim.x;
    const int i0 = (int) threadIdx.x * chunk, i1 = i0 + chunk < rr ? i0 + chunk : rr;
    const float sc = down ? down[e] : 1.f;
    __shared__ int hits[256];
    int n = 0;
    for (int i = i0; i < i1; ++i) n += ids[i] == e;
    hits[threadIdx.x] = n;
    __syncthreads();
    int row = first[e];
    for (int t = 0; t < (int) threadIdx.x; ++t) row += hits[t];
    for (int i = i0; i < i1; ++i) {
        if (ids[i] != e) continue;
        const hyper::qwen4::RowEntry r = hyper::qwen4::row_entry(ids, wts, i, n_used, sc);
        tok[row] = r.tok;
        place[row] = r.place;
        ex[row] = r.e;
        ++row;
    }
}

// The weights stay in place order: the down GEMM scatters its rows by place and the down sum reads w by place.
__global__ void moe_rows_weights_kernel(const int32_t* __restrict__ ids, const float* __restrict__ wts, int rr,
                                       int n_used, const float* __restrict__ down, float* __restrict__ w) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rr) return;
    const int e = ids[i];
    w[i] = hyper::qwen4::row_entry(ids, wts, i, n_used, down ? down[e] : 1.f).w;
}

void moe_rows_table(const int32_t* ids, const float* wts, int rr, int n_used, int n_expert, const int32_t* first,
                    const float* down, int32_t* tok, int32_t* place, float* w, int32_t* ex, void* stream) {
    if (rr <= 0 || n_expert <= 0) return;
    if (n_expert > 1024) throw std::invalid_argument("moe_rows_table: more than 1024 experts");
    moe_rows_table_kernel<<<n_expert, 256, 0, cs(stream)>>>(ids, wts, rr, n_used, first, down, tok, place, ex);
    moe_rows_weights_kernel<<<grid(rr, 256), 256, 0, cs(stream)>>>(ids, wts, rr, n_used, down, w);
}

void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream) {
    if (rows <= 0) return;
    if (n_expert > ROUTE_PER * WARP || n_used > WARP)
        throw std::invalid_argument("route_rows: more than 512 experts, or more than 32 a token");
    const auto launch = [&](auto kernel) {
        kernel<<<grid(rows * WARP, 256), 256, 0, cs(stream)>>>(logits, n_expert, n_used, rows, gate, in_scale, bias,
                                                               escale, norm, w_scale, ids, w);
    };
    if (n_expert <= 2 * WARP) launch(route_kernel<2>);
    else if (n_expert <= 4 * WARP) launch(route_kernel<4>);
    else if (n_expert <= 8 * WARP) launch(route_kernel<8>);
    else launch(route_kernel<ROUTE_PER>);
}

void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    moe_sum_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(x, w, acc, n, n_used);
}

void add_bias(const float* b, float* acc, int n, int rows, void* stream) {
    add_bias_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(b, acc, n);
}

void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq,
                    const int32_t* axes, int sections, const long long* at, bool rotate) {
    head_norm_rope_kernel<<<rows * heads, dim >= 256 ? 256 : 128, 0, cs(stream)>>>(
        x, x_stride, w, y, dim, heads, n_rot, theta_scale, freq, (long long) pos, eps, axes, sections, at, rotate);
}

void attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* score,
            int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window,
            int ring, bool whole, const long long* at, int room, size_t score_floats, Kvq8 kq8, Kvq8 vq8,
            const float* sinks, size_t part_floats, Kvq4 kq4, Kvq4 vq4) {
    if (at && (room < 1 || (whole && rows > chunk)))
        throw std::invalid_argument("attend: a position on the card needs its room, and with `whole` one launch");
    if ((kq8.codes && kq4.quants) || (vq8.codes && vq4.quants))
        throw std::invalid_argument("attend: a cache is q8 or q4, never both");
    if (dim % SCORE_VALUES || uintptr_t(q) % (SCORE_VALUES * sizeof(float)) || uintptr_t(kcache) % (SCORE_VALUES * 2))
        throw std::invalid_argument("attend: queries and keys are read four values at a time");
    const long long last = !whole ? -1 : at ? -2 : pos + rows - 1;   // -2: the launch's last token (attn_last())
    const int per = n_head / kv_heads;
    const bool kq = kq8.codes != nullptr, vq = vq8.codes != nullptr;
    const bool k4 = kq4.quants != nullptr, v4 = vq4.quants != nullptr;
    // attn_split_kernel, a launch as many tokens as score has room for every block's sums of at the longest the call
    // can attend.  Heads of 128 take split_keys_128()'s block (64 up to 16k rows, then 128, 256, 512); heads of 64
    // take 64.  HYPER_Q4_SPLIT_KEYS, set, fixes the block for both at 16..128.
    const bool split64 = dim == 64 && per == 4, split128 = dim == 128 && per == 8;
    if (split128) {
        // The block's scores and sums share 32 KiB, so three fit a multiprocessor's 100 KiB; the driver's default
        // carveout for a 32 KiB block would keep it at two.  A hint, once: a refusal leaves the launch as it was.
        static const bool carve = [] {
            cudaFuncSetAttribute(reinterpret_cast<const void*>(&attn_split_kernel<128, 8>),
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            return true;
        }();
        (void) carve;
    }
    const long long span = (long long) (at ? room : pos + rows);
    const int sk = split128 && !split_keys_given() ? split_keys_128(span) : split_keys();
    const int most = grid(size_t(span), sk);
    const int fit = (int) std::min<size_t>(chunk, score_floats / (size_t(n_head) * most * (dim + 2)));
    // a q4 cache takes the blocks of rows where heads are 128 values in groups of 8.
    // HYPER_Q4_SPLIT=0 keeps the plain kernel, the control arm of a same-binary measurement.
    static const bool q4_split = [] {
        const char* e = std::getenv("HYPER_Q4_SPLIT");
        return !(e && std::atoi(e) == 0);
    }();
    if ((split64 || split128) && window == 0 && ring == 0 && !whole && !kq && !vq && fit > 0 && q4_split &&
        (!(k4 || v4) || split128)) {
        for (int first = 0, c = 0; first < rows; first += c) {
            c = std::min(fit, rows - first);
            const int blocks = grid(size_t(at ? room : pos + first + c), sk);
            const dim3 split(blocks, kv_heads, c), join(n_head, c);
            if (split64) {
                attn_split_kernel<64, 4><<<split, 4 * WARP, 0, cs(stream)>>>(
                    q, (const half*) kcache, (const half*) vcache, score, n_head, kv_heads, (long long) pos, first, c,
                    scale, blocks, sk, at);
                attn_join_kernel<64><<<join, JOIN_WARPS * WARP, 0, cs(stream)>>>(score, out, n_head, (long long) pos,
                                                                                 first, c, blocks, sk, at, sinks);
            } else {
                attn_split_kernel<128, 8><<<split, 8 * WARP, 0, cs(stream)>>>(
                    q, (const half*) kcache, (const half*) vcache, score, n_head, kv_heads, (long long) pos, first, c,
                    scale, blocks, sk, at, kq4.quants, kq4.scales, vq4.quants, vq4.scales);
                attn_join_kernel<128><<<join, JOIN_WARPS * WARP, 0, cs(stream)>>>(score, out, n_head, (long long) pos,
                                                                                  first, c, blocks, sk, at, sinks);
            }
        }
        return;
    }
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        // the launch's span: from the first row its first token attends to the last its last token does
        const long long p = pos + first, lo = window > 0 && p >= window ? p - window + 1 : 0;
        const int keys = at ? room : int((whole ? last : p + c - 1) - lo) + 1;
        const unsigned units = grid(size_t(keys), SCORE_KEYS) * kv_heads, threads = SCORE_WARPS * WARP;
        const auto reg = [&](auto kernel) {
            kernel<<<grid(units, SCORE_WARPS), threads, 0, cs(stream)>>>(q, (const half*) kcache, score, keys, n_head,
                                                                        kv_heads, (long long) pos, first, c, scale,
                                                                        window, ring, last, at, kq8.codes,
                                                                        kq8.scales, kq4.quants, kq4.scales);
        };
        // The queries in registers where a head has 128, 256 or 512 values and a group 4 or 8 heads.  With fewer
        // heads a group the cache is the most of what is read and the other kernel is as fast.  A q8 key cache
        // takes the same kernel the fp16 cache does, which reads it as Q8_0, and a q4 one as Q4_0.
        if (per % 4 == 0 && dim == 128) {
            if (k4) reg(attn_score_reg_kernel<4, 1, false, true>);
            else if (kq) reg(attn_score_reg_kernel<4, 1, true, false>);
            else reg(attn_score_reg_kernel<4, 1, false, false>);
        } else if (per % 8 == 0 && dim == 256) {
            if (k4) reg(attn_score_reg_kernel<8, 2, false, true>);
            else if (kq) reg(attn_score_reg_kernel<8, 2, true, false>);
            else reg(attn_score_reg_kernel<8, 2, false, false>);
        } else if (per % 4 == 0 && dim == 256) {
            if (k4) reg(attn_score_reg_kernel<4, 2, false, true>);
            else if (kq) reg(attn_score_reg_kernel<4, 2, true, false>);
            else reg(attn_score_reg_kernel<4, 2, false, false>);
        } else if (per % 4 == 0 && dim == 512) {
            if (k4) reg(attn_score_reg_kernel<4, 4, false, true>);
            else if (kq) reg(attn_score_reg_kernel<4, 4, true, false>);
            else reg(attn_score_reg_kernel<4, 4, false, false>);
        } else if (k4)
            attn_score_kernel<false, true><<<grid(size_t(keys) * kv_heads, SCORE_WARPS), threads, 0, cs(stream)>>>(
                q, (const half*) kcache, score, keys, dim, n_head, kv_heads, (long long) pos, first, c, scale,
                window, ring, last, at, nullptr, nullptr, kq4.quants, kq4.scales);
        else if (kq)
            attn_score_kernel<true, false><<<grid(size_t(keys) * kv_heads, SCORE_WARPS), threads, 0, cs(stream)>>>(
                q, (const half*) kcache, score, keys, dim, n_head, kv_heads, (long long) pos, first, c, scale,
                window, ring, last, at, kq8.codes, kq8.scales);
        else
            attn_score_kernel<false, false><<<grid(size_t(keys) * kv_heads, SCORE_WARPS), threads, 0, cs(stream)>>>(
                q, (const half*) kcache, score, keys, dim, n_head, kv_heads, (long long) pos, first, c, scale,
                window, ring, last, at);
        // the weights as attn_value_t_kernel reads them, behind the scores where the buffer has room for them.
        // A q8 value cache takes the same value kernel the fp16 cache does, which reads it as Q8_0, and a q4 one
        // as Q4_0.
        const int blocks = grid(c * per, VALUE_QUERIES);
        float* wt = per >= 4 && size_t(kv_heads) * blocks * VALUE_QUERIES <= size_t(chunk - c) * n_head
                        ? score + size_t(c) * n_head * keys : nullptr;
        attn_softmax_kernel<<<dim3(n_head, c), 256, 0, cs(stream)>>>(score, keys, (long long) pos, first, c, window,
                                                                    last, at, wt, per, sinks);
        // Two blocks of queries a launch block read the values half as often, where the launch still has
        // blocks for most of the card's 36 multiprocessors: for two tokens they are half as many and
        // slower, for three or four tokens and for heads of 128 values faster.
        // The scores are dead after softmax. Reuse them for the partial sums,
        // leaving the transposed weights behind them intact. Off by default.
        const int dims = grid(dim, VALUE_DIMS);
        if (wt && blocks > 1 && kv_heads * dims * grid(blocks, 2) >= 32) {
            if (v4)
                attn_value_t_kernel<2, false, true><<<dim3(kv_heads * dims, grid(blocks, 2)),
                                                      VALUE_DIMS * VALUE_SHARES, 0, cs(stream)>>>(
                    wt, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window,
                    ring, last, at, nullptr, nullptr, vq4.quants, vq4.scales);
            else if (vq)
                attn_value_t_kernel<2, true, false><<<dim3(kv_heads * dims, grid(blocks, 2)),
                                                     VALUE_DIMS * VALUE_SHARES, 0, cs(stream)>>>(
                    wt, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window,
                    ring, last, at, vq8.codes, vq8.scales);
            else
                attn_value_t_kernel<2, false, false><<<dim3(kv_heads * dims, grid(blocks, 2)),
                                                       VALUE_DIMS * VALUE_SHARES, 0, cs(stream)>>>(
                    wt, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window,
                    ring, last, at);
        } else if (wt) {
            if (v4)
                attn_value_t_kernel<1, false, true><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                                      cs(stream)>>>(
                    wt, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window,
                    ring, last, at, nullptr, nullptr, vq4.quants, vq4.scales);
            else if (vq)
                attn_value_t_kernel<1, true, false><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                                     cs(stream)>>>(
                    wt, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window,
                    ring, last, at, vq8.codes, vq8.scales);
            else
                attn_value_t_kernel<1, false, false><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                                       cs(stream)>>>(
                    wt, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window,
                    ring, last, at);
        } else if (v4)
            attn_value_kernel<false, true><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                             cs(stream)>>>(score, (const half*) vcache, out, keys, dim, n_head, kv_heads,
                                                           (long long) pos, first, c, window, ring, last, at, nullptr,
                                                           nullptr, vq4.quants, vq4.scales);
        else if (vq)
            attn_value_kernel<true><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0, cs(stream)>>>(
                score, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window, ring,
                last, at, vq8.codes, vq8.scales);
        else
            attn_value_kernel<false><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                      cs(stream)>>>(score, (const half*) vcache, out, keys, dim, n_head, kv_heads,
                                                    (long long) pos, first, c, window, ring, last, at);
    }
}

// The rows of a q8_0 cache a batch product is about to read, dequantized into the fp16 workspace it reads
// instead: out[r * width + i] = (float)codes[row + r][i] * __half2float(scales[row + r][i / 32]).  blockIdx.y is
// the row of the block (blockIdx.x the columns).  A block never wraps a ring: it ends where a ring starts over.
__global__ void dequant_q8_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                  half* __restrict__ out, int width, long long row) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t r = (size_t) (row + blockIdx.y), at = r * width;
    const float d = __half2float(__ushort_as_half(scales[r * (width >> 5) + (i >> 5)]));
    out[(size_t) blockIdx.y * width + i] = __float2half((float) codes[at + i] * d);
}

// The rows of a q4_0 cache a batch product is about to read, dequantized into the fp16 workspace it reads
// instead: out[r * width + i] = (nibble - 8) * __half2float(scales[row + r][i / 32]), the low nibble of byte
// (i & 31) & 15 for i & 31 below 16 and the high one above.  blockIdx.y is the row of the block (blockIdx.x
// the columns).  A block never wraps a ring: it ends where a ring starts over.
__global__ void dequant_q4_kernel(const uint8_t* __restrict__ quants, const uint16_t* __restrict__ scales,
                                  half* __restrict__ out, int width, long long row) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t r = (size_t) (row + blockIdx.y);
    const int blk = i >> 5, p = i & 31;
    const uint8_t byte = quants[r * (width >> 1) + blk * 16 + (p & 15)];
    const float d = __half2float(__ushort_as_half(scales[r * (width >> 5) + blk]));
    out[(size_t) blockIdx.y * width + i] = __float2half((float) ((p < 16 ? (byte & 0xF) : (byte >> 4)) - 8) * d);
}

size_t attend_split_floats(int chunk, int n_head, int max_rows, int dim) {
    return size_t(chunk) * n_head * grid(size_t(max_rows), split_keys()) * (dim + 2);
}

void attend_batch(void* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                  float* score, size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads,
                  float scale, void* stream, int window, int ring, bool whole, Kvq8 kq8, Kvq8 vq8, uint16_t* kwork,
                  uint16_t* vwork, size_t work_halves, const float* sinks, Kvq4 kq4, Kvq4 vq4) {
    const int per = n_head / kv_heads, width = kv_heads * dim;
    if ((kq8.codes && kq4.quants) || (vq8.codes && vq4.quants))
        throw std::invalid_argument("attend_batch: a cache is q8 or q4, never both");
    // The fp16-only dim==64 fast path reads the fp16 caches, which are null under q8 or q4 (a quantized cache is
    // restricted to a row of whole 32-value blocks); guard explicitly so it is provably not taken for either.
    if (dim == 64 && per == 4 && window == 0 && ring == 0 && !whole && !sinks && kq8.codes == nullptr &&
        vq8.codes == nullptr && kq4.quants == nullptr && vq4.quants == nullptr &&
        tensor_cores()) {
        attn_flash64_kernel<<<dim3(grid(rows, FLASH_TOKENS), kv_heads), 4 * WARP, 0, cs(stream)>>>(
            q, (const half*) kcache, (const half*) vcache, out, rows, n_head, kv_heads, (long long) pos,
            scale * 1.44269504f);
        return;
    }
    // The dim==128 fast path reads an fp16 cache's halves where they lie, and a q4_0 or q8_0 row dequantized in
    // registers by dequant_q4_kernel()/dequant_q8_kernel()'s arithmetic, so a quantized prompt batch skips the
    // workspace and the cuBLAS products.  This is for the narrow-window shape: 32 heads, 4 KV heads, a 513-row
    // window, a sink a head.  HYPER_FATTN_Q4=0 keeps a quantized batch on the dequant + cuBLAS path for an A/B and a
    // rollback without a rebuild; read once here.  It is safe to default on: the kernel's blocks, window, ring, sink
    // and mask are one code for every format, and q4_line()/q8_line() follow dequant_q4_kernel()/dequant_q8_kernel()
    // value for value (hyper_sink_attend_test compares a q4_0 and a q8_0 batch with attend()'s plain kernels).
    static const bool flash128_quant = [] {
        const char* e = std::getenv("HYPER_FATTN_Q4");
        return !(e && std::atoi(e) == 0);
    }();
    const bool f16 = kq8.codes == nullptr && vq8.codes == nullptr && kq4.quants == nullptr && vq4.quants == nullptr;
    const bool f4 = kq4.quants != nullptr && vq4.quants != nullptr && kq8.codes == nullptr && vq8.codes == nullptr;
    const bool f8 = kq8.codes != nullptr && vq8.codes != nullptr && kq4.quants == nullptr && vq4.quants == nullptr;
    if (dim == 128 && per == 8 && !whole && (f4 || f8)) {   // said once, whichever way it goes
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "hyper: HYPER_FATTN_Q4: a q4_0/q8_0 dim-128 prompt batch %s\n",
                         !flash128_quant ? "through attend_batch() (HYPER_FATTN_Q4=0)"
                         : flash_kernels()
                             ? "through attn_flash128_kernel (HYPER_FATTN_Q4=0 keeps attend_batch())"
                             : "through attend_batch() (this lane's rules give it the portable tier)");
        }
    }
    if (dim == 128 && per == 8 && !whole && flash_kernels() && (f16 || (flash128_quant && (f4 || f8)))) {
        // The keys a block walks: 32 keeps the two K and V buffers to 34 KiB, two blocks a multiprocessor where 64
        // takes 68 KiB and one.  HYPER_FATTN_KEYS=64 restores the 64 it always walked; 16 is the third choice.
        static const int keys = [] {
            const char* e = std::getenv("HYPER_FATTN_KEYS");
            if (!e || !*e) return 32;
            const int v = std::atoi(e);
            return v == 16 || v == 32 || v == 64 ? v : 32;
        }();
        const auto ask_smem = [](auto fn, int bytes) {
            const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("attend_batch: shared memory: ") + cudaGetErrorString(e));
            // the whole shared memory, so a 32-key block can sit two to a multiprocessor
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        const dim3 g(grid(rows, FLASH128_TOKENS), kv_heads);
        const auto call = [&](auto qf, auto kf) {
            constexpr int QF = decltype(qf)::value, KN = decltype(kf)::value;
            const int bytes = flash128_smem(KN);
            auto fn = attn_flash128_kernel<QF, KN>;
            ask_smem(fn, bytes);
            const uint8_t* kc = nullptr;
            const uint16_t* ksc = nullptr;
            const uint8_t* vc = nullptr;
            const uint16_t* vsc = nullptr;
            if constexpr (QF == 1) {
                kc = kq4.quants;
                ksc = kq4.scales;
                vc = vq4.quants;
                vsc = vq4.scales;
            } else if constexpr (QF == 2) {
                kc = (const uint8_t*) kq8.codes;
                ksc = kq8.scales;
                vc = (const uint8_t*) vq8.codes;
                vsc = vq8.scales;
            }
            fn<<<g, 4 * WARP, bytes, cs(stream)>>>(
                q, (const half*) kcache, (const half*) vcache, kc, ksc, vc, vsc, out, rows, n_head, kv_heads,
                (long long) pos, scale * 1.44269504f, window, ring, sinks);
        };
        const auto call3 = [&](auto kf) {
            if (f16) call(std::integral_constant<int, 0>{}, kf);
            else if (f4) call(std::integral_constant<int, 1>{}, kf);
            else call(std::integral_constant<int, 2>{}, kf);
        };
        if (keys == 16) call3(std::integral_constant<int, 16>{});
        else if (keys == 64) call3(std::integral_constant<int, 64>{});
        else call3(std::integral_constant<int, 32>{});
        return;
    }
    const cublasHandle_t h = (cublasHandle_t) blas;
    const float one = 1.0f, zero = 0.0f;
    const long long last = whole ? pos + rows - 1 : -1;
    const bool kq = kq8.codes != nullptr, vq = vq8.codes != nullptr;
    const bool k4 = kq4.quants != nullptr, v4 = vq4.quants != nullptr;
    // the rows a q8/q4 workspace holds: a block of keys larger than this is split into more products
    const int work_rows = width > 0 ? (int) std::min<size_t>(work_halves / (size_t) width, (size_t) INT_MAX) : 0;
    if (kq && (kwork == nullptr || work_rows < 1))
        throw std::invalid_argument("attend_batch: a q8 key cache needs a row of its workspace");
    if (vq && (vwork == nullptr || work_rows < 1))
        throw std::invalid_argument("attend_batch: a q8 value cache needs a row of its workspace");
    if (k4 && (kwork == nullptr || work_rows < 1))
        throw std::invalid_argument("attend_batch: a q4 key cache needs a row of its workspace");
    if (v4 && (vwork == nullptr || work_rows < 1))
        throw std::invalid_argument("attend_batch: a q4 value cache needs a row of its workspace");
    // The products take halves and sum floats, on the tensor cores: the cache's rows as they lie there, the
    // queries and the softmax's weights rounded.  Two thirds of the scratch are for a block's scores, the rest
    // for their weights.
    const bool own = false;
    const bool f32 = false;
    const int work_rows_f = 0;
    const size_t cells = score_floats / 3 * 2;
    half* weight = (half*) (score + cells);
    for (int first = 0, c = 0; first < rows; first += c) {
        // every token left, unless a grid's 65535 rows or the scratch for one row's scores is less, or the results
        // would outgrow kAttendResults: every block of rows reads and writes them all again (og)
        c = (int) std::min({size_t(rows - first), size_t(65535 / n_head), cells / n_head,
                            std::max<size_t>(16, kAttendResults / (size_t(n_head) * dim * sizeof(float)))});
        const long long p0 = pos + first;   // the chunk's first position, and the first row its tokens read
        const long long lo0 = window > 0 && p0 >= window ? p0 - window + 1 : 0;
        const int n_keys = int((whole ? last : p0 + c - 1) - lo0) + 1;
        const size_t heads = size_t(c) * n_head;
        half* qg = (half*) work;                      // the queries by group
        float* og = work + (heads * dim + 1) / 2;     // the results by group
        float* top = og + heads * dim;       // a token and head's largest score so far, the sum of its weights
        float* sum = top + heads;            // against it, and what a block of rows makes the sums before it worth
        float* shrink = sum + heads;
        attn_group_kernel<<<dim3(grid(dim, 256), c * n_head), 256, 0, cs(stream)>>>(q + size_t(first) * n_head * dim,
                                                                                   qg, dim, n_head, kv_heads, c);
        // The rows go a block at a time, as many as have their scores in the scratch, so that a product has the
        // chunk's every token for its columns however long the context is: cuBLAS is several times slower on a
        // few columns.  A token's softmax is kept from block to block (top, sum), and its values so far shrink
        // to the new top.
        const long long cols = (long long) c * per;
        const int fit = (int) (cells / heads);
        const int block = fit > 16 ? fit & ~15 : fit;   // the tensor cores are half as fast on a ragged block
        for (int k0 = 0, m = 0; k0 < n_keys; k0 += m) {
            // the block's rows where the cache has them: a block ends where a ring starts over
            const long long row = ring > 0 ? (lo0 + k0) % ring : lo0 + k0;
            m = (int) std::min<long long>(std::min(block, n_keys - k0), ring > 0 ? ring - row : n_keys);
            if (!own && (kq || vq || k4 || v4) && m > (f32 ? work_rows_f : work_rows))
                m = f32 ? work_rows_f : work_rows;   // the workspace's rows cap the block
            // a q8/q4 cache's rows are dequantized into the workspace the products read as an fp16 cache
            if (kq)
                dequant_q8_kernel<<<dim3(grid(width, 256), m), 256, 0, cs(stream)>>>(kq8.codes, kq8.scales,
                                                                                     (half*) kwork, width, row);
            if (vq)
                dequant_q8_kernel<<<dim3(grid(width, 256), m), 256, 0, cs(stream)>>>(vq8.codes, vq8.scales,
                                                                                     (half*) vwork, width, row);
            if (k4)
                dequant_q4_kernel<<<dim3(grid(width, 256), m), 256, 0, cs(stream)>>>(kq4.quants, kq4.scales,
                                                                                     (half*) kwork, width, row);
            if (v4)
                dequant_q4_kernel<<<dim3(grid(width, 256), m), 256, 0, cs(stream)>>>(vq4.quants, vq4.scales,
                                                                                     (half*) vwork, width, row);
            const half* krow = (kq || k4) ? (const half*) kwork : (const half*) kcache + size_t(row) * width;
            const half* vrow = (vq || v4) ? (const half*) vwork : (const half*) vcache + size_t(row) * width;
            // A product a group: its heads' queries of every token of the chunk against the group's keys.  cuBLAS
            // reads the cache's rows as the transpose, and the groups' keys lie `dim` apart in a row.
            blas_ck(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, (int) cols, dim, &scale,
                                               krow, CUDA_R_16F, width, dim, qg,
                                               CUDA_R_16F, dim, cols * dim, &zero, score, CUDA_R_32F, m, cols * m,
                                               kv_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                    "attention scores");
            attn_softmax_block_kernel<<<c * n_head, 128, 0, cs(stream)>>>(score, weight, m, lo0 + k0, (long long) pos,
                                                                         first, window, c, per, last, top, sum,
                                                                         shrink, k0 == 0);
            if (k0 > 0)
                attn_scale_kernel<<<dim3(grid(dim, 256), c * n_head), 256, 0, cs(stream)>>>(og, shrink, dim, false);
            blas_ck(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, dim, (int) cols, m, &one,
                                               vrow, CUDA_R_16F, width, dim,
                                               weight, CUDA_R_16F, m, cols * m, k0 > 0 ? &one : &zero, og, CUDA_R_32F,
                                               dim, cols * dim, kv_heads, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT),
                    "attention values");
        }
        if (sinks)
            attn_sink_sum_kernel<<<grid(c * n_head, 256), 256, 0, cs(stream)>>>(sum, top, sinks, c * n_head, per,
                                                                              int(cols));
        attn_scale_kernel<<<dim3(grid(dim, 256), c * n_head), 256, 0, cs(stream)>>>(og, sum, dim, true);
        attn_ungroup_kernel<<<dim3(grid(dim, 256), c * n_head), 256, 0, cs(stream)>>>(
            og, out + size_t(first) * n_head * dim, dim, n_head, kv_heads, c);
    }
}

void softcap(float* x, size_t n, float cap, void* stream) {
    softcap_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(x, n, cap);
}

void likeliest(const float* logits, int n, Likeliest* out, void* stream) {
    likeliest_kernel<<<1, 1024, 0, cs(stream)>>>(logits, n, out);
}

void mul_sigmoid(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream,
                 bool rotate) {
    if (rotate) {
        if (n != 64 && n != 128 && n != 256)
            throw std::invalid_argument("mul_sigmoid: a rotation group of " + std::to_string(n) +
                                        " values; it is 64, 128 or 256");
        constexpr int kWarpHeads = 4;
        const int grid_n = (rows + kWarpHeads - 1) / kWarpHeads;
        const cudaStream_t s = cs(stream);
        if (n == 64)
            mul_sigmoid_rot_kernel<2><<<grid_n, 32 * kWarpHeads, 0, s>>>(acc, g, rows, g_stride, one_gate);
        else if (n == 128)
            mul_sigmoid_rot_kernel<4><<<grid_n, 32 * kWarpHeads, 0, s>>>(acc, g, rows, g_stride, one_gate);
        else
            mul_sigmoid_rot_kernel<8><<<grid_n, 32 * kWarpHeads, 0, s>>>(acc, g, rows, g_stride, one_gate);
        return;
    }
    for (int r = 0; r < rows; r += 65535)   // a grid has at most 65535 rows, and 4,096 tokens have 16 heads each
        mul_sigmoid_kernel<<<dim3(grid(n, 256), std::min(65535, rows - r)), 256, 0, cs(stream)>>>(
            acc + size_t(r) * n, g + size_t(r) * g_stride, n, g_stride, one_gate);
}

void conv4_silu(const float* x, float* state, const float* w, float* out, int channels, int rows, void* stream,
                float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (rows >= CONV_ROWS && (!snap || !snaps)) {
        conv4_silu_rows_kernel<<<dim3(grid(channels, 256), rows), 256, 0, cs(stream)>>>(x, state, w, out, channels);
        conv4_state_kernel<<<grid(channels, 256), 256, 0, cs(stream)>>>(x, state, channels, rows);
        return;
    }
    conv4_silu_kernel<<<grid(channels, 256), 256, 0, cs(stream)>>>(x, state, w, out, channels, rows, snap, stride,
                                                                  snaps);
}

#ifdef HYPER_GDN_MMA_KERNELS
bool gdn_mma_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s,
                  const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
                  float norm_eps, void* stream, bool snapshots) {
    if (!kernels::gdn_mma_shape(dim, n_head, k_heads, rows, snapshots)) return false;
    const size_t keys = size_t(k_heads) * dim, row = (2 * size_t(k_heads) + n_head) * dim;
    kernels::GdnMmaArgs args{};
    args.q = qkv;
    args.k = qkv + keys;
    args.v = qkv + 2 * keys;
    args.log_decay = alpha;
    args.beta = beta;
    args.state = args.state_out = s;
    args.output = out;
    args.dim = dim;
    args.heads = n_head;
    args.key_heads = k_heads;
    args.rows = rows;
    args.qk_row_stride = args.v_row_stride = row;
    args.gate_row_stride = n_head;
    // Hyper's normalization already includes 1/sqrt(dim) in Q.
    args.query_scale = 1.f;
    if (!kernels::gdn_mma_supported(args) || !kernels::gdn_mma_available(dim, n_head, k_heads)) return false;
    gdn_norm_kernel<<<rows * k_heads, dim, 0, cs(stream)>>>(qkv, dim, k_heads, row, norm_eps);
    gdn_log_gates_kernel<<<grid(rows * n_head, 256), 256, 0, cs(stream)>>>(alpha, beta, dt, a, n_head, rows * n_head);
    // Preparation mutates Q/K and gates. Never run stock on these modified inputs
    // if device availability unexpectedly changes after the preflight above.
    if (!kernels::gdn_mma_try(args, stream))
        throw std::runtime_error("GDN MMA: prepared execution became unavailable");
    gdn_out_kernel<<<rows * n_head, dim, 0, cs(stream)>>>(out, z, o_norm, dim, norm_eps);
    return true;
}
#endif

void gdn_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z,
              const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream,
              float* snap, size_t stride, unsigned snaps) {
    if (dim % WARP != 0 || dim > 256) throw std::invalid_argument("gdn_step: a head of 32 to 256 values, in 32s");
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head, columns = std::min(dim, 1024 / WARP);   // a block's columns: a warp each
    gdn_norm_kernel<<<rows * k_heads, dim, 0, cs(stream)>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_kernel<<<grid(gates, 256), 256, 0, cs(stream)>>>(alpha, beta, dt, a, n_head, gates);
    const int blocks = n_head * ((dim + columns - 1) / columns), threads = columns * WARP;
    const unsigned sn = snap ? snaps : 0u;
    switch (dim / WARP) {
    case 1: gdn_state_reg_kernel<1><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, s, out, dim, n_head, k_heads,
                                                                          rows, snap, stride, sn); break;
    case 2: gdn_state_reg_kernel<2><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, s, out, dim, n_head, k_heads,
                                                                          rows, snap, stride, sn); break;
    case 4: gdn_state_reg_kernel<4><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, s, out, dim, n_head, k_heads,
                                                                          rows, snap, stride, sn); break;
    case 8: gdn_state_reg_kernel<8><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, s, out, dim, n_head, k_heads,
                                                                          rows, snap, stride, sn); break;
    default: gdn_state_kernel<<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, s, out, dim, n_head, k_heads, rows,
                                                                  snap, stride, sn);
    }
    gdn_out_kernel<<<rows * n_head, dim, 0, cs(stream)>>>(out, z, o_norm, dim, norm_eps);
}

// ============================ the layer head's Q8_0 GEMV, ROWS weight rows a block ============================
//
// native_mmvq() gives ONE output row to each block for a one-column Q8_0 product, and on sm_86 its policy picks that
// shape for every n_out >= 2048 (native_mmvq.cu, q8_0_rows1()), which is every dense projection of this model's layer
// head.  A block then walks its row's n_in / 32 activation blocks along a single dependent dp4a chain a thread: the
// layer head measures ~55 GB/s, 12 % of the card's roof (RAW/arch/qwen4/research/qwen4-ms-hunt-2026-12-09/
// 01-LAUNCH-SYNC.md, rank 1).  Note that the one-row shape was chosen from a 2-4 COLUMN benchmark (native_mmvq.cu
// line 1451); a one-column decode product has far less work a block to hide that latency with.
//
// This launch keeps that kernel's thread-to-block mapping and its PER-ROW ACCUMULATION ORDER exactly - kbx from
// tid / 4, stride 2 * WARPS * WARP / 8, the same two dp4a an activation block, the same cross-warp partials and the
// same warp tree - and adds a loop over ROWS consecutive weight rows with the activation block read ONCE into
// registers and used ROWS times.  Every output is therefore the single-row kernel's to the bit, which the parity
// test pins.  What changes is the traffic a row pays for: n_in / 32 * 36 B of activation a row becomes
// n_in / 32 * 36 / ROWS B, while the weights stay n_in / 32 * 34 B a row.
//
// The tiling is a row loop inside the block rather than a shared-memory copy of the activation because each
// activation block is visited by exactly one thread group once per block either way: the reuse that matters is
// across the block's rows, and registers hold it with no __syncthreads() and no bank-conflict walk.  What is in
// shared memory is the cross-warp reduction: (WARPS - 1) * ROWS * WARP floats, 3 KiB at eight rows where the
// one-row launch keeps 384 B.
//
// PDL (native_mmvq's programmatic dependent launch) is not used: this arm is a geometry experiment first, and its
// predecessor may have no dependency to hand it.  HYPER_QWEN4_HEAD_TILE=0 keeps the old launch byte for byte.
namespace {

struct HeadQ80Block {
    half d;
    int8_t qs[32];
};
struct HeadQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(HeadQ80Block) == 34 && alignof(HeadQ80Block) == 2, "Q8_0 is 34 bytes per 32 values");
static_assert(sizeof(HeadQ81Block) == 36 && alignof(HeadQ81Block) == 4, "Q8_1 is 36 bytes per 32 values");

constexpr int kHeadWarps = 4;          // the block native_mmvq's one-column kernel runs (WARPS there)
constexpr int kHeadBpi = 2 * kHeadWarps * WARP / 8;   // 32 activation blocks a step: SmallTraits<Q80Block, 8>::BPI

// native_mmvq.cu's load_int_b2: the GGUF's 34-byte stride leaves a block's codes two-byte aligned, so a code word is
// two 16-bit loads and a little-endian combine.
__device__ __forceinline__ int head_int2(const int8_t* p, int i32) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return int(h[2 * i32]) | (int(h[2 * i32 + 1]) << 16);
}

template<int ROWS>
__launch_bounds__(kHeadWarps * WARP, 4)
__global__ void q8_0_head_tile_kernel(const HeadQ80Block* __restrict__ w, const HeadQ81Block* __restrict__ x,
                                      float* __restrict__ y, int n_in, int n_out) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int bpr = n_in / 32;
    const int kqs = 2 * (tid % 4);
    float tmp[ROWS] = {};
    for (int kbx = tid / 4; kbx < bpr; kbx += kHeadBpi) {
        const HeadQ81Block* xb = x + kbx;   // the activation block: one read, ROWS uses
        const float d1 = __low2float(xb->ds);
        const int u0 = head_int2(xb->qs, kqs);
        const int u1 = head_int2(xb->qs, kqs + 1);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const HeadQ80Block* wr = w + std::size_t(row0 + i) * bpr + kbx;
                int sumi = HYPER_DP4A(head_int2(wr->qs, kqs), u0, 0);
                sumi = HYPER_DP4A(head_int2(wr->qs, kqs + 1), u1, sumi);
                tmp[i] += (float) wr->d * d1 * (float) sumi;   // the same expression, in the same order
            }
        }
    }
    __shared__ float partial[kHeadWarps - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < kHeadWarps - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

}  // namespace

bool q8_0_head_tile(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int rows, void* stream) {
    if (!weights || !x_q8_1 || !y || !stream || n_in <= 0 || n_out <= 0 || n_in % 32 != 0) return false;
    const auto* w = static_cast<const HeadQ80Block*>(weights);
    const auto* xq = static_cast<const HeadQ81Block*>(x_q8_1);
    const dim3 threads(WARP, kHeadWarps);
    if (rows == 8) {
        q8_0_head_tile_kernel<8><<<unsigned((n_out + 7) / 8), threads, 0, cs(stream)>>>(w, xq, y, n_in, n_out);
        return true;
    }
    if (rows == 4) {
        q8_0_head_tile_kernel<4><<<unsigned((n_out + 3) / 4), threads, 0, cs(stream)>>>(w, xq, y, n_in, n_out);
        return true;
    }
    return false;
}

// ============================ the same tile over a few tokens, weights read once ============================
//
// The one-column tile above was held to a one-row call because a multi-column call "already amortises the
// activation" in native_mmvq.  That amortises 36 B a block; it does not change the shape that costs the time:
// native_mmvq's one-row-per-block kernel reads 34 x (n_in / 32) = 2.2 KiB of weights a block at 2048 wide, so a
// thread holds ~17 B and the block's whole read is one DRAM latency deep.  At a decode window that kernel still
// runs one output row a block (the same 55 GB/s the census measured), and every token pays the whole matrix.
//
// This kernel keeps ROWS output rows a block AND walks TOKENS activation rows inside the same block, so the
// weight block is loaded once and used for every token.  A block now reads ROWS * n_in / 32 * 34 B of weights
// plus TOKENS * n_in / 32 * 36 B of activation (35 KiB at 2048 wide, 143 KiB at 8192 wide, eight rows and eight
// tokens) instead of 2.2 KiB, which is the latency the shape was missing.  The traffic is the matrix once a
// launch, not once a token: the multi-column native_mmvq path also reads it once, so this adds no bytes, only
// work a block.
//
// Every (row, token) sum keeps the one-column tile's thread-to-block mapping, kbx stride, two dp4a a block,
// cross-warp partial order and warp tree.  The tokens do not interact, and native_mmvq's multi-column kernel is
// pinned to the single-column kernel's bits (native_mmvq.cu, "every column bitwise equal"), so every output is
// the current launch's to the bit - no arithmetic moves, only where the same terms are read.
namespace {

template<int ROWS>
__launch_bounds__(kHeadWarps * WARP, 3)
__global__ void q8_0_head_tile_tokens_kernel(const HeadQ80Block* __restrict__ w, const HeadQ81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out, int tokens) {
    constexpr int kMaxTokens = 8;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int bpr = n_in / 32;
    const int kqs = 2 * (tid % 4);
    float tmp[kMaxTokens][ROWS] = {};
    for (int kbx = tid / 4; kbx < bpr; kbx += kHeadBpi) {
        float d1[kMaxTokens];
        int u0[kMaxTokens], u1[kMaxTokens];
#pragma unroll
        for (int t = 0; t < kMaxTokens; ++t) {
            if (t < tokens) {
                const HeadQ81Block* xb = x + std::size_t(t) * bpr + kbx;   // one token's block: one read
                d1[t] = __low2float(xb->ds);
                u0[t] = head_int2(xb->qs, kqs);
                u1[t] = head_int2(xb->qs, kqs + 1);
            }
        }
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const HeadQ80Block* wr = w + std::size_t(row0 + i) * bpr + kbx;
                const int w0 = head_int2(wr->qs, kqs);
                const int w1 = head_int2(wr->qs, kqs + 1);
                const float wd = (float) wr->d;
#pragma unroll
                for (int t = 0; t < kMaxTokens; ++t) {
                    if (t < tokens) {
                        int sumi = HYPER_DP4A(w0, u0[t], 0);
                        sumi = HYPER_DP4A(w1, u1[t], sumi);
                        tmp[t][i] += wd * d1[t] * (float) sumi;   // the one-column tile's expression and order
                    }
                }
            }
        }
    }
    __shared__ float partial[kHeadWarps - 1][kMaxTokens][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int t = 0; t < kMaxTokens; ++t)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][t][i][threadIdx.x] = tmp[t][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
        if (t < tokens) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                float s = tmp[t][i];
#pragma unroll
                for (int l = 0; l < kHeadWarps - 1; ++l) s += partial[l][t][i][threadIdx.x];
                s = warp_sum(s);
                if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(t) * n_out + row0 + i] = s;
            }
        }
    }
}

}  // namespace

bool q8_0_head_tile_tokens(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int rows, int tokens,
                           void* stream) {
    if (!weights || !x_q8_1 || !y || !stream || n_in <= 0 || n_out <= 0 || n_in % 32 != 0 || tokens < 2 ||
        tokens > 8)
        return false;
    const auto* w = static_cast<const HeadQ80Block*>(weights);
    const auto* xq = static_cast<const HeadQ81Block*>(x_q8_1);
    const dim3 threads(WARP, kHeadWarps);
    if (rows == 8) {
        q8_0_head_tile_tokens_kernel<8><<<unsigned((n_out + 7) / 8), threads, 0, cs(stream)>>>(w, xq, y, n_in, n_out,
                                                                                               tokens);
        return true;
    }
    if (rows == 4) {
        q8_0_head_tile_tokens_kernel<4><<<unsigned((n_out + 3) / 4), threads, 0, cs(stream)>>>(w, xq, y, n_in, n_out,
                                                                                               tokens);
        return true;
    }
    return false;
}

}  // namespace hyper
