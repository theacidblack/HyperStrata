// src/hyper/arch/qwen35/kernels/kernels.cu - see the header.  The reference for every formula is llama.cpp's graph of the model and the
// ggml ops it builds.  Where a kernel takes several tokens, blockIdx.y is the token unless it says otherwise.
#include "kernels/kernels.hpp"
#include "kernels/fwht.hpp"
#include "core/gpu_tier.hpp"
#include "kernels/dp4a.hpp"
#include "kernels/q8_1_finite.hpp"
#ifdef HYPER_GDN_MMA
#include "gdn_mma.hpp"
#include "kernels/gdn_mma_policy.hpp"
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

// A value summed over each run of `lanes` threads of a warp; lanes is a power of two.
__device__ __forceinline__ float lanes_sum(float x, int lanes) {
    for (int o = lanes / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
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
// 256 threads for 4096 values, the small norms, products and stream mixing were 2.7 of the 11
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

// A prompt batch's product with a matrix of few rows (a gate a head, a router's weights).  cuBLAS cuts such a
// product into a few blocks that each walk all of n_in: 0.44 ms for 1,024 tokens of 2,048 values and 32 outputs on
// an RTX 5090, a quarter of what Qwen3.6's recurrent layers took to read a prompt.  A block here has SMALL_TOK tokens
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

// KF-1: swiglu_clamp_rows (limit = inf, no scales) and native_quantize_q8_1 in one launch, the same values
// statement for statement: the activation is the kernel above with limit inf (fminf(x, inf) and the two clamps
// are the identity, and g/(1+expf(-g)) is silu), and the quantization is native_quantize_q8_1_kernel's rules
// (q8_1_finite.hpp) over a warp's 32 values out of the row's n.  One warp holds one 32-value block, so a block
// of 256 threads covers 8 blocks; gridDim.x blocks a row is (n/32 + 7) / 8 and threads past the row end take no
// value.  gate_up holds n gate values then n up values a row; y is n/32 Q8_1 blocks a row (36 bytes a block).
// The caller guarantees no scales, an infinite limit and n a multiple of 32, and asks only on the SiLU path.
struct Q81BlockView {
    half2 ds;
    int8_t qs[32];
};

__global__ void __launch_bounds__(256, 1) swiglu_quantize_q8_1_rows_kernel(const float* __restrict__ gate_up,
                                                                            Q81BlockView* __restrict__ y, int n) {
    const int blk = int((size_t(blockIdx.y) * gridDim.x + blockIdx.x) * 8u) + int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31u);
    const int i = blk * 32 + lane;
    if (i >= n) return;  // a partial last block: its warps take no value and write no block
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float g = row[i];
    const float xi = g / (1.0f + expf(-g)) * row[n + i];
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o, WARP));
        sum += __shfl_xor_sync(0xffffffff, sum, o, WARP);
    }
    Q81BlockView* b = y + (size_t(blockIdx.y) * (n / 32) + blk);
    b->qs[lane] = kernels::q8_1_quant(xi, kernels::q8_1_finite(amax / 127.0f), amax);
    if (lane == 0) b->ds = kernels::q8_1_ds(kernels::q8_1_finite(amax / 127.0f), sum);
}

__global__ void expert_weights_kernel(float* __restrict__ w, const float* __restrict__ scale,
                                      const int32_t* __restrict__ ids, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) w[r] *= scale[ids[r]];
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

// KF-3: head_norm_rope(K) into store_q4(K) in one launch.  A block a token and kv head (the rope kernel's
// grid): the norm and turn land in shared (the head[] the rotate pass already stages), the rotate pass runs
// in place there, and the first nb threads quantize their 32-blocks from shared serially - the same values
// in the same order as the two launches, so the cache bytes are the same to the bit.  The store row is the
// token's: pos + tok, or *at_store + tok on a recording (at_rope is the rope positions' own pointer, as
// attn_store has always passed at+1 there).  dim a multiple of 32 up to 256 (the shared head).
__global__ void head_norm_rope_store_q4_kernel(const float* __restrict__ x, int x_stride,
                                               const float* __restrict__ w, uint8_t* __restrict__ quants,
                                               half* __restrict__ scales, int dim, int heads, int n_rot,
                                               float theta_scale, const float* __restrict__ freq, long long pos,
                                               float eps, const int* __restrict__ axes, int sections,
                                               const long long* __restrict__ at_rope,
                                               const long long* __restrict__ at_store, long long store_pos,
                                               bool rotate) {
    __shared__ float part[8];
    __shared__ float head[256];
    const float* xr = x + size_t(blockIdx.x) * x_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
    const int tok = blockIdx.x / heads;
    const float own = float((at_rope ? *at_rope : pos) + tok);
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        if (i >= n_rot) {
            head[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
            continue;
        }
        const int j = i < half ? i : i - half;
        const float p = axes ? float(axes[size_t(tok) * 3 + (j % sections) % 3]) : own;
        const float turn = p * powf(theta_scale, float(j));
        const float theta = freq ? turn / freq[j] : turn;
        const float x0 = w ? xr[j] * scale * w[j] : xr[j] * scale;
        const float x1 = w ? xr[j + half] * scale * w[j + half] : xr[j + half] * scale;
        head[i] = i < half ? x0 * cosf(theta) - x1 * sinf(theta) : x0 * sinf(theta) + x1 * cosf(theta);
    }
    if (rotate) {
        __syncthreads();
        if (threadIdx.x < 32) fwht_head_warp_shared(head, dim);
    }
    __syncthreads();   // every thread's head[] values are in before the quantizers read other threads' blocks
    const int nb = dim / 32, blk = threadIdx.x;
    if (blk >= nb) return;
    const long long row = (at_store ? *at_store : store_pos) + tok;
    const int h = blockIdx.x % heads;
    const float* hv = head + blk * 32;
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = hv[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            mx = v;
        }
    }
    const float d = mx / -8;
    const float id = d ? 1.0f / d : 0.0f;
    scales[(size_t) row * (heads * nb) + h * nb + blk] = __float2half(d);
    uint8_t* qr = quants + (size_t) row * (heads * (dim / 2)) + h * (dim / 2) + blk * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float x0 = hv[j] * id;
        const float x1 = hv[j + 16] * id;
        const uint8_t xi0 = min(15, (int) (int8_t) (x0 + 8.5f));
        const uint8_t xi1 = min(15, (int) (int8_t) (x1 + 8.5f));
        qr[j] = xi0;
        qr[j] |= xi1 << 4;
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

// (QW-11: the int8 KV kernels and the m16n8k32 mma_s8 helper that served only them are deleted;
//  --kv int8/int8k is refused at the CLI parse.  q8_0, q4_0 and fp16 readers are unchanged.)
// attend_batch(): the bytes of a chunk's results, which every block of rows reads and writes once more: in the

// The tensor cores' m16n8k16 step and ldmatrix need Turing; AMD builds have neither, and the host keeps the cuBLAS
// products there (tensor_cores()).  Turing runs the step as two of k = 8 on the same registers.
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750)
#define HYPER_MMA 0
#else
#define HYPER_MMA 1
#endif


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

// KF-5: mul_sigmoid_kernel (one_gate) and axpy_kernel(add, a=1) in one launch - dst += src * sigmoid(g[row]).
// The product and the add round separately (__fmul_rn/__fadd_rn), so the values are the two launches' to the bit.
__global__ void mul_sigmoid_axpy_kernel(const float* __restrict__ src, const float* __restrict__ g,
                                        float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t at = size_t(blockIdx.y) * n + i;
    dst[at] = __fadd_rn(dst[at], __fmul_rn(src[at], sigmoid(g[blockIdx.y])));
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
// each token's input in turn: most of the time Qwen3.6's recurrent layers took to read a prompt.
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

#ifdef HYPER_GDN_MMA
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
// took 79 registers a thread on sm_70 and 71 on sm_75, more than a 1024-thread launch can have.  (KF-2: the
// kernel below is this march with the norm and gates folded into fetch; gdn_step dispatches it for the reg
// dims, and this unfused form is deleted - its only caller was that switch.)

// KF-2: gdn_state_reg_kernel with gdn_norm_kernel and gdn_gates_kernel folded into fetch(), so the decode
// chain drops two launches a layer.  Each warp norms its own head's q/k in registers - the sums in
// gdn_norm_kernel's block_sum order (one xor-tree a 32-run, the partials added in run order), so the values
// are the same to the bit - and forms its head's decay/share from the raw alpha/beta exactly as
// gdn_gates_kernel does.  qkv/alpha/beta are read, never written: no caller reads them back normed/gated
// (the next layer's projections overwrite them).  PER = dim / WARP, as the reg kernel.
template <int PER>
__global__ void __launch_bounds__(1024)
gdn_state_reg_fused_kernel(const float* __restrict__ qkv, const float* __restrict__ alpha,
                           const float* __restrict__ beta, const float* __restrict__ dt, const float* __restrict__ a,
                           float* __restrict__ s, float* __restrict__ out, int dim, int n_head, int k_heads,
                           int rows, float norm_eps, float* __restrict__ snap, size_t stride, unsigned snaps) {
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
    const float qscale = 1.0f / sqrtf(float(dim));
    // a token's inputs: its normed query/key values of this lane (the raw reads, normed here in the same
    // order gdn_norm_kernel norms them), its value of the column, its decay and share (the gated forms)
    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[size_t(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
        }
        float qs = 0.0f, ks = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qs += warp_sum(q[k] * q[k]);
            ks += warp_sum(kk[k] * kk[k]);
        }
        const float qr = sqrtf(qs + norm_eps), kr = sqrtf(ks + norm_eps);
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = q[k] / qr * qscale;
            kk[k] = kk[k] / kr;
        }
        v = x[2 * keys + size_t(h) * dim + j];
        const float g = alpha[size_t(row) * n_head + h] + dt[h];
        dc = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
        sh = sigmoid(beta[size_t(row) * n_head + h]);
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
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

// conv4_silu_kernel for a block of tokens that see each other (Clover): a token's sum adds its next three inputs
// in the block, input t + d times right[d - 1], to the causal one.  The state is read and left as it was.
__global__ void conv4_block_silu_kernel(const float* __restrict__ x, const float* __restrict__ state,
                                        const float* __restrict__ w, const float* __restrict__ right,
                                        float* __restrict__ out, int channels, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* wc = w + 4 * size_t(c);
    const float* rc = right + 3 * size_t(c);
    const float* st = state + 3 * size_t(c);
    const auto in = [&](int row) { return row < 0 ? st[3 + row] : x[size_t(row) * channels + c]; };
    for (int row = 0; row < rows; ++row) {
        float y = in(row - 3) * wc[0] + in(row - 2) * wc[1] + in(row - 1) * wc[2] + in(row) * wc[3];
        for (int d = 1; d <= 3 && row + d < rows; ++d) y += x[size_t(row + d) * channels + c] * rc[d - 1];
        out[size_t(row) * channels + c] = y * sigmoid(y);
    }
}

// A value head's weights in a block of tokens that see each other (Clover's gated delta net in a block): token
// i's softmax over the block's tokens j, by the unscaled dot product of their normed query and key times the
// head's logit scale, and over the head's recurrent state, by bias + c * log(rows / 32).  w gets rows + 1 a token
// a head, the state's last.  qkv as gdn_norm_kernel left it: its queries are scaled by 1 / sqrt(dim).  A block a
// head; the queries and keys in shared memory.
__global__ void gdn_block_weights_kernel(const float* __restrict__ qkv, const float* __restrict__ logit_scale,
                                         const float* __restrict__ hist_b, const float* __restrict__ hist_c,
                                         float* __restrict__ w, int dim, int n_head, int k_heads, int rows) {
    extern __shared__ float sh[];
    float* q = sh;                      // rows * dim
    float* k = q + size_t(rows) * dim;  // rows * dim
    float* sc = k + size_t(rows) * dim; // rows * (rows + 1)
    const int h = blockIdx.x, hk = h % k_heads, wide = rows + 1;
    const size_t keys = size_t(dim) * k_heads, row_n = 2 * keys + size_t(dim) * n_head;
    for (int at = threadIdx.x; at < rows * dim; at += blockDim.x) {
        const int r = at / dim, i = at % dim;
        const float* x = qkv + size_t(r) * row_n + size_t(hk) * dim;
        q[at] = x[i];
        k[at] = x[keys + i];
    }
    __syncthreads();
    const float scale = logit_scale[h] * sqrtf(float(dim));   // the queries' 1 / sqrt(dim) undone
    for (int at = threadIdx.x; at < rows * rows; at += blockDim.x) {
        const int i = at / rows, j = at % rows;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += q[size_t(i) * dim + d] * k[size_t(j) * dim + d];
        sc[size_t(i) * wide + j] = dot * scale;
    }
    __syncthreads();
    const float past = hist_b[h] + hist_c[h] * logf(float(rows) / 32.0f);
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        float* s = sc + size_t(i) * wide;
        s[rows] = past;
        float mx = s[0];
        for (int j = 1; j < wide; ++j) mx = fmaxf(mx, s[j]);
        float sum = 0.0f;
        for (int j = 0; j < wide; ++j) sum += s[j] = expf(s[j] - mx);
        float* o = w + (size_t(h) * rows + i) * wide;
        for (int j = 0; j < wide; ++j) o[j] = s[j] / sum;
    }
}

// The block's output before its norm, a warp a column as gdn_state_kernel: token i's read of the state, S q_i
// decayed by the token's decay, times its weight on the state, and the block's values by its weights on them.
// The state is read and left as it was.
__global__ void gdn_block_out_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                     const float* __restrict__ s, const float* __restrict__ w,
                                     float* __restrict__ out, int dim, int n_head, int k_heads, int rows) {
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, row_n = 2 * keys + d_inner;
    const float* col = s + (size_t(h) * dim + j) * dim;
    const int wide = rows + 1;
    for (int row = 0; row < rows; ++row) {
        const float* qn = qkv + size_t(row) * row_n + size_t(hk) * dim;
        float o = 0.0f;
        for (int i = lane; i < dim; i += WARP) o += col[i] * qn[i];
        o = warp_sum(o);
        if (lane != 0) continue;
        const float* wt = w + (size_t(h) * rows + row) * wide;
        float local = 0.0f;
        for (int r = 0; r < rows; ++r) local += wt[r] * qkv[size_t(r) * row_n + 2 * keys + size_t(h) * dim + j];
        out[size_t(row) * d_inner + size_t(h) * dim + j] = o * decay[size_t(row) * n_head + h] * wt[rows] + local;
    }
}

// Qwen35::route_block() on the card: a thread an expert, one block for the call's tokens.
__global__ void coreset_mask_kernel(float* __restrict__ logits, int n_expert, int n_used, int rows, float share) {
    extern __shared__ float sh[];
    float* p = sh;               // a token's probabilities before their sum divides them
    float* mass = sh + n_expert; // each expert's probability, added up over the tokens that took it
    __shared__ float part[32];
    const int e = threadIdx.x;
    mass[e] = 0.0f;
    for (int t = 0; t < rows; ++t) {
        const float s = logits[size_t(t) * n_expert + e];
        const float x = expf(s - block_max(s, part));
        const float sum = block_sum(x, part);
        p[e] = x;
        __syncthreads();
        int ahead = 0;
        for (int j = 0; j < n_expert; ++j) ahead += p[j] > x || (p[j] == x && j < e);
        if (ahead < n_used) mass[e] += x / sum;
        __syncthreads();
    }
    const float m = mass[e], total = block_sum(m, part);
    int ahead = 0;
    float before = 0.0f;
    for (int j = 0; j < n_expert; ++j) {
        const bool a = mass[j] > m || (mass[j] == m && j < e);
        ahead += a;
        before += a ? mass[j] : 0.0f;
    }
    if (ahead > 0 && before >= share * total)
        for (int t = 0; t < rows; ++t) logits[size_t(t) * n_expert + e] = -INFINITY;
}

inline cudaStream_t cs(void* stream) { return (cudaStream_t) stream; }
inline int grid(size_t n, int block) { return int((n + block - 1) / block); }

// The lane number the kernels run from here, 0 under HIP: a card running an older card's PTX has only that card's
// instructions.  Keyed on binaryVersion (the arch the loaded kernel image was compiled for), NOT ptxVersion
// (the PTX ISA version the toolkit emitted): a CUDA 13 sm_75 build reports ptxVersion 87, which resolved to
// lane 86 - int8 tensor cores on a Turing card that has none.  A pure-PTX (JIT) image reports binaryVersion 0
// and takes the portable tier, which is the correct answer for it.  (QW-2.)
int kernels_ptx() {
#if defined(__HIPCC__)
    return 0;
#else
    cudaFuncAttributes a{};
    return cudaFuncGetAttributes(&a, dequant_q4_kernel) == cudaSuccess ? a.binaryVersion : 0;
#endif
}

// Whether the tensor-core kernels run as such here: built for Turing or newer (HYPER_MMA), and not from a PTX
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

// KF-1: the host wrapper.  n a multiple of 32, rows >= 1, as the callers guarantee; the launcher is
// unconditional (the guards live at the call sites, where limit and scales are known).  Declared in
// hyper::kernels (kernels.hpp) because the engine calls it beside native_quantize_q8_1; defined qualified
// here, inside hyper's anonymous namespace by the file's usual arrangement.
void kernels::swiglu_quantize_q8_1_rows(const float* gate_up, void* y, int n, int rows, void* stream) {
    const int blocks_a_row = (n / 32 + 7) / 8;
    swiglu_quantize_q8_1_rows_kernel<<<dim3(blocks_a_row, rows), 256, 0, cs(stream)>>>(
        gate_up, static_cast<Q81BlockView*>(y), n);
}

void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream) {
    if (rows > 0) expert_weights_kernel<<<grid(rows, 256), 256, 0, cs(stream)>>>(w, scale, ids, rows);
}

// (QW-13: geglu/geglu_rows deleted - gelu_ was never set true in this folder; see experts_act().)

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

void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq,
                    const int32_t* axes, int sections, const long long* at, bool rotate) {
    head_norm_rope_kernel<<<rows * heads, dim >= 256 ? 256 : 128, 0, cs(stream)>>>(
        x, x_stride, w, y, dim, heads, n_rot, theta_scale, freq, (long long) pos, eps, axes, sections, at, rotate);
}

// KF-3: the K store's two launches (head_norm_rope into the fp32 row, store_q4 into the cache) as one.
// at_store/at_rope are the two device position pointers attn_store passes (at and at+1); either null when
// the position is host-known.  The cache row is the token's, in both forms.
void head_norm_rope_store_q4(const float* x, int x_stride, const float* w, uint8_t* quants, uint16_t* scales,
                             int dim, int heads, int n_rot, float theta_scale, int64_t pos, int rows, float eps,
                             void* stream, const float* freq, const int32_t* axes, int sections,
                             const long long* at_rope, const long long* at_store, int64_t store_pos, bool rotate) {
    if (dim % 32 != 0 || dim > 256)
        throw std::invalid_argument("head_norm_rope_store_q4: dim a multiple of 32 up to 256");
    head_norm_rope_store_q4_kernel<<<rows * heads, dim >= 256 ? 256 : 128, 0, cs(stream)>>>(
        x, x_stride, w, quants, (half*) scales, dim, heads, n_rot, theta_scale, freq, (long long) pos, eps, axes,
        sections, at_rope, at_store, (long long) store_pos, rotate);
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
        } else if (per % 8 == 0 && dim == 256) {
            if (k4) reg(attn_score_reg_kernel<8, 2, false, true>);
            else if (kq) reg(attn_score_reg_kernel<8, 2, true, false>);
            else reg(attn_score_reg_kernel<8, 2, false, false>);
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
        // blocks for most of the card's 36 multiprocessors: for Qwen3.6's two tokens they are half as many and
        // slower, for three or four tokens and for wider heads faster.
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



void attend_batch(void* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                  float* score, size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads,
                  float scale, void* stream, int window, int ring, bool whole, Kvq8 kq8, Kvq8 vq8, uint16_t* kwork,
                  uint16_t* vwork, size_t work_halves, const float* sinks, Kvq4 kq4, Kvq4 vq4) {
    const int per = n_head / kv_heads, width = kv_heads * dim;
    if ((kq8.codes && kq4.quants) || (vq8.codes && vq4.quants))
        throw std::invalid_argument("attend_batch: a cache is q8 or q4, never both");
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

// KF-5: the shared expert's epilogue as one launch (see the kernel).  One gate a row, as moe_shared's call.
void mul_sigmoid_axpy(const float* src, const float* g, float* dst, int n, int rows, void* stream) {
    for (int r = 0; r < rows; r += 65535)
        mul_sigmoid_axpy_kernel<<<dim3(grid(n, 256), std::min(65535, rows - r)), 256, 0, cs(stream)>>>(
            src + size_t(r) * n, g + r, dst + size_t(r) * n, n);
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

#ifdef HYPER_GDN_MMA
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
    const int blocks = n_head * ((dim + columns - 1) / columns), threads = columns * WARP;
    const unsigned sn = snap ? snaps : 0u;
    // KF-2: the reg-state march (dim 32/64/128/256 - this model's 128 included) folds the norm and the
    // gates into its fetch, two launches fewer a layer and the same values to the bit.  The plain-state
    // march keeps the three-launch form (its kernel reads the normed/gated buffers).
    switch (dim / WARP) {
    case 1: gdn_state_reg_fused_kernel<1><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, dt, a, s, out, dim,
                                                                              n_head, k_heads, rows, norm_eps, snap,
                                                                              stride, sn); break;
    case 2: gdn_state_reg_fused_kernel<2><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, dt, a, s, out, dim,
                                                                              n_head, k_heads, rows, norm_eps, snap,
                                                                              stride, sn); break;
    case 4: gdn_state_reg_fused_kernel<4><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, dt, a, s, out, dim,
                                                                              n_head, k_heads, rows, norm_eps, snap,
                                                                              stride, sn); break;
    case 8: gdn_state_reg_fused_kernel<8><<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, dt, a, s, out, dim,
                                                                              n_head, k_heads, rows, norm_eps, snap,
                                                                              stride, sn); break;
    default:
        gdn_norm_kernel<<<rows * k_heads, dim, 0, cs(stream)>>>(qkv, dim, k_heads, row_n, norm_eps);
        gdn_gates_kernel<<<grid(gates, 256), 256, 0, cs(stream)>>>(alpha, beta, dt, a, n_head, gates);
        gdn_state_kernel<<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, beta, s, out, dim, n_head, k_heads, rows,
                                                              snap, stride, sn);
    }
    gdn_out_kernel<<<rows * n_head, dim, 0, cs(stream)>>>(out, z, o_norm, dim, norm_eps);
}

void conv4_block_silu(const float* x, const float* state, const float* w, const float* right, float* out,
                      int channels, int rows, void* stream) {
    if (rows <= 0) return;
    conv4_block_silu_kernel<<<grid(channels, 256), 256, 0, cs(stream)>>>(x, state, w, right, out, channels, rows);
}

void gdn_block(float* qkv, float* alpha, float* beta, const float* dt, const float* a, const float* s,
               const float* z, const float* o_norm, const float* logit_scale, const float* hist_b,
               const float* hist_c, float* out, float* w, int dim, int n_head, int k_heads, int rows,
               float norm_eps, void* stream) {
    if (dim % WARP != 0 || dim > 256) throw std::invalid_argument("gdn_block: a head of 32 to 256 values, in 32s");
    const size_t shared = (2 * size_t(rows) * dim + size_t(rows) * (rows + 1)) * sizeof(float);
    if (rows < 1 || rows > 32 || shared > 48 * 1024)
        throw std::invalid_argument("gdn_block: 1 to 32 tokens whose queries and keys fit 48 KiB");
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head, columns = std::min(dim, 1024 / WARP);
    gdn_norm_kernel<<<rows * k_heads, dim, 0, cs(stream)>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_kernel<<<grid(gates, 256), 256, 0, cs(stream)>>>(alpha, beta, dt, a, n_head, gates);
    gdn_block_weights_kernel<<<n_head, 256, shared, cs(stream)>>>(qkv, logit_scale, hist_b, hist_c, w, dim, n_head,
                                                                 k_heads, rows);
    const int blocks = n_head * ((dim + columns - 1) / columns), threads = columns * WARP;
    gdn_block_out_kernel<<<blocks, threads, 0, cs(stream)>>>(qkv, alpha, s, w, out, dim, n_head, k_heads, rows);
    gdn_out_kernel<<<rows * n_head, dim, 0, cs(stream)>>>(out, z, o_norm, dim, norm_eps);
}

void coreset_mask(float* logits, int n_expert, int n_used, int rows, float share, void* stream) {
    if (n_expert % WARP != 0 || n_expert > 1024) throw std::invalid_argument("coreset_mask: 32 to 1024 experts, in 32s");
    coreset_mask_kernel<<<1, n_expert, 2 * size_t(n_expert) * sizeof(float), cs(stream)>>>(logits, n_expert, n_used,
                                                                                         rows, share);
}

}  // namespace hyper
