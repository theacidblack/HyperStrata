// src/hyper/arch/inkling2/model/inkling2.cu - the decode kernels of Inkling 2's layers (inkling2_kernels.hpp).  The reference for the math
// is llama.cpp's inkling2 graph (src/models/inkling2.cpp, inkling2-loop.cpp); the arithmetic follows upstream's
// inkling2.cu term for term.
//
// A token a block, sums in a fixed order so that a token comes out the same in any company.  The attention of one
// token reads a key or a value with a warp, its lanes side by side: ink_attend().  A q4_0 row is expanded into a
// small fp16 workspace in shared memory before that read, so the lane math is the fp16 lane's.
#include "inkling2_kernels.hpp"

#include "kernels/fwht.hpp"
#include "kernels/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace hyper {
namespace {

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

constexpr int WARP = 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
    x = warp_max(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

// ---- the mix over the residual streams ----

constexpr int kQueries = 4;
constexpr int kMixThreads = 1024;
constexpr int kMixSums = 1 + kQueries;   // a state's sum of squares, and its product with each query

struct MixArgs {
    const float* s[InkStates::kMax];
    int n;
    const float* query;
    int nq;
    float* out[kQueries];
};

// A token a block.  A thread has every kMixThreads-th value of the row and reads each query's and each state's
// once: the states' squares and their products with the queries are summed over the warp, then over the warps in
// their order.
template <int NS, int NQ>
__device__ __forceinline__ void mix_row(const MixArgs& a, int n_embd) {
    __shared__ float part[InkStates::kMax * kMixSums][kMixThreads / WARP];
    __shared__ float whole[InkStates::kMax * kMixSums];
    __shared__ float coef[InkStates::kMax * kQueries];
    const size_t row = size_t(blockIdx.x) * n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int k = 0; k < 1 + NQ; ++k) sum[s][k] = 0.0f;
    }
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float q[NQ];
#pragma unroll
        for (int j = 0; j < NQ; ++j) q[j] = a.query[size_t(j) * n_embd + i];
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            const float v = a.s[s][row + i];
            sum[s][0] += v * v;
#pragma unroll
            for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * q[j];
        }
    }
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int k = 0; k < 1 + NQ; ++k) {
            const float w = warp_sum(sum[s][k]);
            if (lane == 0) part[s * kMixSums + k][warp] = w;
        }
    }
    __syncthreads();
    if (tid < NS * kMixSums && tid % kMixSums <= NQ) {
        float t = 0.0f;
        for (int w = 0; w < kMixThreads / WARP; ++w) t += part[tid][w];
        whole[tid] = t;
    }
    __syncthreads();
    if (tid < NQ) {
        const int j = tid;
        const float sc = 1.0f / sqrtf((float) n_embd);
        float v[NS], inv[NS];
        float m = -INFINITY;
        for (int s = 0; s < NS; ++s) {
            inv[s] = 1.0f / sqrtf(whole[s * kMixSums] / (float) n_embd + 1e-6f);
            v[s] = whole[s * kMixSums + 1 + j] * inv[s] * sc;
            m = fmaxf(m, v[s]);
        }
        float total = 0.0f;
        for (int s = 0; s < NS; ++s) {
            v[s] = expf(v[s] - m);
            total += v[s];
        }
        for (int s = 0; s < NS; ++s) coef[s * kQueries + j] = v[s] / total * inv[s];
    }
    __syncthreads();
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float x[NS];
#pragma unroll
        for (int s = 0; s < NS; ++s) x[s] = a.s[s][row + i];
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < NS; ++s) acc += coef[s * kQueries + j] * x[s];
            a.out[j][row + i] = acc;
        }
    }
}

template <int NS, int NQ>
__global__ void __launch_bounds__(kMixThreads) ink_mix_kernel(MixArgs a, int n_embd) {
    mix_row<NS, NQ>(a, n_embd);
}

template <int NS>
void launch_mix_nq(int nq, dim3 g, cudaStream_t s, const MixArgs& a, int n_embd) {
    switch (nq) {
        case 1: ink_mix_kernel<NS, 1><<<g, kMixThreads, 0, s>>>(a, n_embd); break;
        case 2: ink_mix_kernel<NS, 2><<<g, kMixThreads, 0, s>>>(a, n_embd); break;
        case 3: ink_mix_kernel<NS, 3><<<g, kMixThreads, 0, s>>>(a, n_embd); break;
        default: ink_mix_kernel<NS, 4><<<g, kMixThreads, 0, s>>>(a, n_embd); break;
    }
}

// ---- the loop controllers ----

constexpr int kCatThreads = 256;

__device__ __forceinline__ float cat_scale(float sum, int n_embd) {
    return 1.0f / sqrtf(sum / (float) n_embd + 1e-6f);
}

__global__ void ink_cat_norm_kernel(const float* __restrict__ cur, const float* __restrict__ msg,
                                    float* __restrict__ out, int n_embd, int nrows) {
    __shared__ float part[kCatThreads / WARP];
    const size_t row = size_t(blockIdx.x) * n_embd;
    const int tid = threadIdx.x;
    float a = 0.0f, b = 0.0f;
    for (int i = tid; i < n_embd; i += kCatThreads) {
        a += cur[row + i] * cur[row + i];
        b += msg[row + i] * msg[row + i];
    }
    const float ia = cat_scale(block_sum(a, part), n_embd);
    const float ib = cat_scale(block_sum(b, part), n_embd);
    for (int i = tid; i < n_embd; i += blockDim.x) {
        out[2 * row + i] = cur[row + i] * ia;
        out[2 * row + n_embd + i] = msg[row + i] * ib;
    }
}

__global__ void ink_gate_kernel(const float* __restrict__ cur, const float* __restrict__ msg,
                                const float* __restrict__ gain, const float* __restrict__ forget,
                                float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = cur[i];
    out[i] = c - tanhf(forget[i]) * c + tanhf(gain[i]) * msg[i];
}

// ---- the short convolutions ----

__device__ __forceinline__ float conv_value(const float* x, const float* state, const float* __restrict__ w,
                                            const float* dyn, int channels, int heads, int taps, int t, int c,
                                            float norm) {
    float past[8];   // past[k]: the input k tokens back
    for (int k = 0; k < taps; ++k) {
        const int u = t - k;
        past[k] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(taps - 1 + u) * channels + c];
    }
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[size_t(c) * taps + j];
    if (dyn) {
        const int head = c / (channels / heads);
        const float* d = dyn + (size_t(t) * heads + head) * taps;
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
    }
    return (past[0] + acc) * norm;
}

__device__ __forceinline__ void conv_state_at(const float* x, float* state, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        state[size_t(k) * channels + c] =
            u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// The state after the first `rows` tokens, from the state before the call into out, which may be elsewhere.
__device__ __forceinline__ void conv_state_into(const float* x, const float* state, float* out, int channels, int taps,
                                                int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        out[size_t(k) * channels + c] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

__global__ void ink_conv_kernel(const float* __restrict__ x, const float* __restrict__ state,
                                const float* __restrict__ w, const float* __restrict__ dyn, float* __restrict__ out,
                                int channels, int heads, int taps, int rows, float norm, float* __restrict__ snap,
                                size_t snap_stride, unsigned snap_bits) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * channels) return;
    const int t = (int) (idx / channels), c = (int) (idx % channels);
    out[idx] = conv_value(x, state, w, dyn, channels, heads, taps, t, c, norm);
    // One row: the thread that reads this channel's state also writes it, so the state kernel's work is
    // here.  The snapshot of a window's token comes before the write, as the separate launch ordered it.
    // Prompt rows keep the state kernel; their snapshots read the state before the call.
    if (rows == 1 && (snap_bits & ~1u) == 0) {
        if (snap && (snap_bits & 1u)) conv_state_into(x, state, snap, channels, taps, rows, c);
        conv_state_at(x, const_cast<float*>(state), channels, taps, rows, c);
    }
}

__global__ void ink_conv2_kernel(const float* __restrict__ x0, float* __restrict__ state0,
                                 const float* __restrict__ w0, const float* __restrict__ dyn0,
                                 float* __restrict__ out0, const float* __restrict__ x1,
                                 float* __restrict__ state1, const float* __restrict__ w1,
                                 const float* __restrict__ dyn1, float* __restrict__ out1, int channels, int heads,
                                 int taps, int rows, float norm, float* __restrict__ snap0,
                                 float* __restrict__ snap1, unsigned snap_bits) {
    const int half = rows * channels;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * half) return;
    const bool second = i >= half;
    if (second) i -= half;
    const int t = i / channels, c = i % channels;
    // One row: the thread that reads a channel's state writes it, and a window's snapshot comes first, as the
    // separate state launch ordered it.  Other row counts are the caller's two ink_conv() calls.
    if (!second) {
        out0[i] = conv_value(x0, state0, w0, dyn0, channels, heads, taps, t, c, norm);
        if (rows == 1 && (snap_bits & ~1u) == 0) {
            if (snap0 && (snap_bits & 1u)) conv_state_into(x0, state0, snap0, channels, taps, rows, c);
            conv_state_at(x0, state0, channels, taps, rows, c);
        }
    } else {
        out1[i] = conv_value(x1, state1, w1, dyn1, channels, heads, taps, t, c, norm);
        if (rows == 1 && (snap_bits & ~1u) == 0) {
            if (snap1 && (snap_bits & 1u)) conv_state_into(x1, state1, snap1, channels, taps, rows, c);
            conv_state_at(x1, state1, channels, taps, rows, c);
        }
    }
}

__global__ void ink_conv_state_kernel(const float* __restrict__ x, float* state, int channels, int taps, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    conv_state_at(x, state, channels, taps, rows, c);
}

// The state after each token of the call that bits names (bit t: after token t), the j-th such state at
// snap + j * stride.  Before ink_conv_state_kernel, which overwrites the state.
__global__ void ink_conv_snaps_kernel(const float* x, const float* state, float* snap, size_t stride, unsigned bits,
                                      int channels, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int j = 0;
    for (unsigned b = bits; b; b &= b - 1, ++j)
        conv_state_into(x, state, snap + (size_t) j * stride, channels, taps, __ffs(b), c);
}

__global__ void ink_conv_add_kernel(const float* x, float* state, const float* __restrict__ w,
                                    float* __restrict__ out, float* acc, float* keep, float a, int mode, int channels,
                                    int taps, float norm) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float y = conv_value(x, state, w, nullptr, channels, 1, taps, 0, c, norm);
    out[c] = y;
    conv_state_at(x, state, channels, taps, 1, c);
    if (mode == 0) {
        acc[c] = acc[c] + y * a;
    } else {
        if (mode == 1) keep[c] = acc[c];
        acc[c] = y;
    }
}

// ---- the clips, the head RMS, the soft cap ----

__device__ __forceinline__ void clip_head(float* v, const float* __restrict__ sc, float thr, int dim, float alpha,
                                          float floor_, long long p, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float y = sc ? v[i] * sc[i] : v[i];
        ss += y * y;
    }
    const float tot = block_sum(ss, part);
    float f = fminf(thr / (sqrtf(tot) + 1e-6f), 1.0f);
    if (alpha > 0.0f) f *= 1.0f + alpha * logf(fmaxf(1.0f, (float) (p + 1) / floor_));
    for (int i = tid; i < dim; i += blockDim.x) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
}

__device__ __forceinline__ void rms_head(float* v, int dim, float eps, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss += v[i] * v[i];
    const float f = 1.0f / sqrtf(block_sum(ss, part) / (float) dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) v[i] *= f;
}

// Three RMS norms, one input after the other, with rms_norm_kernel's sums and block size: the same values
// the three separate launches made.  A row a block.
__global__ void ink_norm3_kernel(const float* __restrict__ x0, const float* __restrict__ w0,
                                 const float* __restrict__ x1, const float* __restrict__ w1,
                                 const float* __restrict__ x2, const float* __restrict__ w2, float* __restrict__ y0,
                                 float* __restrict__ y1, float* __restrict__ y2, int n, float eps) {
    __shared__ float part[32];
    const float* xs[3] = {x0, x1, x2};
    const float* ws[3] = {w0, w1, w2};
    float* ys[3] = {y0, y1, y2};
    const size_t at = size_t(blockIdx.x) * n;
    for (int j = 0; j < 3; ++j) {
        const float* xr = xs[j] + at;
        float* yr = ys[j] + at;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
        const float scale = 1.0f / sqrtf(block_sum(ss, part) / float(n) + eps);
        for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = ws[j] ? xr[i] * scale * ws[j][i] : xr[i] * scale;
    }
}

// The four post-attention passes, one head a block: the query's clip (and rotation), the key's clip, the
// value's head RMS and the relative values' clip.  Every block calls clip_head() or rms_head() at the same
// block size the separate launches did, so every value is the one they made.
__global__ void ink_post_kernel(InkPost p) {
    __shared__ float part[128 / WARP];
    __shared__ float hd[256], sc[256];   // the query's rotation, --kv-rotate
    const int nq = p.rows * p.n_head, nk = p.rows * p.n_kv;
    const int b = blockIdx.x;
    if (b < nq) {
        const int row = b / p.n_head, head = b % p.n_head;
        float* base = p.q + (size_t(row) * p.n_head + head) * p.dim;
        clip_head(base, p.q_scale ? p.q_scale + size_t(head) * p.dim : nullptr, p.qk_thr, p.dim, p.alpha, p.floor,
                  p.at ? p.at[2 * row] : p.pos + row, part);
        if (p.rotate) {
            __syncthreads();
            for (int i = threadIdx.x; i < p.dim; i += blockDim.x) hd[i] = base[i];
            __syncthreads();
            fwht_head_shared(hd, sc, p.dim);
            for (int i = threadIdx.x; i < p.dim; i += blockDim.x) base[i] = hd[i];
        }
        return;
    }
    if (b < nq + nk) {
        const int i = b - nq, row = i / p.n_kv, head = i % p.n_kv;
        float* base = p.k + (size_t(row) * p.n_kv + head) * p.dim;
        clip_head(base, nullptr, p.qk_thr, p.dim, 0.0f, 1.0f, p.at ? p.at[2 * row] : p.pos + row, part);
        return;
    }
    if (b < nq + 2 * nk) {
        const int i = b - nq - nk, row = i / p.n_kv, head = i % p.n_kv;
        rms_head(p.v + (size_t(row) * p.n_kv + head) * p.dim, p.dim, p.rms_eps, part);
        return;
    }
    const int i = b - nq - 2 * nk, row = i / p.n_head, head = i % p.n_head;
    clip_head(p.r + (size_t(row) * p.n_head + head) * p.n_rel,
              p.r_scale ? p.r_scale + size_t(head) * p.n_rel : nullptr, p.rel_thr, p.n_rel, p.alpha, p.floor,
              p.at ? p.at[2 * row] : p.pos + row, part);
}


__global__ void ink_softcap_kernel(float* logits, int n_keep, int n_all, int rows, float cap) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * n_all) return;
    logits[idx] = (int) (idx % n_all) < n_keep ? (cap > 0.0f ? cap * tanhf(logits[idx] / cap) : logits[idx])
                                               : -INFINITY;
}

// ---- the q4_0 cache store, both sides in one launch ----

// The per-block math is store_q4_kernel's (kernels.cu:478-509), which is quantize_row_q4_0_ref's: d = max / -8
// with the signed extreme (d may be negative, stored as is), truncation with an upper clamp only, and values j
// and j + 16 in byte j's nibbles.  K and V go out in one grid: a block past the K half writes V, so a layer
// costs one launch for both sides instead of two.
__global__ void ink_store_kv_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                    uint8_t* __restrict__ kq, __half* __restrict__ ks,
                                    uint8_t* __restrict__ vq, __half* __restrict__ vs,
                                    int n, int rows, int nb, int ring, long long pos,
                                    const long long* __restrict__ at) {
    const int all = nb * rows;
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= 2 * all) return;
    const bool is_v = gb >= all;
    const int g = is_v ? gb - all : gb;
    const int trow = g / nb, blk = g % nb;
    const long long row = at ? (ring > 0 ? (*at + trow) % ring : *at + trow)
                             : (ring > 0 ? (pos + trow) % ring : pos + trow);
    const float* xr = (is_v ? v : k) + (size_t) trow * n + blk * 32;
    uint8_t* qr = (is_v ? vq : kq) + (size_t) row * (n / 2) + blk * 16;
    __half* sr = (is_v ? vs : ks) + (size_t) row * nb + blk;
    float amax = 0.0f;   // the largest |v|, and the value that has it
    float max = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float x = xr[j];
        if (amax < fabsf(x)) {
            amax = fabsf(x);
            max = x;
        }
    }
    const float d = max / -8;
    const float id = d ? 1.0f / d : 0.0f;
    *sr = __float2half(d);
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

// ---- SiTU, the routed experts' activation ----

__device__ __forceinline__ float2 situ_scales(const ExpertScales& s, int row) {
    if (!s.gate && !s.up) return make_float2(1.0f, 1.0f);
    const int e = s.ids ? s.ids[row] : s.e[row];
    return make_float2(s.gate ? s.gate[e] : 1.0f, s.up ? s.up[e] : 1.0f);
}

__global__ void situ_rows_kernel(const float* gate_up, float* __restrict__ out, int n, float beta, float lb,
                                 ExpertScales s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = situ_scales(s, blockIdx.y);
    const float g = row[i] * sc.x;
    float u = row[n + i] * sc.y;
    if (lb > 0.0f) u = lb * tanhf(u / lb);
    out[size_t(blockIdx.y) * n + i] = beta * tanhf(g / beta) / (1.0f + expf(-g)) * u;
}

// ---- the attention ----

constexpr int kAttnThreads = 1024;
constexpr int kMaxPer = 4;
constexpr int kLaneHalves = 4;
constexpr int kScoreWarps = 8;
constexpr int kScoreKeys = 4;
constexpr int kValueKeys = 8;
constexpr int kValueWarps = 24;   // its sums and the row workspace fit 48 KiB together
constexpr size_t kValueShared = size_t(36) << 10;
static_assert(kMaxPer * kValueKeys <= 32, "a warp's weights are a lane each");

// The fused read: a lane's `n` values of a q4_0 row's head g, straight from the nibbles.  dev's proven arithmetic
// (kernels.cu's attn_split_kernel) and block order: ggml Q4_0, values j and j + 16 share byte j as its low
// and high nibbles; g * dim is a multiple of 32, so the lane's values lie in one 32-value block, byte
// (off >> 5) * 16 + ((off & 31) & 15), scale scales[(row * n_kv + g) * (dim / 32) + off / 32], and
// value = (nibble - 8) * scale.  off is the lane's first value within the head.
__device__ __forceinline__ void q4_lane(const Kvq4& c, long long row, int n_kv, int dim, int g, int lane, int n,
                                        float* out) {
    const int width = n_kv * dim;
    const int off = lane * n;
    const uint8_t* q = c.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (dim / 2);
    const __half* sc = (const __half*) c.scales + (size_t) row * (size_t) (width / 32) + (size_t) g * (dim / 32);
    const uint8_t* b = q + (off >> 5) * 16 + ((off & 31) & 15);
    const float s = __half2float(sc[off / 32]);
    const bool hi = (off & 31) >= 16;
#pragma unroll
    for (int j = 0; j < kLaneHalves; ++j)
        out[j] = j < n ? ((float) (hi ? (b[j] >> 4) : (b[j] & 15)) - 8.f) * s : 0.0f;
}

// The same four values as q4_lane() at DIM 128, read with one 32-bit load: a lane's first value is off = 4 * lane,
// a multiple of 4, so off & 15 is 0, 4, 8 or 12 and the four bytes of q4_lane() lie in one 16-byte half-block,
// beginning 4-byte aligned (the row base is a multiple of 64 bytes a head, and the arena at least 256-byte aligned).
// The model's scale is still one __half a 32-value block; byte j is (w >> (8 * j)) & 0xff on a little-endian card.
__device__ __forceinline__ void q4_lane32(const Kvq4& c, long long row, int n_kv, int dim, int g, int lane, float* out) {
    const int width = n_kv * dim;
    const int off = lane * kLaneHalves;
    const uint8_t* q = c.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (dim / 2);
    const __half* sc = (const __half*) c.scales + (size_t) row * (size_t) (width / 32) + (size_t) g * (dim / 32);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(q + (off >> 5) * 16 + ((off & 31) & 15));
    const float s = __half2float(sc[off / 32]);
    const bool hi = (off & 31) >= 16;
#pragma unroll
    for (int j = 0; j < kLaneHalves; ++j) {
        const unsigned byte = (w >> (8 * j)) & 0xffu;
        out[j] = ((float) (hi ? (byte >> 4) : (byte & 15u)) - 8.f) * s;
    }
}

// The debug check's scalar reference: value `i` of a q4_0 row's head g, one value at a time, its byte and scale
// looked up from the value's index instead of q4_lane()'s per-lane block arithmetic.  In register: no copy.
__device__ __forceinline__ float q4_ref(const Kvq4& c, long long row, int n_kv, int dim, int g, int i) {
    const int width = n_kv * dim, v = g * dim + i, b = v >> 5;
    const uint8_t byte = c.quants[(size_t) row * (size_t) (width / 2) + (size_t) b * 16 + (size_t) (v & 15)];
    const float s = __half2float(((const __half*) c.scales)[(size_t) row * (size_t) (width / 32) + (size_t) b]);
    return (float) (((v & 16) ? (byte >> 4) : (byte & 15)) - 8) * s;
}

// One lane's `n` values of a key or value row's head g, in the cache's format.  q4_0 is the fused nibble read
// above; q8_0 is a code a value times its 32-value block's scale, and fp16 the half itself.  The layouts are the
// stores': codes back to back along a row with the scales in their own plane, halves in `quants`.  `n` values a
// lane never straddle a block boundary at 4 or 8 values (a head starts on one: g * dim is a multiple of 32).
__device__ __forceinline__ void kv_lane(const Kvq4& c, InkKvFmt fmt, long long row, int n_kv, int dim, int g, int lane,
                                        int n, float* out) {
    if (fmt == InkKvFmt::kQ4_0) {
        q4_lane(c, row, n_kv, dim, g, lane, n, out);
        return;
    }
    const int width = n_kv * dim;
    const int off = lane * n;
    const size_t base = (size_t) row * (size_t) width + (size_t) g * dim + (size_t) off;
    if (fmt == InkKvFmt::kQ8_0) {
        const int8_t* q = (const int8_t*) c.quants;
        const __half* sc = (const __half*) c.scales;
        const size_t sb = (size_t) row * (size_t) (width / 32) + (size_t) (g * dim) / 32;
#pragma unroll
        for (int j = 0; j < kLaneHalves; ++j)
            out[j] = j < n ? (float) q[base + j] * __half2float(sc[sb + (size_t) (off + j) / 32]) : 0.0f;
        return;
    }
    const __half* h = (const __half*) c.quants;
#pragma unroll
    for (int j = 0; j < kLaneHalves; ++j) out[j] = j < n ? __half2float(h[base + j]) : 0.0f;
}

// One value of a key or value row's head g in a cache that is not q4_0, looked up from the value's index: a q8_0
// code times its 32-value block's scale, or the fp16 half itself.  Exact: a block of 32 values carries the one scale,
// so the value at i has no other term, and the code plane (a byte a value) and the scale plane (a half a block) are
// read wherever the row lies.  The value is one float, not a lane: the batch kernel calls this a value at a time.
// q4_0 keeps its fused nibble read, q4_lane(), and its staged expansion.
__device__ __forceinline__ float kv_val(const Kvq4& c, InkKvFmt fmt, long long row, int n_kv, int dim, int g, int i) {
    const int width = n_kv * dim, v = g * dim + i;
    if (fmt == InkKvFmt::kQ8_0)
        return (float) ((const int8_t*) c.quants)[(size_t) row * (size_t) width + (size_t) v] *
               __half2float(((const __half*) c.scales)[(size_t) row * (size_t) (width / 32) + (size_t) (v >> 5)]);
    return __half2float(((const __half*) c.quants)[(size_t) row * (size_t) width + (size_t) v]);
}

// The scalar reference for the debug check, in the cache's format (q4_0's is q4_ref(), the others' kv_val()).
__device__ __forceinline__ float kv_ref(const Kvq4& c, InkKvFmt fmt, long long row, int n_kv, int dim, int g, int i) {
    if (fmt == InkKvFmt::kQ4_0) return q4_ref(c, row, n_kv, dim, g, i);
    return kv_val(c, fmt, row, n_kv, dim, g, i);
}

// The debug check's one site: the largest |diff| and the count of its values, into a.check (the 3 maxima, then the
// 3 counts at check + 4 as unsigned long long).
__device__ __forceinline__ void q4_ck_add(float* check, int idx, float diff, unsigned long long count) {
    atomicMax(reinterpret_cast<int*>(&check[idx]), __float_as_int(diff));
    atomicAdd(reinterpret_cast<unsigned long long*>(check + 4) + idx, count);
}

// The lane read the decode kernels make.  q4_0 is a compile-time choice, so its run keeps exactly the fused nibble
// lane of q4_lane() and pays nothing for the other two formats: the format test is not in the key loop.
template <bool Q4>
__device__ __forceinline__ void kv_lane_q4(const Kvq4& c, InkKvFmt fmt, long long row, int n_kv, int dim, int g,
                                           int lane, int n, float* out) {
    if (Q4) q4_lane(c, row, n_kv, dim, g, lane, n, out);
    else kv_lane(c, fmt, row, n_kv, dim, g, lane, n, out);
}

// The scores of a token's heads on one key head (blockIdx.x) against a block of keys (blockIdx.y).  A warp has
// kScoreKeys keys, one at a time: its lanes read the key side by side, once for all of the group's heads, and their
// products with the queries are summed across the warp.  The bias's products are the first n_rel lanes'.
// t0 is the launch's first token among the call's, nk_max the scores a head has room for.
// Q4 rows are read in place by q4_lane().  CHECK (debug, INKLING2_Q4_CHECK=1): the same value from q4_ref() beside
// the lane, compared and reported; the model keeps the fused lane's.
template <bool CHECK, bool Q4>
__global__ void ink_score_kernel(InkAttn a, int t0, int nk_max) {
    __shared__ float qs[kMaxPer * 128];
    __shared__ float rs[kMaxPer * 32];
    __shared__ float sinks[kMaxPer];
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    if ((int) (blockIdx.y * kScoreWarps * kScoreKeys) >= nk) return;   // (the whole block)
    const size_t head0 = size_t(t) * a.n_head + size_t(g) * per;       // the group's heads lie together
    for (int i = tid; i < per * a.dim; i += blockDim.x) qs[i] = a.q[head0 * a.dim + i] * a.scale;
    for (int i = tid; i < per * a.n_rel; i += blockDim.x) rs[i] = a.r[head0 * a.n_rel + i];
    if (tid < per) sinks[tid] = a.sink[head0 + tid];
    __syncthreads();
    const int j0 = (blockIdx.y * kScoreWarps + warp) * kScoreKeys, j1 = j0 + kScoreKeys < nk ? j0 + kScoreKeys : nk;
    if (j0 >= nk) return;   // (a whole warp)
    float q[kMaxPer][kLaneHalves], r[kMaxPer];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) q[hp][c] = hp < per && c < lh ? qs[hp * a.dim + lane * lh + c] : 0.0f;
        r[hp] = hp < per && lane < a.n_rel ? rs[hp * a.n_rel + lane] : 0.0f;
    }
    float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
    // the warp's keys and their bias values first, so that their reads are on their way together
    float k[kScoreKeys][kLaneHalves], rb[kScoreKeys];
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
#pragma unroll
    for (int u = 0; u < kScoreKeys; ++u) {
        if (j0 + u < j1) {
            kv_lane_q4<Q4>(a.keys, a.fmt, row, a.n_kv, a.dim, g, lane, lh, k[u]);
            if (CHECK) {   // DEBUG: the scalar reference beside the fused lane
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c)
                    if (c < lh) m = fmaxf(m, fabsf(kv_ref(a.keys, a.fmt, row, a.n_kv, a.dim, g, lane * lh + c) - k[u][c]));
                m = warp_max(m);
                if (lane == 0) q4_ck_add(a.check, 0, m, (unsigned long long) (WARP * lh));
            }
            const long long dist = p - (lo + j0 + u);
            rb[u] = lane < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + lane] : 0.0f;
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kScoreKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    float d = rb[u] * r[hp];
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) d += q[hp][c] * k[u][c];
                    d = warp_sum(d);
                    if (lane == 0) s[size_t(hp) * nk_max + j0 + u] = d - sinks[hp];
                }
            }
        }
    }
}

// A token's head a block: the scores' softmax with its extra term of score 0.  The scores become the weights'
// numerators (exp against the largest), and norm gets what they are divided by, a token's head each.
__global__ void ink_softmax_kernel(InkAttn a, int t0, int nk_max, float* norm) {
    __shared__ float part[kAttnThreads / WARP];
    const int tt = blockIdx.x / a.n_head, h = blockIdx.x % a.n_head, t = t0 + tt, tid = threadIdx.x;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    float* s = a.score + (size_t(tt) * a.n_head + h) * nk_max;
    float m = -INFINITY;
    for (int j = tid; j < nk; j += blockDim.x) m = fmaxf(m, s[j]);
    m = fmaxf(block_max(m, part), 0.0f);
    float sum = 0.0f;
    for (int j = tid; j < nk; j += blockDim.x) {
        s[j] = expf(s[j] - m);
        sum += s[j];
    }
    sum = block_sum(sum, part);
    if (tid == 0) norm[blockIdx.x] = sum + expf(-m);
}

// The values' sums under the weights for a token's heads on one key head (blockIdx.x), a block of keys
// (blockIdx.y), into parts: `dim` values a head and a block.  A warp has kValueKeys values, one at a time, read as
// the score kernel reads a key; a lane holds one of the warp's weights, a head and a key each.  The warps' sums are
// added in their order.  Q4 rows are read in place by q4_lane().  CHECK (debug): q4_ref() beside it.
template <bool CHECK, bool Q4>
__global__ void __launch_bounds__(1024) ink_value_kernel(InkAttn a, int t0, int nk_max, float* parts, int n_parts) {
    extern __shared__ float sums[];   // a warp's, a head of the group: dim
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x / 32;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    const int j0 = (blockIdx.y * warps + warp) * kValueKeys, j1 = j0 + kValueKeys < nk ? j0 + kValueKeys : nk;
    const size_t head0 = size_t(tt) * a.n_head + size_t(g) * per;
    const float* s = a.score + head0 * nk_max;
    const int mine = j0 + lane % kValueKeys;   // the key of this lane's weight, for head lane / kValueKeys
    const float weight = lane < per * kValueKeys && mine < nk ? s[size_t(lane / kValueKeys) * nk_max + mine] : 0.0f;
    float acc[kMaxPer][kLaneHalves];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] = 0.0f;
    }
    // the warp's values first, so that their reads are on their way together; then each in its turn
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
    float v[kValueKeys][kLaneHalves];
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
            kv_lane_q4<Q4>(a.vals, a.fmt, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            if (CHECK) {   // DEBUG: the scalar reference beside the fused lane
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c)
                    if (c < lh) m = fmaxf(m, fabsf(kv_ref(a.vals, a.fmt, row, a.n_kv, a.dim, g, lane * lh + c) - v[u][c]));
                m = warp_max(m);
                if (lane == 0) q4_ck_add(a.check, 1, m, (unsigned long long) (WARP * lh));
            }
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    const float w = __shfl_sync(0xffffffff, weight, hp * kValueKeys + u, WARP);
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] += w * v[u][c];
                }
            }
        }
    }
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) {
            if (hp < per && c < lh) sums[(size_t(warp) * per + hp) * a.dim + lane * lh + c] = acc[hp][c];
        }
    }
    __syncthreads();
    for (int e = tid; e < per * a.dim; e += blockDim.x) {   // value e % dim of head e / dim
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += sums[size_t(w) * per * a.dim + e];
        parts[((head0 + e / a.dim) * n_parts + blockIdx.y) * a.dim + e % a.dim] = total;
    }
}

// A token's head a block: its parts added in their order, over its softmax's norm.
__global__ void ink_join_kernel(InkAttn a, int t0, const float* parts, int n_parts, const float* norm) {
    const int tt = blockIdx.x / a.n_head, h = blockIdx.x % a.n_head, t = t0 + tt;
    const float inv = 1.0f / norm[blockIdx.x];
    const float* pt = parts + size_t(blockIdx.x) * n_parts * a.dim;
    const bool gate_on = a.gate && !a.rotate;   // a rotated result is un-rotated and gated by the caller
    for (int i = threadIdx.x; i < a.dim; i += blockDim.x) {
        float total = 0.0f;
        for (int k = 0; k < n_parts; ++k) total += pt[size_t(k) * a.dim + i];
        const size_t at = (size_t(t) * a.n_head + h) * a.dim + i;
        float v = total * inv;
        if (gate_on) v *= 1.0f / (1.0f + expf(-a.gate[at]));
        a.out[at] = v;
    }
}

// ---- the split-over-KV decode attention (INKLING2_ATTN_SPLIT=1) ----
//
// One block a (split, key head, token): a warp reads its split's keys of one key head once, scores them for the key
// head's G query heads, and keeps the running max, the weight sum and the value sums of its own online softmax.
// kSplitS blocks thus read a token's keys in parallel and one merge pass combines them.  The partial sums go to
// a.score: part[((t * n_head + h) * kSplitS + s) * (dim + 2) + v], t the token's index in the chunk, v the values,
// then m (the local max score) and l (the local weight sum).  The softmax's extra term of score 0 belongs to the
// merge, which starts its max at 0.
constexpr int kSplitS = 8;
constexpr int kSplitTile = 128;

template <int DIM, int G, bool CHECK>
__global__ void __launch_bounds__(WARP) ink_attn_split_kernel(InkAttn a, int t0) {
    constexpr int VPL = DIM / WARP;   // a lane's values: four, the width q4_lane32() reads in one load
    static_assert(DIM == 128 && VPL == kLaneHalves, "the split path's q4 read is the four-byte lane of 128 values");
    __shared__ float e[G][kSplitTile];
    const int s = blockIdx.x, g = blockIdx.y, tt = blockIdx.z, t = t0 + tt, lane = threadIdx.x;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    // The host tier's chunk bound (key_lo >= 0): this launch reads only [key_lo, key_hi), intersected
    // with the window and causality - the fold's merge combines the chunks. Unbounded: today's derivation.
    const long long win_lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const long long lo = a.key_lo >= 0 ? (a.key_lo > win_lo ? a.key_lo : win_lo) : win_lo;
    const long long hi = a.key_lo >= 0 ? (a.key_hi < p + 1 ? a.key_hi : p + 1) : p + 1;
    const int nk = (int) (hi - lo > 0 ? hi - lo : 0);
    const long long n0 = lo + (long long) s * nk / kSplitS;             // this split's keys, [n0, n1);
    const long long n1 = lo + (long long) (s + 1) * nk / kSplitS;       // empty when nk < kSplitS
    const size_t head0 = size_t(t) * a.n_head + size_t(g) * G;          // the group's heads lie together
    float qv[G][VPL], rv[G], snk[G];
#pragma unroll
    for (int w = 0; w < G; ++w) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) qv[w][j] = a.q[(head0 + w) * DIM + lane * VPL + j] * a.scale;
        rv[w] = lane < a.n_rel ? a.r[(head0 + w) * a.n_rel + lane] : 0.0f;
        snk[w] = a.sink[head0 + w];
    }
    float acc[G][VPL], m[G], l[G], now[G];
#pragma unroll
    for (int w = 0; w < G; ++w) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[w][j] = 0.0f;
        m[w] = -INFINITY;
        l[w] = 0.0f;
    }
    for (long long j0 = n0; j0 < n1; j0 += kSplitTile) {
        const int nt = (int) (n1 - j0 < kSplitTile ? n1 - j0 : kSplitTile);
        for (int r = 0; r < nt; ++r) {   // the key row read once for all of the group's heads
            const long long key = j0 + r;   // n0/n1 already carry lo
            const long long row = a.ring > 0 ? key % a.ring : key - a.row_base;
            float k[VPL];
            kv_lane(a.keys, a.fmt, row, a.n_kv, DIM, g, lane, VPL, k);
            if (CHECK) {   // DEBUG: the scalar reference beside the 32-bit lane read
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    d = fmaxf(d, fabsf(kv_ref(a.keys, a.fmt, row, a.n_kv, DIM, g, lane * VPL + j) - k[j]));
                d = warp_max(d);
                if (lane == 0) q4_ck_add(a.check, 0, d, (unsigned long long) (WARP * VPL));
            }
            const long long dist = p - key;
#pragma unroll
            for (int w = 0; w < G; ++w) {
                float d = lane < a.n_rel && dist < a.extent
                              ? rv[w] * a.rel_bias[(size_t) dist * a.n_rel + lane]
                              : 0.0f;
#pragma unroll
                for (int j = 0; j < VPL; ++j) d += qv[w][j] * k[j];
                d = warp_sum(d);
                if (lane == 0) e[w][r] = d - snk[w];
            }
        }
        __syncwarp();
#pragma unroll
        for (int w = 0; w < G; ++w) {
            float mx = -INFINITY;
            for (int r = lane; r < nt; r += WARP) mx = fmaxf(mx, e[w][r]);
            mx = warp_max(mx);
            now[w] = fmaxf(m[w], mx);
            const float f = expf(m[w] - now[w]);
            m[w] = now[w];
            l[w] *= f;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[w][j] *= f;
        }
        for (int r = 0; r < nt; ++r) {   // the value row read once for all of the group's heads
            const long long key = j0 + r;   // n0/n1 already carry lo
            const long long row = a.ring > 0 ? key % a.ring : key - a.row_base;
            float v[VPL];
            kv_lane(a.vals, a.fmt, row, a.n_kv, DIM, g, lane, VPL, v);
            if (CHECK) {   // DEBUG: the scalar reference beside the 32-bit lane read
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    d = fmaxf(d, fabsf(kv_ref(a.vals, a.fmt, row, a.n_kv, DIM, g, lane * VPL + j) - v[j]));
                d = warp_max(d);
                if (lane == 0) q4_ck_add(a.check, 1, d, (unsigned long long) (WARP * VPL));
            }
#pragma unroll
            for (int w = 0; w < G; ++w) {
                const float ew = expf(e[w][r] - now[w]);
                l[w] += ew;
#pragma unroll
                for (int j = 0; j < VPL; ++j) acc[w][j] += ew * v[j];
            }
        }
        __syncwarp();   // every lane has read this tile's scores before the next tile overwrites them
    }
    const size_t hb = size_t(tt) * a.n_head + size_t(g) * G;   // the split's place in a token's partials
#pragma unroll
    for (int w = 0; w < G; ++w) {
        float* pb = a.score + ((hb + w) * kSplitS + s) * (DIM + 2);
#pragma unroll
        for (int j = 0; j < VPL; ++j) pb[lane * VPL + j] = acc[w][j];
        if (lane == 0) {
            pb[DIM] = m[w];
            pb[DIM + 1] = l[w];
        }
    }
}

// A token's head a block, each lane a quarter of its values: the splits combined in their order (s increasing), over
// the extra term of score 0.  expf(-inf - mx) is 0, so an empty split adds nothing.
template <int DIM>
__global__ void __launch_bounds__(WARP) ink_attn_merge_kernel(InkAttn a, int t0) {
    constexpr int VPL = DIM / WARP;
    const int h = blockIdx.x, tt = blockIdx.y, t = t0 + tt, lane = threadIdx.x;
    const float* pt = a.score + (size_t(tt) * a.n_head + h) * kSplitS * (DIM + 2);
    float mx = 0.0f;   // the extra term of score 0
#pragma unroll
    for (int s = 0; s < kSplitS; ++s) mx = fmaxf(mx, pt[(size_t) s * (DIM + 2) + DIM]);
    float l = expf(0.0f - mx), acc[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) acc[j] = 0.0f;
    for (int s = 0; s < kSplitS; ++s) {
        const float* ps = pt + (size_t) s * (DIM + 2);
        const float f = expf(ps[DIM] - mx);
        l += f * ps[DIM + 1];
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] += f * ps[lane * VPL + j];
    }
    const float inv = 1.0f / l;
    const size_t at = (size_t(t) * a.n_head + h) * DIM + lane * VPL;
    const bool gate_on = a.gate && !a.rotate;   // a rotated result is un-rotated and gated by the caller
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        float v = acc[j] * inv;
        if (gate_on) v *= 1.0f / (1.0f + expf(-a.gate[at + j]));
        a.out[at + j] = v;
    }
}

template <int G>
void launch_attn_split(const InkAttn& a, int t0, int m, bool check, cudaStream_t s) {
    const dim3 sg((unsigned) kSplitS, (unsigned) a.n_kv, (unsigned) m);
    if (check)
        ink_attn_split_kernel<128, G, true><<<sg, WARP, 0, s>>>(a, t0);
    else
        ink_attn_split_kernel<128, G, false><<<sg, WARP, 0, s>>>(a, t0);
    ink_attn_merge_kernel<128><<<dim3((unsigned) a.n_head, (unsigned) m), WARP, 0, s>>>(a, t0);
}

// The host tier's fold merge: ink_attn_merge_kernel over nchunks partial sets. Partials of chunk c sit
// at score + c * (n_head * kSplitS * (DIM + 2)) a head-block; chunks combine in order (oldest keys
// first), over the extra term of score 0, exactly as splits combine in one launch. One token a launch
// (rows == 1): the caller waves prefill tokens through it one at a time.
template <int DIM>
__global__ void __launch_bounds__(WARP) ink_attn_foldmerge_kernel(InkAttn a, int nchunks) {
    constexpr int VPL = DIM / WARP;
    const int h = blockIdx.x, lane = threadIdx.x;
    const size_t chunk_stride = (size_t) a.n_head * kSplitS * (DIM + 2);
    const float* pt = a.score + (size_t) h * kSplitS * (DIM + 2);
    float mx = 0.0f;   // the extra term of score 0
    for (int c = 0; c < nchunks; ++c)
        for (int s = 0; s < kSplitS; ++s) mx = fmaxf(mx, pt[(size_t) c * chunk_stride + (size_t) s * (DIM + 2) + DIM]);
    float l = expf(0.0f - mx), acc[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) acc[j] = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* pc = a.score + (size_t) c * chunk_stride + (size_t) h * kSplitS * (DIM + 2);
        for (int s = 0; s < kSplitS; ++s) {
            const float* ps = pc + (size_t) s * (DIM + 2);
            const float f = expf(ps[DIM] - mx);
            l += f * ps[DIM + 1];
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] += f * ps[lane * VPL + j];
        }
    }
    const float inv = 1.0f / l;
    const size_t at = (size_t) h * DIM + lane * VPL;
    const bool gate_on = a.gate && !a.rotate;   // a rotated result is un-rotated and gated by the caller
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        float v = acc[j] * inv;
        if (gate_on) v *= 1.0f / (1.0f + expf(-a.gate[at + j]));
        a.out[at + j] = v;
    }
}

// The host tier's chunked attend of one token (rows == 1): the caller runs the split kernel over each
// gathered chunk with a.score at that chunk's partials, a.keys/a.vals at the chunk's slab half and
// a.key_lo/a.key_hi/a.row_base the chunk's key range; this launcher then folds the partials. Splits
// are launched by the caller (run_split) because gathers between chunks run on the copy stream.
void ink_attend_foldmerge(const InkAttn& a, int nchunks, void* stream) {
    if (a.rows != 1 || nchunks < 1) throw std::invalid_argument("ink_attend_foldmerge: one token, at least one chunk");
    if (a.dim != 128) throw std::invalid_argument("ink_attend_foldmerge: 128-value heads only");
    const size_t stride = (size_t) a.n_head * kSplitS * (128 + 2);
    if (a.score_n < stride * (size_t) nchunks)
        throw std::logic_error("ink_attend_foldmerge: the partials do not fit the scratch");
    ink_attn_foldmerge_kernel<128><<<dim3((unsigned) a.n_head, 1), WARP, 0, cs(stream)>>>(a, nchunks);
}

// One chunk's splits for the host tier's fold: rows == 1, partials at a.score (the caller offsets it a
// chunk a time). Exposed so the model layer can gather chunk c+1 on the copy stream between splits.
void ink_attend_chunk_splits(const InkAttn& a, void* stream) {
    if (a.rows != 1 || a.dim != 128 || a.n_head % a.n_kv != 0)
        throw std::invalid_argument("ink_attend_chunk_splits: one token, 128-value heads");
    const int group = a.n_head / a.n_kv;
    const cudaStream_t s = cs(stream);
    const dim3 sg((unsigned) kSplitS, (unsigned) a.n_kv, 1);
    switch (group) {
        case 1: ink_attn_split_kernel<128, 1, false><<<sg, WARP, 0, s>>>(a, 0); break;
        case 2: ink_attn_split_kernel<128, 2, false><<<sg, WARP, 0, s>>>(a, 0); break;
        case 3: ink_attn_split_kernel<128, 3, false><<<sg, WARP, 0, s>>>(a, 0); break;
        default: ink_attn_split_kernel<128, 4, false><<<sg, WARP, 0, s>>>(a, 0); break;
    }
}

// The split path's gate: INKLING2_ATTN_SPLIT=1, read once, and only for the shape the path is proven for - 128-value
// heads of a q4_0 cache whose four-byte lane read is aligned, and scratch for one token's splits.  False leaves
// ink_attend()'s launches exactly as they are today, including the flash v2 default.
bool attn_split_takes(const InkAttn& a) {
    static const bool on = [] {
        const char* v = std::getenv("INKLING2_ATTN_SPLIT");
        const bool set = v != nullptr && v[0] == '1' && v[1] == '\0';
        if (set) std::fprintf(stderr, "hyper: INKLING2_ATTN_SPLIT=1: decode attention splits its keys %d ways\n",
                              kSplitS);
        return set;
    }();
    if (!on || a.dim != 128 || a.fmt != InkKvFmt::kQ4_0) return false;
    const size_t width = (size_t) a.n_kv * (size_t) a.dim;
    if ((width / 2) % 4 != 0) return false;
    if ((std::uintptr_t) a.keys.quants % 4 != 0 || (std::uintptr_t) a.vals.quants % 4 != 0) return false;
    if (a.score_n < (size_t) a.n_head * kSplitS * (128 + 2)) return false;
    const int group = a.n_kv > 0 && a.n_head % a.n_kv == 0 ? a.n_head / a.n_kv : 0;
    return group >= 1 && group <= kMaxPer;
}

// The warps of a block of the value kernel: as many as have their sums in a block's shared memory.
int value_warps(int n_head, int n_kv, int dim) {
    return (int) std::min<size_t>(kValueWarps, kValueShared / ((size_t) (n_head / n_kv) * dim * sizeof(float)));
}

// ---- the prompt batch's attention on the tensor cores ----
//
// FlashAttention-2's way, as upstream's ink_flash_kernel: a block takes kFlashTokens tokens of a key head, a warp 16
// tokens of one of the head's G query heads, and the keys go kFlashKeys at a time, two buffers in turn, each row's
// softmax kept as it goes, so no score leaves the registers.  A score is what ink_attend() makes of it: the query
// rounded to halves, its product with the key summed in floats and times the scale, plus the bias by distance (r
// against rel_bias's column), less the sink.  A weight is rounded to a half for the values' product, and the softmax
// has one more term of score 0.  q4_0's bytes are staged a tile of rows at a time and expanded in shared into the
// mma's fp16 operand layout; q8_0's codes and scales and fp16's halves are read from the cache in the expand step,
// which writes that same layout, so the mma, the softmax and the value math are one path for the three formats.
// Nothing expands the cache into a side workspace and reads it back.
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
#define INK_FLASH 0
#else
#define INK_FLASH 1
#endif
#if INK_FLASH
__device__ __forceinline__ void ink_mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ink_ldsm4(uint32_t* r, const __half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t ink_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// A row's q4 bytes to shared while the row before is expanded: 16 bytes a copy, and 8 for the four scales.
__device__ __forceinline__ void ink_cp16(__half* dst, const __half* src, bool whole) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
}

__device__ __forceinline__ void ink_cp8(uint8_t* dst, const uint8_t* src, bool whole) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 8 : 0));
}

__device__ __forceinline__ void ink_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int ahead> __device__ __forceinline__ void ink_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
}

constexpr int kFlashTokens = 64, kFlashKeys = 64, kFlashRow = 128 + 8, kFlashRel = 16;
constexpr size_t kFlashKv = size_t(4) * kFlashKeys * kFlashRow * sizeof(__half);

template <int G, bool CHECK>
__global__ void __launch_bounds__(kFlashTokens / 16 * G * 32, 1) ink_flash_kernel(InkAttn a) {
    constexpr int DIM = 128, KEYS = kFlashKeys, ROW = kFlashRow, NR = kFlashRel, THREADS = kFlashTokens / 16 * G * 32;
    extern __shared__ __align__(16) __half ink_flash_sm[];
    __half(*ks)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm);
    __half(*vs)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm + 2 * KEYS * ROW);
    float* rs = reinterpret_cast<float*>(ink_flash_sm + 4 * KEYS * ROW);   // [token of the block][head of G][NR]
    const int g = blockIdx.y, t0 = blockIdx.x * kFlashTokens, lane = threadIdx.x % 32, w = threadIdx.x / 32;
    const int gid = lane / 4, tig = lane % 4, hg = w % G, sub = w / G, head = g * G + hg;
    const int tok[2] = {t0 + 16 * sub + gid, t0 + 16 * sub + gid + 8};
    for (int i = threadIdx.x; i < kFlashTokens * G * NR; i += THREADS) {
        const int t = t0 + i / (G * NR);
        rs[i] = t < a.rows ? a.r[(size_t(t) * a.n_head + g * G + i / NR % G) * NR + i % NR] : 0.0f;
    }
    uint32_t qa[8][4];   // a block of 16 values a step
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < a.rows)
                    x = *reinterpret_cast<const float2*>(a.q + (size_t(tok[i]) * a.n_head + head) * DIM + 16 * k +
                                                          8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = ink_h2(x.x, x.y);
            }
    float sink[2];
    for (int i = 0; i < 2; ++i) sink[i] = tok[i] < a.rows ? a.sink[size_t(tok[i]) * a.n_head + head] : 0.0f;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // the block's tokens attend positions [lo, hi): from the first one's window to the last one
    const long long hi = a.pos + min(t0 + kFlashTokens, a.rows);
    const long long lo = a.window > 0 ? max(0LL, (long long) (a.pos + t0 - a.window + 1)) : 0;
    // The tile's K and V fetched a row at a time with cp.async: a row's 64 quant bytes and 4 scales, K and V, are
    // copied into one of two shared slots while the row before is expanded from the other.  The expansion is the
    // fused q4 read (values j and j+16 share byte j, (nibble - 8) * block scale), so the shared layout and every
    // product after it are unchanged; the CHECK compares it with q4_ref()'s scalar read of the same cache value.
    // q8_0 and fp16 have no bytes to stage: their expand reads the cache's own planes, a value a thread, and writes
    // the same shared halves.  Nothing is copied for them and their loop keeps only the barriers.
    __shared__ __align__(16) uint8_t q4row[2][160];   // K quants 0..63, K scales 64..71; V quants 80..143, V scales 144..151
    const auto fetch = [&](int buf, long long k0) {
        const int width = a.n_kv * DIM;
        const auto stage = [&](int slot, long long key, bool whole) {
            if (a.fmt != InkKvFmt::kQ4_0) return;   // q8_0's and fp16's rows are read in expand(), not staged
            if (!whole) {
                for (int i = threadIdx.x; i < 160; i += THREADS) q4row[slot][i] = 0;
                return;
            }
            const long long row = a.ring > 0 ? key % a.ring : key;
            const uint8_t* kq = a.keys.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (DIM / 2);
            const uint8_t* vq = a.vals.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (DIM / 2);
            const uint8_t* ksc =
                (const uint8_t*) a.keys.scales + (size_t) row * (size_t) (width / 32) * 2 + (size_t) g * (DIM / 32) * 2;
            const uint8_t* vsc =
                (const uint8_t*) a.vals.scales + (size_t) row * (size_t) (width / 32) * 2 + (size_t) g * (DIM / 32) * 2;
            if (threadIdx.x < 4)
                ink_cp16((__half*) (q4row[slot] + 16 * threadIdx.x), (const __half*) (kq + 16 * threadIdx.x), true);
            else if (threadIdx.x < 8)
                ink_cp16((__half*) (q4row[slot] + 80 + 16 * (threadIdx.x - 4)),
                         (const __half*) (vq + 16 * (threadIdx.x - 4)), true);
            else if (threadIdx.x == 8) ink_cp8(q4row[slot] + 64, ksc, true);
            else if (threadIdx.x == 9) ink_cp8(q4row[slot] + 144, vsc, true);
        };
        const auto expand = [&](int slot, int r) {
            if (threadIdx.x >= DIM) return;
            const int v = threadIdx.x;
            if (a.fmt != InkKvFmt::kQ4_0) {
                // q8_0's code and its 32-value block's scale, or fp16's half, a value a thread: both planes lie row
                // after row, so the 128 threads read one head's 128 bytes (or 256) as one burst and share a scale a
                // 32 of them.  Only the element's own alignment is assumed (a byte or a half), and a head's 128
                // values are four whole 32-value blocks, so no lane crosses a block edge.  The shared half is the
                // float kv_val() makes, rounded to a half exactly as the q4_0 expand rounds its product - the
                // operand the mma reads is a half either way - and exact for fp16, whose value is already a half.
                // A key outside [lo, hi) expands to 0, as the zero-filled q4_0 slot does.  No CHECK: the debug
                // reference reads q4_0 only.
                const long long key = k0 + r;
                float kx = 0.0f, vx = 0.0f;
                if (key >= lo && key < hi) {
                    const long long row = a.ring > 0 ? key % a.ring : key;
                    kx = kv_val(a.keys, a.fmt, row, a.n_kv, DIM, g, v);
                    vx = kv_val(a.vals, a.fmt, row, a.n_kv, DIM, g, v);
                }
                ks[buf][r][v] = __float2half(kx);
                vs[buf][r][v] = __float2half(vx);
                return;
            }
            const int blk = v >> 5, off = (blk << 4) + (v & 15);
            const bool hi = (v & 16) != 0;
            const uint8_t* kq = q4row[slot];
            const float ksc = __half2float(*reinterpret_cast<const __half*>(kq + 64 + 2 * blk));
            const uint8_t kb = kq[off];
            const float kx = (float) ((hi ? (kb >> 4) : (kb & 15)) - 8) * ksc;
            const uint8_t* vq = q4row[slot] + 80;
            const float vsc = __half2float(*reinterpret_cast<const __half*>(vq + 64 + 2 * blk));
            const uint8_t vb = vq[off];
            const float vx = (float) ((hi ? (vb >> 4) : (vb & 15)) - 8) * vsc;
            ks[buf][r][v] = __float2half(kx);
            vs[buf][r][v] = __float2half(vx);
            if (CHECK) {   // DEBUG: the same value from the cache by the scalar reference
                const long long key = k0 + r;
                const long long top = a.pos + min(t0 + kFlashTokens, a.rows);
                if (key >= lo && key < top) {
                    const long long row = a.ring > 0 ? key % a.ring : key;
                    const float rk = q4_ref(a.keys, row, a.n_kv, DIM, g, v);
                    const float rv = q4_ref(a.vals, row, a.n_kv, DIM, g, v);
                    q4_ck_add(a.check, 2, fabsf(rk - kx) + fabsf(rv - vx), 2);
                }
            }
        };
        const auto in = [&](long long key) { return key >= lo && key < hi; };
        stage(0, k0, in(k0));
        ink_cp_commit();
        for (int r = 0; r < KEYS; ++r) {
            if (r + 1 < KEYS) {
                stage((r + 1) & 1, k0 + r + 1, in(k0 + r + 1));
                ink_cp_commit();
                ink_cp_wait<1>();   // the row before this one has landed; the next is in flight
            } else {
                ink_cp_wait<0>();
            }
            __syncthreads();
            expand((r & 1), r);
            __syncthreads();
        }
    };
    const long long first = lo / KEYS * KEYS;
    fetch(0, first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += KEYS, buf ^= 1) {
        __syncthreads();   // the buffer the last block was worked on in is free (and rs is written)
        if (k0 + KEYS < hi) fetch(buf ^ 1, k0 + KEYS);
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ink_ldsm4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                ink_mma(s[n], qa[k], b);
                ink_mma(s[n], qa[k + 1], b + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = a.pos + tok[i];   // the row's token attends positions (own - window, own]
            float rr[NR];
            const float* rp = rs + ((16 * sub + gid + 8 * i) * G + hg) * NR;
#pragma unroll
            for (int q = 0; q < NR; ++q) rr[q] = rp[q];
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    float v = -INFINITY;
                    if (tok[i] < a.rows && key <= own && (a.window <= 0 || key > own - a.window)) {
                        const long long d = own - key;
                        float add = 0.0f;
                        if (d < a.extent) {
                            const float4* col = reinterpret_cast<const float4*>(a.rel_bias + size_t(d) * NR);
#pragma unroll
                            for (int q = 0; q < NR / 4; ++q) {
                                const float4 cc = __ldg(col + q);
                                add += cc.x * rr[4 * q];
                                add += cc.y * rr[4 * q + 1];
                                add += cc.z * rr[4 * q + 2];
                                add += cc.w * rr[4 * q + 3];
                            }
                        }
                        v = s[n][j] * a.scale;
                        v += add - sink[i];
                    }
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = expf(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = __half2float(__float2half(expf(s[n][j] - base)));   // the weight the values get
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ink_ldsm4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                ink_mma(o[n], pa, b);
                ink_mma(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= a.rows) continue;
        const float inv = 1.0f / (l[i] + expf(0.0f - m[i]));   // the term of score 0, against the row's top
        const size_t at = (size_t(tok[i]) * a.n_head + head) * DIM + 2 * tig;
        const bool gate_on = a.gate && !a.rotate;   // a rotated result is un-rotated and gated by the caller
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (gate_on) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));
                a.out[at + 8 * n + e] = v;
            }
    }
}

// The same kernel with the 64-row key tile staged whole: the default (INKLING2_FLASH_V2=0 keeps the kernel above as
// the control arm).  The fetch above takes one row at a time, two shared slots in turn, with cp.async, a wait_group and
// __syncthreads for every row of every tile: 128 barriers and 64 exposed global latencies a tile, with the 12 warps
// waiting on all of them.  Here all 640 copies of a tile (10 a row: K's 4 x 16 B, V's 4 x 16 B, both scales) go into
// one shared 160-byte-a-row staging tile by all 384 threads as one cp.async group, and the copies of the next tile are
// in flight while the current one is expanded and computed.  The expansion, the fp16 shared layout, the mma order and
// the online softmax are the same reads and the same order, so the output is bit-identical; the measured gain on the
// 12,952-token read's launch pattern (24 heads, 8 key heads, 128 values, 8 full layers, q4_0 KV) is 1357 -> 651 ms,
// 6.07 -> 12.67 TFLOPS.
template <int G>
__global__ void __launch_bounds__(kFlashTokens / 16 * G * 32, 1) ink_flash_v2_kernel(InkAttn a) {
    constexpr int DIM = 128, KEYS = kFlashKeys, ROW = kFlashRow, NR = kFlashRel, THREADS = kFlashTokens / 16 * G * 32;
    extern __shared__ __align__(16) __half ink_flash_sm[];
    __half(*ks)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm);
    __half(*vs)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm + 2 * KEYS * ROW);
    float* rs = reinterpret_cast<float*>(ink_flash_sm + 4 * KEYS * ROW);
    const int g = blockIdx.y, t0 = blockIdx.x * kFlashTokens, lane = threadIdx.x % 32, w = threadIdx.x / 32;
    const int gid = lane / 4, tig = lane % 4, hg = w % G, sub = w / G, head = g * G + hg;
    const int tok[2] = {t0 + 16 * sub + gid, t0 + 16 * sub + gid + 8};
    for (int i = threadIdx.x; i < kFlashTokens * G * NR; i += THREADS) {
        const int t = t0 + i / (G * NR);
        rs[i] = t < a.rows ? a.r[(size_t(t) * a.n_head + g * G + i / NR % G) * NR + i % NR] : 0.0f;
    }
    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < a.rows)
                    x = *reinterpret_cast<const float2*>(a.q + (size_t(tok[i]) * a.n_head + head) * DIM + 16 * k +
                                                          8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = ink_h2(x.x, x.y);
            }
    float sink[2];
    for (int i = 0; i < 2; ++i) sink[i] = tok[i] < a.rows ? a.sink[size_t(tok[i]) * a.n_head + head] : 0.0f;
    float o[16][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    const long long hi = a.pos + min(t0 + kFlashTokens, a.rows);
    const long long lo = a.window > 0 ? max(0LL, (long long) (a.pos + t0 - a.window + 1)) : 0;
    // A whole key tile of this head, K and V, quants and scales: 64 rows of 160 bytes (K quants 0..63, K scales
    // 64..71, V quants 80..143, V scales 144..151), the same slots the row pipeline above fills.  q4_0 only: for
    // q8_0 and fp16 no tile is staged and the expand reads the cache's own planes, so this opt-in kernel takes the
    // three formats by the same code after the expand.  The tile's 10 KiB of static shared stays reserved for every
    // format, as the block holds one a card either way.
    __shared__ __align__(16) uint8_t q4tile[KEYS][160];
    const int width = a.n_kv * DIM;
    // Ten copies a row, by whichever thread holds the slot; a key outside [lo, hi) is zero-filled by the copy itself.
    const auto issue = [&](long long k0) {
        if (a.fmt != InkKvFmt::kQ4_0) return;   // q8_0's and fp16's rows are read in expand(), not staged
        for (int t = threadIdx.x; t < KEYS * 10; t += THREADS) {
            const int r = t / 10, part = t % 10;
            const long long key = k0 + r;
            const bool whole = key >= lo && key < hi;
            const long long row = whole ? (a.ring > 0 ? key % a.ring : key) : 0;
            uint8_t* dst = q4tile[r];
            if (part < 4) {
                const uint8_t* src =
                    a.keys.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (DIM / 2) + 16 * part;
                ink_cp16((__half*) (dst + 16 * part), (const __half*) src, whole);
            } else if (part < 8) {
                const uint8_t* src = a.vals.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (DIM / 2) +
                                     16 * (part - 4);
                ink_cp16((__half*) (dst + 80 + 16 * (part - 4)), (const __half*) src, whole);
            } else if (part == 8) {
                const uint8_t* src = (const uint8_t*) a.keys.scales + (size_t) row * (size_t) (width / 32) * 2 +
                                     (size_t) g * (DIM / 32) * 2;
                ink_cp8(dst + 64, src, whole);
            } else {
                const uint8_t* src = (const uint8_t*) a.vals.scales + (size_t) row * (size_t) (width / 32) * 2 +
                                     (size_t) g * (DIM / 32) * 2;
                ink_cp8(dst + 144, src, whole);
            }
        }
        ink_cp_commit();
    };
    // The same fused q4 read the row pipeline's expand makes, a (row, value) a thread: values j and j + 16 share
    // byte j of the block, value = (nibble - 8) * the block's scale.  q8_0 and fp16 call kv_val() on the value's
    // index instead, from the cache's code and scale planes (or halves), and write the same half; a key outside
    // [lo, hi) writes 0, as the zero-filled staged row does.  One byte or half a value and 32 values a scale block,
    // so only the element's own alignment is assumed.  The barriers around it keep the staging tile still.
    const auto expand = [&](int buf, long long k0) {
        for (int t = threadIdx.x; t < KEYS * DIM; t += THREADS) {
            const int r = t / DIM, v = t % DIM, blk = v >> 5, off = (blk << 4) + (v & 15);
            if (a.fmt != InkKvFmt::kQ4_0) {
                const long long key = k0 + r;
                float kx = 0.0f, vx = 0.0f;
                if (key >= lo && key < hi) {
                    const long long row = a.ring > 0 ? key % a.ring : key;
                    kx = kv_val(a.keys, a.fmt, row, a.n_kv, DIM, g, v);
                    vx = kv_val(a.vals, a.fmt, row, a.n_kv, DIM, g, v);
                }
                ks[buf][r][v] = __float2half(kx);
                vs[buf][r][v] = __float2half(vx);
                continue;
            }
            const bool up = (v & 16) != 0;
            const uint8_t* kq = q4tile[r];
            const float ksc = __half2float(*reinterpret_cast<const __half*>(kq + 64 + 2 * blk));
            const uint8_t kb = kq[off];
            const float kx = (float) ((up ? (kb >> 4) : (kb & 15)) - 8) * ksc;
            const uint8_t* vq = kq + 80;
            const float vsc = __half2float(*reinterpret_cast<const __half*>(vq + 64 + 2 * blk));
            const uint8_t vb = vq[off];
            const float vx = (float) ((up ? (vb >> 4) : (vb & 15)) - 8) * vsc;
            ks[buf][r][v] = __float2half(kx);
            vs[buf][r][v] = __float2half(vx);
        }
    };
    const auto compute = [&](int buf, long long k0) {
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];   // keys 8 n.., values 16 k.. and 16 (k + 1)..
                ink_ldsm4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                ink_mma(s[n], qa[k], b);
                ink_mma(s[n], qa[k + 1], b + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = a.pos + tok[i];   // the row's token attends positions (own - window, own]
            float rr[NR];
            const float* rp = rs + ((16 * sub + gid + 8 * i) * G + hg) * NR;
#pragma unroll
            for (int q = 0; q < NR; ++q) rr[q] = rp[q];
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    float v = -INFINITY;
                    if (tok[i] < a.rows && key <= own && (a.window <= 0 || key > own - a.window)) {
                        const long long d = own - key;
                        float add = 0.0f;
                        if (d < a.extent) {
                            const float4* col = reinterpret_cast<const float4*>(a.rel_bias + size_t(d) * NR);
#pragma unroll
                            for (int q = 0; q < NR / 4; ++q) {
                                const float4 cc = __ldg(col + q);
                                add += cc.x * rr[4 * q];
                                add += cc.y * rr[4 * q + 1];
                                add += cc.z * rr[4 * q + 2];
                                add += cc.w * rr[4 * q + 3];
                            }
                        }
                        v = s[n][j] * a.scale;
                        v += add - sink[i];
                    }
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == -INFINITY ? 0.0f : now;
            const float f = expf(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = __half2float(__float2half(expf(s[n][j] - base)));   // the weight the values get
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // keys 16 k..: the weights as an A fragment
            const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];   // keys 16 k.., values 8 n.. and 8 (n + 1)..
                ink_ldsm4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                ink_mma(o[n], pa, b);
                ink_mma(o[n + 1], pa, b + 2);
            }
        }
    };
    const long long first = lo / KEYS * KEYS;
    issue(first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += KEYS, buf ^= 1) {
        ink_cp_wait<0>();
        __syncthreads();   // every thread's copies have landed; the tile is the whole block's
        expand(buf, k0);
        __syncthreads();   // the expansion is in and the staging tile is free for the next one
        if (k0 + KEYS < hi) issue(k0 + KEYS);   // in flight while this tile is computed
        compute(buf, k0);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= a.rows) continue;
        const float inv = 1.0f / (l[i] + expf(0.0f - m[i]));   // the term of score 0, against the row's top
        const size_t at = (size_t(tok[i]) * a.n_head + head) * DIM + 2 * tig;
        const bool gate_on = a.gate && !a.rotate;   // a rotated result is un-rotated and gated by the caller
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (gate_on) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));
                a.out[at + 8 * n + e] = v;
            }
    }
}
#endif

// ---- the DSpark drafter's kernels ----
//
// A q4_0 value of a cache row, read in registers: row = a whole KV row of `width` values, idx the value within it.
// Same ggml Q4_0 order as q4_lane() (values j and j+16 share byte j), dev's attn_split arithmetic.
__device__ __forceinline__ float q4_val(const Kvq4& c, long long row, int width, int idx) {
    const int b = idx >> 5;
    const uint8_t byte = c.quants[(size_t) row * (size_t) (width / 2) + (size_t) b * 16 + (idx & 15)];
    const int nib = (idx & 16) ? (byte >> 4) : (byte & 15);
    return ((float) nib - 8.f) * __half2float(((const __half*) c.scales)[(size_t) row * (size_t) (width / 32) + b]);
}

constexpr int kDsHead = 128;   // a drafter head's values
constexpr int kDsKeys = 64;    // keys ds_attend() takes a tile

__global__ void ds_mix_kernel(const float* __restrict__ tap, size_t tap_stride, const float* __restrict__ alpha,
                              const float* n0, const float* n1, const float* n2, const float* n3, float* out,
                              float* ring, int ring_rows, long long pos0, int n, int rows, float eps) {
    __shared__ float part[32];
    extern __shared__ float v[];
    const int t = blockIdx.x, j = blockIdx.y;
    const float* a = alpha + j * 4;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) x += a[k] * tap[(size_t) k * tap_stride + (size_t) t * n + i];
        v[i] = x;
        ss += x * x;
    }
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n + eps);
    const float* w = j == 0 ? n0 : j == 1 ? n1 : j == 2 ? n2 : n3;
    float* dst = j < 3 ? out + ((size_t) j * rows + t) * n
                       : ring + (size_t) ((pos0 + t) % ring_rows) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = v[i] * scale * w[i];
}

// A row's head: RMS-normed with w, then rotated at its position (NeoX halves, base theta), in place.
__global__ void ds_rope_kernel(float* x, int heads, const float* __restrict__ w, float eps, float theta,
                               long long pos0) {
    __shared__ float part[kDsHead / 32];
    __shared__ float y[kDsHead];
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float* row = x + ((size_t) t * heads + h) * kDsHead;
    const float xi = row[i];
    const float scale = 1.0f / sqrtf(block_sum(xi * xi, part) / (float) kDsHead + eps);
    y[i] = xi * scale * w[i];
    __syncthreads();
    const long long pos = pos0 + t;
    const int half = kDsHead / 2, k = i % half;
    const float freq = powf(theta, -2.0f * (float) k / (float) kDsHead), ang = (float) pos * freq;
    const float c = cosf(ang), s = sinf(ang);
    row[i] = i < half ? y[i] * c - y[i + half] * s : y[i - half] * s + y[i] * c;
}

__global__ void ds_tags_kernel(long long* tags, long long cap, long long pos0, int rows) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < rows) tags[(pos0 + t) % cap] = pos0 + t;
}

// The block's attention: a query row and head a block, `dim` threads (one value each), the keys in tiles of kDsKeys
// with an online softmax, each key read straight from the q4_0 caches.
__global__ void __launch_bounds__(128) ds_attend_kernel(const float* __restrict__ q, Kvq4 keys, Kvq4 vals,
                                                        const long long* __restrict__ tags, long long cap, long long p0,
                                                        int nb, int window, int n_head, int n_kv, float scale,
                                                        float* __restrict__ out) {
    __shared__ float sc[kDsKeys];
    __shared__ float red[4];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int per = n_head / n_kv, g = h / per;
    const int width = n_kv * kDsHead;
    const long long lo = window > 0 ? max(0LL, p0 - window) : 0LL;
    const long long hi = p0 + nb;
    const float* qh = q + ((size_t) t * n_head + h) * kDsHead;
    float acc = 0.0f, m = -INFINITY, l = 0.0f;
    for (long long k0 = lo; k0 < hi; k0 += kDsKeys) {
        const int nt = (int) min((long long) kDsKeys, hi - k0);
        for (int i = d; i < nt; i += blockDim.x) {
            const long long pos = k0 + i;
            const long long row = pos % cap;
            const bool held = !tags || tags[row] == pos;
            float x = 0.0f;
            if (held) {
                for (int c = 0; c < kDsHead; ++c) x += qh[c] * q4_val(keys, row, width, g * kDsHead + c);
                x *= scale;
            }
            sc[i] = held ? x : -INFINITY;
        }
        __syncthreads();
        float tm = -INFINITY;
        for (int i = d; i < nt; i += blockDim.x) tm = fmaxf(tm, sc[i]);
        tm = block_max(tm, red);
        const float nm = fmaxf(m, tm), corr = m == -INFINITY ? 0.0f : expf(m - nm);
        m = nm;
        float tile = 0.0f;
        for (int i = d; i < nt; i += blockDim.x) {
            const float w = sc[i] == -INFINITY ? 0.0f : expf(sc[i] - m);
            sc[i] = w;
            tile += w;
        }
        tile = block_sum(tile, red);   // the tile's every weight reaches every thread
        l = l * corr + tile;
        acc *= corr;
        for (int i = 0; i < nt; ++i)
            acc += sc[i] * q4_val(vals, (k0 + i) % cap, width, g * kDsHead + d);
        __syncthreads();
    }
    out[((size_t) t * n_head + h) * kDsHead + d] = l > 0.0f ? acc / l : 0.0f;
}

__global__ void ds_block_in_kernel(float* x, const float* __restrict__ mask, int n, int nb, long long p0,
                                   const int32_t* __restrict__ token, float* state, int rank, int32_t* prev,
                                   const float* __restrict__ ring, int ring_rows, float* ctx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int r = 1; r < nb; ++r) x[(size_t) r * n + i] = mask[i];
    ctx[i] = ring[(size_t) ((p0 - 1) % ring_rows) * n + i];
    if (i < rank) state[i] = 0.0f;
    if (i == 0) *prev = *token;
}

__global__ void ds_markov_in_kernel(const float* __restrict__ state, const uint16_t* __restrict__ w1,
                                    const int32_t* __restrict__ prev, float* in, int rank) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    in[r] = state[r];
    in[rank + r] = __uint_as_float(uint32_t(w1[(size_t) *prev * rank + r]) << 16);
}

__global__ void ds_markov_step_kernel(const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                                      const float* __restrict__ bias, const float* __restrict__ sp, float* state,
                                      float* latent, int rank) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    const auto raw = [&](int k) { return ctx_h[k] + ctx_f[k] + bias[k] + sp[k]; };
    const float gate = 1.0f / (1.0f + expf(-raw(r)));
    state[r] = gate * state[r] + (1.0f - gate) * tanhf(raw(rank + r));
    latent[r] = tanhf(raw(2 * rank + r));
}

}  // namespace

// ---- the host side ----

void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream) {
    if (rows <= 0 || states.n <= 0 || n_query <= 0) return;
    if (states.n > InkStates::kMax || n_query > kQueries) throw std::invalid_argument("ink_mix: too many states");
    MixArgs a;
    for (int s = 0; s < states.n; ++s) a.s[s] = states.p[s];
    a.n = states.n;
    a.query = query;
    a.nq = n_query;
    for (int j = 0; j < n_query; ++j) a.out[j] = out[j];
    const dim3 g((unsigned) rows);
    const cudaStream_t s = cs(stream);
    switch (states.n) {
        case 1: launch_mix_nq<1>(n_query, g, s, a, n_embd); break;
        case 2: launch_mix_nq<2>(n_query, g, s, a, n_embd); break;
        case 3: launch_mix_nq<3>(n_query, g, s, a, n_embd); break;
        case 4: launch_mix_nq<4>(n_query, g, s, a, n_embd); break;
        case 5: launch_mix_nq<5>(n_query, g, s, a, n_embd); break;
        default: launch_mix_nq<6>(n_query, g, s, a, n_embd); break;
    }
}

void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    ink_cat_norm_kernel<<<rows, kCatThreads, 0, cs(stream)>>>(cur, msg, out, n_embd, rows);
}

void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream) {
    if (n == 0) return;
    ink_gate_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(cur, msg, gain, forget, out, n);
}

void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (rows <= 0) return;
    const float norm = 1.0f / sqrtf((dyn ? 2.0f : 1.0f) * (float) taps + 1.0f);
    ink_conv_kernel<<<grid((size_t) rows * channels, 256), 256, 0, cs(stream)>>>(x, state, w, dyn, out, channels,
                                                                                   heads, taps, rows, norm, snap,
                                                                                   snap_stride, snap_bits);
    if (rows == 1 && (snap_bits & ~1u) == 0) return;   // the conv kernel wrote the state itself
    if (snap && snap_bits)
        ink_conv_snaps_kernel<<<grid(channels, 256), 256, 0, cs(stream)>>>(x, state, snap, snap_stride, snap_bits,
                                                                            channels, taps);
    ink_conv_state_kernel<<<grid(channels, 128), 128, 0, cs(stream)>>>(x, state, channels, taps, rows);
}

void ink_conv2(const float* x0, float* state0, const float* w0, const float* dyn0, float* out0, const float* x1,
               float* state1, const float* w1, const float* dyn1, float* out1, int channels, int heads, int taps,
               int rows, void* stream, float* snap0, float* snap1, size_t snap_stride, unsigned snap_bits) {
    if (rows <= 0) return;
    if (rows != 1 || (snap_bits & ~1u) != 0) {   // the fused state is a one-row case only
        ink_conv(x0, state0, w0, dyn0, out0, channels, heads, taps, rows, stream, snap0, snap_stride, snap_bits);
        ink_conv(x1, state1, w1, dyn1, out1, channels, heads, taps, rows, stream, snap1, snap_stride, snap_bits);
        return;
    }
    const float norm = 1.0f / sqrtf((dyn0 ? 2.0f : 1.0f) * (float) taps + 1.0f);
    ink_conv2_kernel<<<grid((size_t) 2 * rows * channels, 256), 256, 0, cs(stream)>>>(
        x0, state0, w0, dyn0, out0, x1, state1, w1, dyn1, out1, channels, heads, taps, rows, norm, snap0, snap1,
        snap_bits);
}

void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream) {
    const float norm = 1.0f / sqrtf((float) taps + 1.0f);
    ink_conv_add_kernel<<<grid(channels, 128), 128, 0, cs(stream)>>>(x, state, w, out, acc, keep, a, mode, channels,
                                                                       taps, norm);
}

void ink_norm3(const float* x0, const float* w0, const float* x1, const float* w1, const float* x2,
               const float* w2, float* y0, float* y1, float* y2, int n, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ink_norm3_kernel<<<rows, sum_threads(n), 0, cs(stream)>>>(x0, w0, x1, w1, x2, w2, y0, y1, y2, n, eps);
}

void ink_post(const InkPost& p, void* stream) {
    if (p.rows <= 0) return;
    ink_post_kernel<<<p.rows * (2 * p.n_head + 2 * p.n_kv), 128, 0, cs(stream)>>>(p);
}

void ink_store_kv_q4(const float* k, const float* v, uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs,
                     int width, int64_t pos, int rows, int ring, const long long* at, void* stream) {
    if (rows <= 0) return;
    if ((width & 31) != 0) throw std::invalid_argument("ink_store_kv_q4: a row is not a multiple of 32 values");
    const int nb = width >> 5;
    ink_store_kv_kernel<<<grid((size_t) 2 * nb * rows, 256), 256, 0, cs(stream)>>>(
        k, v, kq, (__half*) ks, vq, (__half*) vs, width, rows, nb, ring, (long long) pos, at);
}

void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) {
    if (rows <= 0) return;
    ink_softcap_kernel<<<grid((size_t) rows * n_all, 256), 256, 0, cs(stream)>>>(logits, n_keep, n_all, rows, cap);
}

void situ_rows(const float* gu, float* h, int n_ff, int rows, float beta, float lb, void* stream,
               const ExpertScales* es) {
    if (rows <= 0) return;
    situ_rows_kernel<<<dim3((unsigned) grid(n_ff, 256), (unsigned) rows), 256, 0, cs(stream)>>>(gu, h, n_ff, beta, lb,
                                                                                                 es ? *es
                                                                                                    : ExpertScales{});
}

// The debug check's one site to stderr: the largest |diff| and the count.  Call it after the launches, on a stream
// the caller synchronizes.
static void q4_report_site(const float* check, const char* what, int idx, cudaStream_t s) {
    float hmax[3];
    unsigned long long hcnt[3];
    cudaMemcpyAsync(hmax, check, sizeof(hmax), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(hcnt, reinterpret_cast<const unsigned long long*>(check + 4), sizeof(hcnt), cudaMemcpyDeviceToHost,
                    s);
    cudaStreamSynchronize(s);
    std::fprintf(stderr, "inkq4check %s: max |diff| %.9g over %llu values\n", what, hmax[idx], hcnt[idx]);
}

size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys) {
    // a head's scores, its softmax's norm, and its values' sums a block of the value kernel
    const int64_t block = (int64_t) value_warps(n_head, n_kv, dim) * kValueKeys;
    return (size_t) n_head * ((size_t) keys + 1 + (size_t) ((keys + block - 1) / block) * dim);
}

void ink_attend(const InkAttn& a, void* stream) {
    if (a.rows <= 0) return;
    if (a.n_kv < 1 || a.n_head % a.n_kv != 0 || a.n_head / a.n_kv > kMaxPer || (a.dim != 64 && a.dim != 128) ||
        a.n_rel < 1 || a.n_rel > 32)
        throw std::invalid_argument("ink_attend: heads of 64 or 128 values, up to 4 on a key head, up to 32 relative "
                                    "values");
    const int64_t last = a.at ? a.room : a.pos + a.rows;
    if (a.at && a.room < 1) throw std::invalid_argument("ink_attend: positions on the card need the rows to size for");
    const int nk_max = (int) (a.window > 0 ? std::min<int64_t>(a.window, last) : last);
    const int group = a.n_head / a.n_kv, warps = value_warps(a.n_head, a.n_kv, a.dim);
    const int n_parts = (nk_max + warps * kValueKeys - 1) / (warps * kValueKeys);
    const int score_blocks = (nk_max + kScoreWarps * kScoreKeys - 1) / (kScoreWarps * kScoreKeys);
    const size_t per = ink_attend_floats(a.n_head, a.n_kv, a.dim, nk_max);
    if (a.score_n < per) throw std::logic_error("ink_attend: the scores of one token do not fit the scratch");
    const int chunk = (int) std::min<size_t>(a.score_n / per, (size_t) a.rows);
    float* norm = a.score + (size_t) chunk * a.n_head * nk_max;
    float* parts = norm + (size_t) chunk * a.n_head;
    const cudaStream_t s = cs(stream);
    // DEBUG (INKLING2_Q4_CHECK=1): the first launch of this site compares each read with q4_ref() and reports the
    // difference; the model keeps the fused lane's.  Unset or already reported, this is false and nothing is added.
    static bool checked = false;
    const bool check = a.q4_check && a.check && !checked;
    if (check) cudaMemsetAsync(a.check, 0, 10 * sizeof(float), s);
    if (attn_split_takes(a)) {
        // The split path's own chunk: as many tokens as the scratch holds one token's splits of.  A token is read by
        // its own blocks, so a different chunk changes the launch count only, never the result.
        const size_t part = (size_t) a.n_head * kSplitS * (128 + 2);
        const int rows = (int) std::min<size_t>(a.score_n / part, (size_t) a.rows);
        for (int t0 = 0; t0 < a.rows; t0 += rows) {
            const int m = std::min(rows, a.rows - t0);
            switch (group) {
                case 1: launch_attn_split<1>(a, t0, m, check, s); break;
                case 2: launch_attn_split<2>(a, t0, m, check, s); break;
                case 3: launch_attn_split<3>(a, t0, m, check, s); break;
                default: launch_attn_split<4>(a, t0, m, check, s); break;
            }
        }
        if (check) {
            q4_report_site(a.check, "decode score", 0, s);
            q4_report_site(a.check, "decode value", 1, s);
            checked = true;
        }
        return;
    }
    // q4_0's run takes the kernel compiled for it, so the format test is not in the key loop (kv_lane_q4).
    const bool q4 = a.fmt == InkKvFmt::kQ4_0;
    for (int t0 = 0; t0 < a.rows; t0 += chunk) {
        const int m = std::min(chunk, a.rows - t0);
        if (check) {
            if (q4) ink_score_kernel<true, true><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
            else ink_score_kernel<true, false><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
        } else {
            if (q4) ink_score_kernel<false, true><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
            else ink_score_kernel<false, false><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
        }
        ink_softmax_kernel<<<dim3(m * a.n_head), kAttnThreads, 0, s>>>(a, t0, nk_max, norm);
        if (check) {
            if (q4) ink_value_kernel<true, true><<<dim3(m * a.n_kv, n_parts), warps * 32,
                                        (size_t) warps * group * a.dim * sizeof(float), s>>>(a, t0, nk_max, parts,
                                                                                             n_parts);
            else ink_value_kernel<true, false><<<dim3(m * a.n_kv, n_parts), warps * 32,
                                        (size_t) warps * group * a.dim * sizeof(float), s>>>(a, t0, nk_max, parts,
                                                                                             n_parts);
        } else {
            if (q4) ink_value_kernel<false, true><<<dim3(m * a.n_kv, n_parts), warps * 32,
                                        (size_t) warps * group * a.dim * sizeof(float), s>>>(a, t0, nk_max, parts,
                                                                                             n_parts);
            else ink_value_kernel<false, false><<<dim3(m * a.n_kv, n_parts), warps * 32,
                                        (size_t) warps * group * a.dim * sizeof(float), s>>>(a, t0, nk_max, parts,
                                                                                             n_parts);
        }
        ink_join_kernel<<<dim3(m * a.n_head), 128, 0, s>>>(a, t0, parts, n_parts, norm);
    }
    if (check) {
        q4_report_site(a.check, "decode score", 0, s);
        q4_report_site(a.check, "decode value", 1, s);
        checked = true;
    }
}

bool ink_attend_batch(const InkAttn& a, void* stream) {
#if INK_FLASH
    if (a.rows <= 0) return true;
    const int per = a.n_kv > 0 && a.n_head % a.n_kv == 0 ? a.n_head / a.n_kv : 0;
    if (per < 1 || per > kMaxPer || a.dim != 128 || a.n_rel != kFlashRel) return false;
    if (a.key_lo >= 0 || a.row_base != 0) return false;   // the host tier's chunk fold reads slab halves
    // The cache's three formats all take the path: q4_0's nibbles are staged and expanded exactly as before, and
    // q8_0's codes with their block scales and fp16's halves are read from the cache by the same expand step, so
    // the operands, the mma order, the softmax and the value math are one code.  A value outside the three leaves
    // the path to ink_attend(), whose lane read is the only one that knows it.
    if (a.fmt != InkKvFmt::kQ4_0 && a.fmt != InkKvFmt::kQ8_0 && a.fmt != InkKvFmt::kFp16) return false;
    static const int ptx = [] {
        cudaFuncAttributes f{};
        return cudaFuncGetAttributes(&f, ink_flash_kernel<1, false>) == cudaSuccess ? f.ptxVersion : 0;
    }();
    if (ptx < 80) return false;   // the tensor cores' steps are from Ampere on
    const size_t smem = kFlashKv + (size_t) kFlashTokens * per * kFlashRel * sizeof(float);
    const auto launch = [&](auto kernel, int g) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("ink_attend_batch: shared memory: ") + cudaGetErrorString(e));
        kernel<<<dim3(grid((size_t) a.rows, kFlashTokens), a.n_kv), kFlashTokens / 16 * g * 32, smem, cs(stream)>>>(a);
    };
    // DEBUG (INKLING2_Q4_CHECK=1): the first fetch compares each expanded value with q4_ref()'s scalar read of the
    // same cache value and reports the difference; the shared layout keeps the fused expansion's.  Unset or
    // reported, nothing is added.  It is q4_0's check alone: the reference reads the nibbles, so a q8_0 or fp16
    // launch never takes it and always runs the kernel the model uses.
    static bool checked = false;
    const bool check = a.q4_check && a.check && !checked && a.fmt == InkKvFmt::kQ4_0;
    if (check) cudaMemsetAsync(a.check, 0, 10 * sizeof(float), cs(stream));
    if (check) {
        switch (per) {
            case 1: launch(ink_flash_kernel<1, true>, 1); break;
            case 2: launch(ink_flash_kernel<2, true>, 2); break;
            case 3: launch(ink_flash_kernel<3, true>, 3); break;
            default: launch(ink_flash_kernel<4, true>, 4); break;
        }
        q4_report_site(a.check, "flash fetch", 2, cs(stream));
        checked = true;
        return true;
    }
    // Whole-tile staging is the default: one cp.async group a tile of rows, the next tile's copies in flight
    // under the current tile's expansion and mma.  The row-at-a-time fetch waits on one 160-byte row at a time,
    // so every key costs its memory latency, and on a long prompt that wait is most of the attention: 15,500
    // tokens on this rig, same binary, 786 t/s with the whole tile against 600 t/s with the row (2026-11-28).
    // INKLING2_FLASH_V2=0 keeps the row-at-a-time fetch for an A/B.  Named on stderr once when it is set.
    static const bool v2 = [] {
        const char* v = std::getenv("INKLING2_FLASH_V2");
        if (v != nullptr && v[0] == '0') {
            std::fprintf(stderr, "hyper: INKLING2_FLASH_V2=0: flash attention keeps the row-at-a-time fetch\n");
            return false;
        }
        if (v != nullptr)
            std::fprintf(stderr, "hyper: INKLING2_FLASH_V2=%s: flash attention uses the whole-tile staging kernel\n",
                         v[0] == '1' ? "1" : v);
        return true;
    }();
    if (v2) {
        switch (per) {
            case 1: launch(ink_flash_v2_kernel<1>, 1); break;
            case 2: launch(ink_flash_v2_kernel<2>, 2); break;
            case 3: launch(ink_flash_v2_kernel<3>, 3); break;
            default: launch(ink_flash_v2_kernel<4>, 4); break;
        }
        return true;
    }
    switch (per) {
        case 1: launch(ink_flash_kernel<1, false>, 1); break;
        case 2: launch(ink_flash_kernel<2, false>, 2); break;
        case 3: launch(ink_flash_kernel<3, false>, 3); break;
        default: launch(ink_flash_kernel<4, false>, 4); break;
    }
    return true;
#else
    (void) a, (void) stream;
    return false;
#endif
}

void ds_mix(const float* tap, size_t tap_stride, const float* alpha, const float* const* norm, float* out, float* ring,
            int ring_rows, int64_t pos0, int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ds_mix_kernel<<<dim3((unsigned) rows, 4), 256, (size_t) n_embd * sizeof(float), cs(stream)>>>(
        tap, tap_stride, alpha, norm[0], norm[1], norm[2], norm[3], out, ring, ring_rows, (long long) pos0, n_embd,
        rows, eps);
}

void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, int64_t pos0, void* stream) {
    if (rows <= 0) return;
    ds_rope_kernel<<<dim3((unsigned) rows, (unsigned) heads), kDsHead, 0, cs(stream)>>>(x, heads, w, eps, theta,
                                                                                        (long long) pos0);
}

void ds_store_rows(const float* x, int width, uint8_t* quants, uint16_t* scales, int64_t pos0, int rows, int64_t cap,
                   long long* tags, void* stream) {
    // One store_q4 launch a contiguous stretch of the ring, not one a row: a prompt call is up to 1024 rows and
    // 6 stores a row (3 layers, K and V) made thousands of launches a call.
    for (int done = 0; done < rows;) {
        const int cell = (int) ((pos0 + done) % cap);
        const int n = (int) std::min<int64_t>(rows - done, cap - cell);
        store_q4(x + (size_t) done * width, quants, scales, width, cell, n, stream);
        done += n;
    }
    if (tags && rows > 0)
        ds_tags_kernel<<<grid((size_t) rows, 128), 128, 0, cs(stream)>>>(tags, cap, (long long) pos0, rows);
}

void ds_attend(const float* q, Kvq4 keys, Kvq4 vals, const long long* tags, int64_t cap, int64_t p0, int nb,
               int window, int n_head, int n_kv, int dim, float scale, float* out, void* stream) {
    if (nb <= 0) return;
    if (dim != kDsHead) throw std::invalid_argument("ds_attend: a drafter head is 128 values");
    ds_attend_kernel<<<dim3((unsigned) nb, (unsigned) n_head), 128, 0, cs(stream)>>>(
        q, keys, vals, tags, cap, (long long) p0, nb, window, n_head, n_kv, scale, out);
}

void ds_block_in(float* x, const float* mask, int n, int nb, int64_t p0, const int32_t* token, float* state, int rank,
                 int32_t* prev, const float* ring, int ring_rows, float* ctx, void* stream) {
    ds_block_in_kernel<<<grid((size_t) n, 256), 256, 0, cs(stream)>>>(x, mask, n, nb, (long long) p0, token, state,
                                                                        rank, prev, ring, ring_rows, ctx);
}

void ds_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream) {
    ds_markov_in_kernel<<<grid((size_t) rank, 128), 128, 0, cs(stream)>>>(state, w1, prev, in, rank);
}

void ds_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const float* sp, float* state,
                    float* latent, int rank, void* stream) {
    ds_markov_step_kernel<<<grid((size_t) rank, 128), 128, 0, cs(stream)>>>(ctx_h, ctx_f, bias, sp, state, latent, rank);
}

}  // namespace hyper
