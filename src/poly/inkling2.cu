// src/poly/inkling2.cu - the decode kernels of Inkling 2's layers (inkling2_kernels.hpp).  The reference for the math
// is llama.cpp's inkling2 graph (src/models/inkling2.cpp, inkling2-loop.cpp); the arithmetic follows upstream's
// inkling2.cu term for term.
//
// A token a block, sums in a fixed order so that a token comes out the same in any company.  The attention of one
// token reads a key or a value with a warp, its lanes side by side: ink_attend().  A q4_0 row is expanded into a
// small fp16 workspace in shared memory before that read, so the lane math is the fp16 lane's.
#include "inkling2_kernels.hpp"

#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::poly {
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

__global__ void ink_conv_kernel(const float* __restrict__ x, const float* __restrict__ state,
                                const float* __restrict__ w, const float* __restrict__ dyn, float* __restrict__ out,
                                int channels, int heads, int taps, int rows, float norm) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * channels) return;
    const int t = (int) (idx / channels), c = (int) (idx % channels);
    out[idx] = conv_value(x, state, w, dyn, channels, heads, taps, t, c, norm);
}

__global__ void ink_conv_state_kernel(const float* __restrict__ x, float* state, int channels, int taps, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    conv_state_at(x, state, channels, taps, rows, c);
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

__global__ void ink_clip_kernel(float* x, const float* __restrict__ scale, float thr, int dim, int heads,
                                long long pos, float alpha, float floor_, int rows, const long long* __restrict__ at) {
    __shared__ float part[128 / WARP];
    const int row = blockIdx.x / heads, head = blockIdx.x % heads;
    clip_head(x + (size_t(row) * heads + head) * dim, scale ? scale + size_t(head) * dim : nullptr, thr, dim, alpha,
              floor_, at ? at[2 * row] : pos + row, part);
}

__global__ void ink_head_rms_kernel(float* x, int dim, int heads, float eps) {
    __shared__ float part[128 / WARP];
    rms_head(x + size_t(blockIdx.x) * dim, dim, eps, part);
}

__global__ void ink_softcap_kernel(float* logits, int n_keep, int n_all, int rows, float cap) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * n_all) return;
    logits[idx] = (int) (idx % n_all) < n_keep ? (cap > 0.0f ? cap * tanhf(logits[idx] / cap) : logits[idx])
                                               : -INFINITY;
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

// A q4_0 row's head g, expanded by its warp into `dst` (dim halves) as ggml Q4_0 dequantizes it: a 32-value block's
// byte j holds values j and j + 16 as its low and high nibbles, value = (nibble - 8) * scale.
__device__ __forceinline__ void q4_row(const Kvq4& c, long long row, int n_kv, int dim, int g, __half* dst) {
    const int n = n_kv * dim;
    const uint8_t* q = c.quants + (size_t) row * (size_t) (n / 2);
    const __half* sc = (const __half*) c.scales + (size_t) row * (size_t) (n / 32);
    for (int i = threadIdx.x & 31; i < dim; i += 32) {
        const int v = g * dim + i, b = v >> 5;
        const uint8_t byte = q[size_t(b) * 16 + (v & 15)];
        const int nib = (v & 16) ? (byte >> 4) : (byte & 15);
        dst[i] = __float2half((float) (nib - 8) * __half2float(sc[b]));
    }
    __syncwarp();
}

// A lane's share of a head's row of the cache, which the warp reads side by side: n halves of the row's 32 * n, as
// floats.  The rest of out is 0.
__device__ __forceinline__ void lane_halves(const __half* head, int lane, int n, float* out) {
    const __half2* p = (const __half2*) (head + lane * n);
#pragma unroll
    for (int c = 0; c < kLaneHalves / 2; ++c) {
        float2 f = make_float2(0.0f, 0.0f);
        if (2 * c < n) f = __half22float2(p[c]);
        out[2 * c] = f.x;
        out[2 * c + 1] = f.y;
    }
}

// The fused read: a lane's `n` values of a q4_0 row's head g, straight from the nibbles.  dev's proven arithmetic
// (kernels.cu:1667-1678, attn_split_kernel) and block order: ggml Q4_0, values j and j + 16 share byte j as its low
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

// The debug check's one site: the largest |diff| and the count of its values, into a.check (the 3 maxima, then the
// 3 counts at check + 4 as unsigned long long).
__device__ __forceinline__ void q4_ck_add(float* check, int idx, float diff, unsigned long long count) {
    atomicMax(reinterpret_cast<int*>(&check[idx]), __float_as_int(diff));
    atomicAdd(reinterpret_cast<unsigned long long*>(check + 4) + idx, count);
}

// The scores of a token's heads on one key head (blockIdx.x) against a block of keys (blockIdx.y).  A warp has
// kScoreKeys keys, one at a time: its lanes read the key side by side, once for all of the group's heads, and their
// products with the queries are summed across the warp.  The bias's products are the first n_rel lanes'.
// t0 is the launch's first token among the call's, nk_max the scores a head has room for.  Q4: the fused read.
// CHECK (debug, INKLING2_Q4_CHECK=1): both reads of the same row, the workspace's into k[u], the fused one compared
// against it; the model keeps the workspace's.
template <bool Q4, bool CHECK>
__global__ void ink_score_kernel(InkAttn a, int t0, int nk_max) {
    __shared__ float qs[kMaxPer * 128];
    __shared__ float rs[kMaxPer * 32];
    __shared__ float sinks[kMaxPer];
    __shared__ __half rows[kScoreWarps][128];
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
            if (CHECK) {   // DEBUG: the workspace read the model keeps, and the fused one beside it
                q4_row(a.keys, row, a.n_kv, a.dim, g, rows[warp]);
                lane_halves(rows[warp], lane, lh, k[u]);
                float f[kLaneHalves];
                q4_lane(a.keys, row, a.n_kv, a.dim, g, lane, lh, f);
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c)
                    if (c < lh) m = fmaxf(m, fabsf(f[c] - k[u][c]));
                m = warp_max(m);
                if (lane == 0) q4_ck_add(a.check, 0, m, (unsigned long long) (WARP * lh));
            } else if (Q4) {
                q4_lane(a.keys, row, a.n_kv, a.dim, g, lane, lh, k[u]);
            } else {
                q4_row(a.keys, row, a.n_kv, a.dim, g, rows[warp]);
                lane_halves(rows[warp], lane, lh, k[u]);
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
// added in their order.  Q4: the fused read (q4_lane()).  CHECK (debug): both reads, the workspace's kept.
template <bool Q4, bool CHECK>
__global__ void __launch_bounds__(1024) ink_value_kernel(InkAttn a, int t0, int nk_max, float* parts, int n_parts) {
    extern __shared__ float sums[];   // a warp's, a head of the group: dim
    __shared__ __half rows[kValueWarps][128];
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
            if (CHECK) {   // DEBUG: the workspace read the model keeps, and the fused one beside it
                q4_row(a.vals, row, a.n_kv, a.dim, g, rows[warp]);
                lane_halves(rows[warp], lane, lh, v[u]);
                float f[kLaneHalves];
                q4_lane(a.vals, row, a.n_kv, a.dim, g, lane, lh, f);
                float m = 0.0f;
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c)
                    if (c < lh) m = fmaxf(m, fabsf(f[c] - v[u][c]));
                m = warp_max(m);
                if (lane == 0) q4_ck_add(a.check, 1, m, (unsigned long long) (WARP * lh));
            } else if (Q4) {
                q4_lane(a.vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            } else {
                q4_row(a.vals, row, a.n_kv, a.dim, g, rows[warp]);
                lane_halves(rows[warp], lane, lh, v[u]);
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
    for (int i = threadIdx.x; i < a.dim; i += blockDim.x) {
        float total = 0.0f;
        for (int k = 0; k < n_parts; ++k) total += pt[size_t(k) * a.dim + i];
        const size_t at = (size_t(t) * a.n_head + h) * a.dim + i;
        float v = total * inv;
        if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at]));
        a.out[at] = v;
    }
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
// has one more term of score 0.  The q4_0 rows are expanded into the fp16 shared workspace the fetch fills, so the
// products are the fp16 lane's.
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

// Eight values of a q4_0 cache row's head g from `base`, as halves: value = (nibble - 8) * scale a 32-value block.
// base is a multiple of 8, so the eight are one block's.
__device__ __forceinline__ uint4 q4_eight(const Kvq4& c, long long row, int n_kv, int dim, int g, int base) {
    const int n = n_kv * dim;
    const uint8_t* q = c.quants + (size_t) row * (size_t) (n / 2);
    const __half* sc = (const __half*) c.scales + (size_t) row * (size_t) (n / 32);
    uint32_t h[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int v0 = g * dim + base + 2 * e, b = v0 >> 5;
        const uint8_t b0 = q[size_t(b) * 16 + (v0 & 15)];
        const uint8_t b1 = q[size_t(b) * 16 + ((v0 + 1) & 15)];
        const float scale = __half2float(sc[b]);
        const float x0 = (float) (((v0 & 16) ? (b0 >> 4) : (b0 & 15)) - 8) * scale;
        const float x1 = (float) ((((v0 + 1) & 16) ? (b1 >> 4) : (b1 & 15)) - 8) * scale;
        h[e] = ink_h2(x0, x1);
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
}

// One 32-value block of a q4_0 row's head g as halves, straight from the nibbles: dev's attn_split order
// (kernels.cu:1667-1678): byte j holds values j and j + 16 as its low and high nibbles, scale a block, and
// value = (nibble - 8) * scale.  `blk` is the block within the head; dst is 32 halves.
__device__ __forceinline__ void q4_block_to(__half* dst, const Kvq4& c, long long row, int n_kv, int dim, int g,
                                            int blk) {
    const int width = n_kv * dim;
    const uint8_t* q = c.quants + (size_t) row * (size_t) (width / 2) + (size_t) g * (dim / 2) + (size_t) blk * 16;
    const __half* sc = (const __half*) c.scales + (size_t) row * (size_t) (width / 32) + (size_t) g * (dim / 32);
    const float s = __half2float(sc[blk]);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = q[j];
        dst[j] = __float2half(((float) (b & 15) - 8.f) * s);
        dst[j + 16] = __float2half(((float) (b >> 4) - 8.f) * s);
    }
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
    // product after it are unchanged; the workspace check (CHECK) compares the same two formulas on the staged row.
    __shared__ __align__(16) uint8_t q4row[2][160];   // K quants 0..63, K scales 64..71; V quants 80..143, V scales 144..151
    const auto fetch = [&](int buf, long long k0) {
        const int width = a.n_kv * DIM;
        const auto stage = [&](int slot, long long key, bool whole) {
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
            const int v = threadIdx.x, blk = v >> 5, off = (blk << 4) + (v & 15);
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
            if (CHECK) {   // DEBUG: the workspace route's value, from the same staged row
                const float rk = (float) ((hi ? (kb >> 4) : (kb & 15)) - 8) * ksc;
                const float rv = (float) ((hi ? (vb >> 4) : (vb & 15)) - 8) * vsc;
                q4_ck_add(a.check, 2, fabsf(rk - kx) + fabsf(rv - vx), 2);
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
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));
                a.out[at + 8 * n + e] = v;
            }
    }
}

// The same kernel with the 64-row key tile staged whole: INKLING2_FLASH_V2=1 (off by default, the kernel above runs
// untouched).  The fetch above takes one row at a time, two shared slots in turn, with cp.async, a wait_group and two
// __syncthreads for every row of every tile: 128 barriers and 64 exposed global latencies a tile, with the 12 warps
// waiting on all of them.  Here all 640 copies of a tile (10 a row: K's 4 x 16 B, V's 4 x 16 B, both scales) go into
// one shared 160-byte-a-row staging tile by all 384 threads as one cp.async group, and the copies of the next tile are
// in flight while the current one is expanded and computed.  The expansion, the fp16 shared layout, the mma order and
// the online softmax are the same reads and the same order, so the output is bit-identical; the measured gain on the
// 12,952-token read's launch pattern (24 heads, 8 key heads, 128 values, 8 full layers, q4_0 KV) is 1357 -> 651 ms,
// 6.07 -> 12.67 TFLOPS, in RAW/perf/flash_bench.cu.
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
    // 64..71, V quants 80..143, V scales 144..151), the same slots the row pipeline above fills.
    __shared__ __align__(16) uint8_t q4tile[KEYS][160];
    const int width = a.n_kv * DIM;
    // Ten copies a row, by whichever thread holds the slot; a key outside [lo, hi) is zero-filled by the copy itself.
    const auto issue = [&](long long k0) {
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
    // byte j of the block, value = (nibble - 8) * the block's scale.
    const auto expand = [&](int buf) {
        for (int t = threadIdx.x; t < KEYS * DIM; t += THREADS) {
            const int r = t / DIM, v = t % DIM, blk = v >> 5, off = (blk << 4) + (v & 15);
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
        expand(buf);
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
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));
                a.out[at + 8 * n + e] = v;
            }
    }
}
#endif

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
              int taps, int rows, void* stream) {
    if (rows <= 0) return;
    const float norm = 1.0f / sqrtf((dyn ? 2.0f : 1.0f) * (float) taps + 1.0f);
    ink_conv_kernel<<<grid((size_t) rows * channels, 256), 256, 0, cs(stream)>>>(x, state, w, dyn, out, channels,
                                                                                   heads, taps, rows, norm);
    ink_conv_state_kernel<<<grid(channels, 128), 128, 0, cs(stream)>>>(x, state, channels, taps, rows);
}

void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream) {
    const float norm = 1.0f / sqrtf((float) taps + 1.0f);
    ink_conv_add_kernel<<<grid(channels, 128), 128, 0, cs(stream)>>>(x, state, w, out, acc, keep, a, mode, channels,
                                                                       taps, norm);
}

void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at) {
    if (rows <= 0) return;
    ink_clip_kernel<<<rows * heads, 128, 0, cs(stream)>>>(x, scale, thr, dim, heads, (long long) pos, alpha, floor,
                                                            rows, at);
}

void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ink_head_rms_kernel<<<rows * heads, 128, 0, cs(stream)>>>(x, dim, heads, eps);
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
    // DEBUG (INKLING2_Q4_CHECK=1): the first launch of this site computes both reads and reports the difference; the
    // model keeps the workspace's.  Unset or already reported, this is false and nothing is added.
    static bool checked = false;
    const bool check = a.q4_check && a.check && !checked;
    if (check) cudaMemsetAsync(a.check, 0, 10 * sizeof(float), s);
    for (int t0 = 0; t0 < a.rows; t0 += chunk) {
        const int m = std::min(chunk, a.rows - t0);
        if (check) {
            ink_score_kernel<true, true><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
        } else if (a.q4_fused) {
            ink_score_kernel<true, false><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
        } else {
            ink_score_kernel<false, false><<<dim3(m * a.n_kv, score_blocks), kScoreWarps * 32, 0, s>>>(a, t0, nk_max);
        }
        ink_softmax_kernel<<<dim3(m * a.n_head), kAttnThreads, 0, s>>>(a, t0, nk_max, norm);
        if (check) {
            ink_value_kernel<true, true><<<dim3(m * a.n_kv, n_parts), warps * 32,
                                            (size_t) warps * group * a.dim * sizeof(float), s>>>(a, t0, nk_max, parts,
                                                                                                 n_parts);
        } else if (a.q4_fused) {
            ink_value_kernel<true, false><<<dim3(m * a.n_kv, n_parts), warps * 32,
                                             (size_t) warps * group * a.dim * sizeof(float), s>>>(a, t0, nk_max, parts,
                                                                                                  n_parts);
        } else {
            ink_value_kernel<false, false><<<dim3(m * a.n_kv, n_parts), warps * 32,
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
    // DEBUG (INKLING2_Q4_CHECK=1): the first fetch computes both the block expand and the workspace expansion and
    // reports the difference; the shared layout keeps the workspace's.  Unset or reported, nothing is added.
    static bool checked = false;
    const bool check = a.q4_check && a.check && !checked;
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
    // INKLING2_FLASH_V2=1 (off by default): the whole-tile staging kernel below, which does the same reads in the same
    // order.  Named on stderr once when on, as the other switches are.
    static const bool v2 = [] {
        const char* v = std::getenv("INKLING2_FLASH_V2");
        const bool off = v != nullptr && v[0] == '0';
        if (off) std::fprintf(stderr, "strata-poly: INKLING2_FLASH_V2=0: flash attention keeps the row-at-a-time fetch\n");
        return !off;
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

}  // namespace strata::poly
