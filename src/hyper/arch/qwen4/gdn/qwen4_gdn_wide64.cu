// src/hyper/arch/qwen4/gdn/qwen4_gdn_wide64.cu - see qwen4_gdn_wide64.hpp.
//
// The chunked scan of kernels/gdn/gdn_mma.cu (llama.cpp PR 29353, commit
// 7182ef71e6d5dd0c8ea76486fac134fcd25025d4), copied into this engine's gdn module and retiled: C = 16 tokens a
// scan step, V = 64 value columns a block, 8 warps.  What the retile changes is only the block index math
// (slice = blockIdx.x % 2, as gdn_wide64_plan states) and the dropped V=32 overlap arms.  Operands enter shared
// memory as BF16 hi/lo pairs and every tile product is the source's three tensor-core products; lo-by-lo is
// the term dropped, about 2^-16 relative a product.  The state registers and the prefix sums stay FP32.
//
// Trait 1 (output gate): the epilogue at the bottom multiplies by sigmoid(zg), zg loaded from z, the last
//   4096 columns of attn_qkv_gate a token.  No product form and no constant-one detour: today's chain hands
//   the shared step a gate of 1 and divides the constant back out, and this epilogue needs neither, because
//   the scan here writes the pre-norm output directly.
// Trait 2 (state decay): a is already -exp(A_log) as stored.  wide64_log_gates_kernel multiplies the
//   softplus term by it exactly once - the single occurrence the host test counts - and never negates it.
//   The scan exponentiates prefix sums of those products; it never exponentiates A_log again.
//
// Fallback: gdn_wide64_step returns false before any launch when the arm (HYPER_QWEN4_GDN_WIDE64, default
// off) is unset, the shape is not 128 / 32V / 16QK with a full chunk, the resolver's lane gate
// (gdn_wide64_lane_ok, lanes 86/89/120) refuses the card, or the shared-memory opt-in cannot hold the tile.
// The caller then runs today's qwen4_gdn.cu path unchanged.  The kernel body is also compile-guarded to the
// Ampere mma macros, as in the source; dispatch does not rely on that alone.
#include "qwen4_gdn_wide64.hpp"

#include "kernels/gdn/gdn_mma_helpers.cuh"
#include "platform/device.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace hyper::qwen4 {
namespace {

using bf16 = nv_bfloat16;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

// One value a thread over a 128-thread block, summed in warp order then warp partials in order: the same
// reduction the misc kernels' block_sum makes over 4 warps, so the normed inputs are today's, bit for bit.
__device__ __forceinline__ float block_sum4(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) s += part[k];
    __syncthreads();
    return s;
}

template <int R, int C> struct w64_matrix {
    bf16 hi[R * C], lo[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int    i       = index(r, c);
        const auto   h       = __float22bfloat162_rn(x);
        const float2 rounded = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162*>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162*>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) w64_shared {
    w64_matrix<C, kGdnWide64Dim> q, k;
    w64_matrix<C, C> p, inverse;
    w64_matrix<C, V> delta;

    union {
        w64_matrix<kGdnWide64Dim, V> state;
        w64_matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE)
using namespace ggml_cuda_mma;
using acc = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t tile_load(const w64_matrix<R, C>& m, int row, int col, bool low) {
    tile_t       t;
    const bf16*  data = low ? m.lo : m.hi;
    const auto*  packed = reinterpret_cast<const nv_bfloat162*>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
    return t;
}

// B is addressed as B-transpose.  Preserve both BF16 first-order residual terms, as the source does.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void tile_product(acc& c, const w64_matrix<AR, AC>& a, const w64_matrix<BR, BC>& b,
                                              int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = tile_load<a_tile, TA>(a, row, k, false);
        const auto al = tile_load<a_tile, TA>(a, row, k, true);
        const auto bh = tile_load<b_tile, TB>(b, col, k, false);
        const auto bl = tile_load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C>
__device__ __forceinline__ void tile_store(w64_matrix<R, C>& m, const acc& x, int r, int c) {
#pragma unroll
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
}
#endif  // defined(AMPERE_MMA_AVAILABLE)

// One block: V = 64 value columns of one head, advancing C = 16 tokens a step.  Layout is fixed to this
// model's, set by the caller: q/k/v token stride (2*16 + 32) * 128 floats with q at the head's key block,
// k after the 16 key blocks and v after both; gates stride 32 a token; state [head][column][key]; output
// [token][head][column].  The query rows arrive normed, so the source's query scale is 1 here.
__global__ void __launch_bounds__(256, 1) gdn_wide64_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                            const float* __restrict__ v, const float* __restrict__ g,
                                                            const float* __restrict__ beta, float* __restrict__ state,
                                                            float* __restrict__ dst, int n_tokens) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int C = kGdnWide64Chunk;   // 16 tokens
    constexpr int V = kGdnWide64TileV;   // 64 value columns
    constexpr int WARPS = 8;
    constexpr int N = 8;
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "GDN wide64 requires 32-lane warps");
    static_assert(V % N == 0 && kGdnWide64Dim % V == 0, "wide64 tile must divide the head");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto&       s    = *reinterpret_cast<w64_shared<C, V>*>(bytes);
    const int   lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int   slice = blockIdx.x % (kGdnWide64Dim / V);
    const int   h     = (blockIdx.x / (kGdnWide64Dim / V)) % kGdnWide64VHeads;
    const int   v0    = slice * V;
    const int64_t soff  = int64_t(h) * kGdnWide64Dim * kGdnWide64Dim;
    const int64_t qoff  = (h % kGdnWide64KHeads) * kGdnWide64Dim;
    const int64_t voff  = int64_t(h) * kGdnWide64Dim + v0;
    const int64_t goff  = h;
    float*      out   = dst + int64_t(h) * kGdnWide64Dim + v0;
    constexpr int ROW_N = (2 * kGdnWide64KHeads + kGdnWide64VHeads) * kGdnWide64Dim;  // 8192 floats a token
    constexpr int STATE_TILES = (kGdnWide64Dim / 16) * (V / N);
    constexpr int PER_WARP    = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state must divide across warps");
    acc state_reg[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state_reg[j].x[i] = state[soff + (v0 + c + acc::get_j(i)) * kGdnWide64Dim + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4& qq, float4& kk) {
        t += warp;
        qq = kk = make_float4(0, 0, 0, 0);
        if (t < n_tokens) {
            const int64_t off = qoff + t * ROW_N + 4 * lane;
            if ((((uintptr_t)(q + off) | (uintptr_t)(k + off)) & 15) == 0) {
                qq = *reinterpret_cast<const float4*>(q + off);
                kk = *reinterpret_cast<const float4*>(k + off);
            } else {
                qq = make_float4(q[off], q[off + 1], q[off + 2], q[off + 3]);
                kk = make_float4(k[off], k[off + 1], k[off + 2], k[off + 3]);
            }
        }
    };
    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int valid = min(int64_t(C), int64_t(n_tokens) - t0);
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j, d = 4 * lane;
            float4    qq, kk;
            read_qk(t0 + 8 * j, qq, kk);
            s.q.store2(t, d, make_float2(qq.x, qq.y));
            s.q.store2(t, d + 2, make_float2(qq.z, qq.w));
            s.k.store2(t, d, make_float2(kk.x, kk.y));
            s.k.store2(t, d + 2, make_float2(kk.z, kk.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       gg   = t < valid ? g[goff + (t0 + t) * kGdnWide64VHeads] : 0.f;
                const float bb   = t < valid ? beta[goff + (t0 + t) * kGdnWide64VHeads] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = __shfl_up_sync(0xffffffff, gg, offset, 32);
                    if (lane >= offset) {
                        gg += previous;
                    }
                }
                gg += carry;
                if (t < C) {
                    s.prefix[t] = gg;
                    s.beta[t]   = bb;
                }
                carry = __shfl_sync(0xffffffff, gg, 31, 32);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            tile_store(s.scratch.state, state_reg[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        acc base_output[((C / 16) * (V / N) + WARPS - 1) / WARPS];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto project = [&]() {
            for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
                const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
                acc       qs, ks;
                tile_product<kGdnWide64Dim, false, true>(qs, s.q, s.scratch.state, r, c);
                tile_product<kGdnWide64Dim, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = r + acc::get_i(i), vv_col = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? v[voff + (t0 + t) * ROW_N + vv_col] : 0.f;
                    s.delta.store(t, vv_col, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / WARPS].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N); ti += WARPS) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                tile_product<kGdnWide64Dim>(x, s.k, s.k, r, c);
            } else {
                tile_product<kGdnWide64Dim>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float val = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = val * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, val);
                }
            }
        }
        project();
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += WARPS) {
            float x[(C + 31) / 32];
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffff, x[pivot / 32], pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < (C + 31) / 32; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + 31) / 32; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            tile_product<C, false, true>(x, s.inverse, s.delta, r, c);
            tile_store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = warp; ti < (C / 16) * (V / N); ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            tile_product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i), vv_col = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * kGdnWide64VHeads * kGdnWide64Dim + vv_col] = base_output[ti / WARPS].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i / V, vv_col = i % V, j = s.scratch.solved.index(t, vv_col);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, vv_col, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state_reg[j].x[i] *= decay;
            }
            tile_product<C, true, true>(state_reg[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[soff + (v0 + c + acc::get_j(i)) * kGdnWide64Dim + r + acc::get_i(i)] = state_reg[j].x[i];
        }
    }
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)state; (void)dst; (void)n_tokens;
    NO_DEVICE_CODE;
#endif  // defined(AMPERE_MMA_AVAILABLE)
}

// One block a token and key head: the head's q and k, normed in place (the misc kernels' norm).
__global__ void wide64_norm_kernel(float* __restrict__ qkv, float norm_eps) {
    __shared__ float part[8];
    const int   hk  = blockIdx.x % kGdnWide64KHeads;
    const int   j   = threadIdx.x;
    float*      x   = qkv + size_t(blockIdx.x / kGdnWide64KHeads) * (2 * size_t(kGdnWide64KHeads) + kGdnWide64VHeads) * kGdnWide64Dim;
    float*      qp  = x + size_t(hk) * kGdnWide64Dim + j;
    float*      kp  = x + size_t(kGdnWide64Dim) * kGdnWide64KHeads + size_t(hk) * kGdnWide64Dim + j;
    const float qq  = *qp, kk = *kp;
    const float qs  = block_sum4(qq * qq, part);
    const float ks  = block_sum4(kk * kk, part);
    *qp = qq / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(kGdnWide64Dim)));
    *kp = kk / sqrtf(ks + norm_eps);
}

// Per-token log decay into alpha and the share into beta, in place.  The product on the alpha line is the
// one place a[h] enters; the value stored is already the negative exponential's, as the file keeps it.
__global__ void wide64_log_gates_kernel(float* __restrict__ alpha, float* __restrict__ beta,
                                        const float* __restrict__ dt, const float* __restrict__ a, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const int   h  = at % kGdnWide64VHeads;
    const float g  = alpha[at] + dt[h];
    const float ah = a[h];
    alpha[at] = (g > 20.0f ? g : logf(1.0f + expf(g))) * ah;
    beta[at]  = sigmoid(beta[at]);
}

// One block a token and value head: the output's norm, its weights and trait 1's gate.
__global__ void wide64_out_kernel(float* __restrict__ out, const float* __restrict__ z,
                                  const float* __restrict__ o_norm, float norm_eps) {
    __shared__ float part[8];
    const size_t at = size_t(blockIdx.x) * kGdnWide64Dim + threadIdx.x;
    const float  o  = out[at];
    const float  os = block_sum4(o * o, part);
    const float  zg = z[at];
    out[at] = o / sqrtf(os / float(kGdnWide64Dim) + norm_eps) * o_norm[threadIdx.x] * sigmoid(zg);
}

bool wide64_prepare(int device, size_t optin_bytes) {
    static std::once_flag once[16];
    static bool           avail[16] = {};
    if (device < 0 || device >= 16) return false;
    std::call_once(once[device], [&] {
        bool ok = sizeof(w64_shared<kGdnWide64Chunk, kGdnWide64TileV>) <= optin_bytes;
        if (ok) {
            const auto err = cudaFuncSetAttribute(gdn_wide64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  int(sizeof(w64_shared<kGdnWide64Chunk, kGdnWide64TileV>)));
            ok = err == cudaSuccess;
            if (!ok) (void) cudaGetLastError();
        }
        avail[device] = ok;
    });
    return avail[device];
}

}  // namespace

bool gdn_wide64_on() {
    // HYPER_QWEN4_GDN_WIDE64, read once.  Unset or 0: off (the default); non-zero: on, for the A/B.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_GDN_WIDE64");
        return gdn_wide64_arm_on(v);
    }();
    return on;
}

bool gdn_wide64_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s,
                     const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
                     float norm_eps, void* stream) {
    // Every refusal stands before the first mutation: arm, shape, pointers, lane, shared room.  Past the
    // prep launches the inputs are folded and the fallback cannot run, so a launch error there throws.
    if (!gdn_wide64_on()) return false;
    if (!gdn_wide64_shape_ok(dim, n_head, k_heads, rows)) return false;
    if (!qkv || !alpha || !beta || !dt || !a || !s || !z || !o_norm || !out || !stream) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int cc = 0, smem = 0, sms = 0;
    if (!core::device_lane_facts(device, cc, smem, sms)) return false;
    (void) sms;  // the wide64 grid is fixed at 64 blocks; the SM count sets no launch shape here
    if (!gdn_wide64_lane_ok(cc)) return false;
    if (!wide64_prepare(device, size_t(smem))) return false;

    constexpr size_t keys = size_t(kGdnWide64KHeads) * kGdnWide64Dim;
    cudaStream_t     cs   = static_cast<cudaStream_t>(stream);
    wide64_norm_kernel<<<rows * kGdnWide64KHeads, kGdnWide64Dim, 0, cs>>>(qkv, norm_eps);
    wide64_log_gates_kernel<<<(rows * kGdnWide64VHeads + 255) / 256, 256, 0, cs>>>(
        alpha, beta, dt, a, rows * kGdnWide64VHeads);
    gdn_wide64_kernel<<<kGdnWide64Blocks, dim3(32, 8), sizeof(w64_shared<kGdnWide64Chunk, kGdnWide64TileV>), cs>>>(
        qkv, qkv + keys, qkv + 2 * keys, alpha, beta, s, out, rows);
    wide64_out_kernel<<<rows * kGdnWide64VHeads, kGdnWide64Dim, 0, cs>>>(out, z, o_norm, norm_eps);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gdn_wide64_step: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace hyper::qwen4
