// src/hyper/arch/qwen4/experts/shexp_fold.cu - the shared expert as row 0 of the routed expert grid, inside the
// Qwen4 unit.
//
// Grid geometry (n_ff = 512, n_embd = 2048, the shared expert's shape):
//   gate/up grid : 512 threads (16 warps), grid (n_ff/32, 1 + grid.count).  64 rows a block for the routed rows
//                  (2*n_ff/64 == n_ff/32, so one grid serves both); 32 gate + 32 up rows a block for the shared
//                  expert, whose swiglu and Q8_1 image then fit in the same block, and grid.x == 0's block also
//                  writes the scalar gate dot for every token.
//   down grid    : 512 threads (16 warps), grid (n_embd/64, 1 + grid.count). 64 rows a block, shared and routed;
//                  the shared rows write down * sigmoid(gate), which is mul_sigmoid_kernel's own result.
//
// Numerically this is the engine's own sequence, not a re-derivation: row_dot() calls Fmt<TY>::dot over the row's
// GGUF blocks in the same lane-strided order and the same warp tree native_gu_kernel / native_down_kernel use, the
// shared expert's gate/up image is qwen4_shexp.cu's own swiglu and Q8_1 arithmetic, the scalar gate is
// gemv_kernel<float>'s strided read and block tree (kernels/misc/kernels.cu, block_sum), and the shared down row
// writes `dot * sigmoid(gate)` as mul_sigmoid_kernel does.  So the fold's two launches carry the whole of the
// six-call chain: gate lin, up lin, swiglu_clamp, down lin, the gate_inp lin and mul_sigmoid.
//
// Provenance: the 9-row layout follows the reference engines' folded shared expert (RAW/ref/strata-src,
// kernels/cuda/moe_sh9_q4.cuh, commit 632426f71); the dot products, block layouts and codebook grids are
// llama.cpp's (MIT, pinned ggml source tree's ggml-common.h), as everywhere in this unit.
#include "experts/shexp_fold.hpp"

#include "kernels/misc/dp4a.hpp"
#include "platform/gpu_tier.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstddef>
#include <cstdint>

namespace hyper::qwen4 {
namespace {

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int fold_get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int fold_get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
__device__ __forceinline__ int2 fold_table16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t sel = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
#define fold_dp4a(a, b, c) HYPER_DP4A((a), (b), (c))

__device__ __forceinline__ float fold_dot_iq4_xs(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                 const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = fold_get_int_b4(bq4->qs, iqs + j);
        const int2 v = fold_table16(aux_q4, kvalues_iq4nl);
        const int u0 = fold_get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = fold_get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = fold_dp4a(v.x, u0, sumi);
        sumi = fold_dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

__device__ __forceinline__ void fold_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
__device__ __forceinline__ float fold_dot_q5k(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                              const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2], vh[2], u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0]; vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset; vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    fold_k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i, v1i = vl1i | vh1i;
        const int dot1 = fold_dp4a(v0i, u[2 * i + 0], fold_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = fold_dp4a(0x01010101, u[2 * i + 0], fold_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(bq5_K->dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
// The vector-dot ratio per format, as iq_kernels.cu defines it (ggml-common.h has QI*, not VDR*).
constexpr int VDR_Q8_0 = 2, VDR_Q5_K = 2;

__device__ __forceinline__ float fold_dot_q8_0(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                               const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = fold_dp4a(fold_get_int_b2(bq8_0->qs, iqs + i), fold_get_int_b4(bq8_1->qs, iqs + i), sumi);
    return __half2float(bq8_0->d) * __low2float(bq8_1->ds) * ((float) sumi);
}

// ---------------------------------------------------------------- the per-type rows (iq_kernels.cu Fmt<>)

template <int TY>
struct FoldFmt;
template <>
struct FoldFmt<23> {
    static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fold_dot_iq4_xs(v, y, kbx, iqs); }
};
template <>
struct FoldFmt<8> {
    static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fold_dot_q8_0(v, y, kbx, iqs); }
};
template <>
struct FoldFmt<13> {
    static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fold_dot_q5k(v, y, kbx, iqs); }
};

__device__ __forceinline__ float fold_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float fold_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/// kernels/misc/kernels.cu's block_sum, reproduced with a 512-thread block: the warp tree, then the serial sum over
/// the block's 16 warps.  The scalar gate must come out to the bit lin(gate_inp) gives, so this is gemv_kernel's
/// own reduction and not a share of it.
__device__ __forceinline__ float fold_block_sum(float x, float* part) {
    x = fold_warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < (int) (blockDim.x / 32); ++k) s += part[k];
    __syncthreads();   // part is free again
    return s;
}

/// One weight row against one Q8_1 activation, the whole warp: call k = (block, part), lane-strided, then the same
/// XOR tree.  This is native_gu_kernel/native_down_kernel's row_dot, block for block.
template <int TY>
__device__ __forceinline__ float fold_row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = FoldFmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return fold_warp_sum(s);
}

// qwen4_shexp.cu's quantiser helpers, kept identical so the fold's image is the chain's image.
__device__ __forceinline__ float fold_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}
__device__ __forceinline__ signed char fold_q8_code(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (signed char) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

constexpr int kFoldLdsNt = 16;   // tokens a shared-expert chunk

/// Gate/up with the shared expert at blockIdx.y == 0.  Shared rows write the Q8_1 image of h (gate, up, swiglu and
/// the quantiser in this one launch), and grid.x == 0's block writes the scalar gate's dot for every token.  Routed
/// rows (blockIdx.y == 1..grid.count) write their gate and up products, one expert's pointer set a row.
template <int GU>
__global__ void __launch_bounds__(512) fold_gu_kernel(const unsigned char* __restrict__ xq,
                                                      const unsigned char* __restrict__ sh_gate,
                                                      const unsigned char* __restrict__ sh_up, float clamp,
                                                      void* __restrict__ sh_hq,
                                                      const float* __restrict__ gate_inp,
                                                      const float* __restrict__ xn, float* __restrict__ sh_sig,
                                                      ShexpFoldGrid grid, int n_tok, int n_embd, int n_ff,
                                                      int gu_row) {
    __shared__ float res[kFoldLdsNt][64];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb = n_embd / FoldFmt<GU>::qk, xb = n_embd / 32;
    if (blockIdx.y == 0) {
        // The scalar gate first: lin(gate_inp) at n < kStageRows is gemv_f32's one-row block, 512 threads over n_embd,
        // this exact strided read and this exact tree.  Its sigmoid is mul_sigmoid's, in the down grid.
        if (blockIdx.x == 0) {
            __shared__ float gpart[32];
            for (int t = 0; t < n_tok; ++t) {
                const float* xr = xn + (std::size_t) t * n_embd;
                float acc = 0.0f;
                for (int i = tid; i < n_embd; i += 512) acc += gate_inp[i] * xr[i];
                acc = fold_block_sum(acc, gpart);
                if (tid == 0) sh_sig[t] = acc;
            }
        }
        // This block owns h values [r0, r0 + 32): one whole Q8_1 block of h.
        const int r0 = (int) blockIdx.x * 32;
        const int hb = n_ff / 32;
        for (int c0 = 0; c0 < n_tok; c0 += kFoldLdsNt) {
            const int cn = min(kFoldLdsNt, n_tok - c0);
            __syncthreads();
            for (int p = 0; p < 2; ++p) {
                const int i0 = p * 32 + warp, i1 = i0 + 16;
                const unsigned char* w0 = (i0 < 32 ? sh_gate : sh_up) + (std::size_t) (r0 + (i0 & 31)) * gu_row;
                const unsigned char* w1 = (i1 < 32 ? sh_gate : sh_up) + (std::size_t) (r0 + (i1 & 31)) * gu_row;
                for (int j = 0; j < cn; ++j) {
                    const block_q8_1* x =
                        (const block_q8_1*) (xq + (std::size_t) (c0 + j) * xb * sizeof(block_q8_1));
                    const float a = fold_row_dot<GU>((const uint8_t*) w0, x, nb, lane);
                    const float b = fold_row_dot<GU>((const uint8_t*) w1, x, nb, lane);
                    if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                }
            }
            __syncthreads();
            if (warp < cn) {
                // qwen4_shexp.cu's swiglu and Q8_1 block: one h value a lane over the block's 32 values.
                const float gv = fminf(res[warp][lane], clamp);
                const float uv = fminf(fmaxf(res[warp][32 + lane], -clamp), clamp);
                const float hv = gv / (1.0f + expf(-gv)) * uv;
                const float amax = fold_warp_max(fabsf(hv));
                const float d = fold_finite(amax / 127.0f);
                const float sum = fold_warp_sum(hv);
                block_q8_1* y = (block_q8_1*) sh_hq + (std::size_t) (c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = fold_q8_code(hv, d, amax);
                if (lane == 0) y->ds = __halves2half2(__float2half(d), __float2half(fold_finite(sum)));
            }
        }
        return;
    }
    // Routed rows: 64 rows a block (2*n_ff/64 == n_ff/32, so the caller's grid.x serves both), one row a slot.
    const int g = (int) blockIdx.y - 1;
    if (g >= grid.count) return;
    const ShexpFoldRow r = grid.row[g];
    if (r.blob == nullptr || r.x == nullptr || r.gu == nullptr) return;
    const unsigned char* blob = (const unsigned char*) r.blob;
    const std::size_t up_off = (std::size_t) n_ff * gu_row;
    const block_q8_1* x = (const block_q8_1*) r.x;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int row[2] = {(int) blockIdx.x * 64 + p * 32 + warp, 0};
        row[1] = row[0] + 16;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr0 = row[h];
            if (rr0 >= 2 * n_ff) continue;
            const bool is_up = rr0 >= n_ff;
            const int rr = is_up ? rr0 - n_ff : rr0;
            const unsigned char* wr = blob + (is_up ? up_off : 0) + (std::size_t) rr * gu_row;
            const float s = fold_row_dot<GU>((const uint8_t*) wr, x, nb, lane);
            if (lane == 0) r.gu[(std::size_t) (is_up ? n_ff + rr : rr)] = s;
        }
    }
}

/// Down with the shared expert at blockIdx.y == 0.  Shared rows write `dot * sigmoid(gate)` (mul_sigmoid_kernel's
/// result, in the same one-multiply order); routed rows write their down product, times their own weight when the
/// caller set one, from their Q8_1 image.
template <int D>
__global__ void __launch_bounds__(512) fold_down_kernel(const void* __restrict__ sh_hq,
                                                        const unsigned char* __restrict__ sh_down,
                                                        const float* __restrict__ sh_sig, float* __restrict__ sh_out,
                                                        ShexpFoldGrid grid, long long down_off, int n_tok,
                                                        int n_embd, int n_ff, int d_row) {
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb = n_ff / FoldFmt<D>::qk, hb = n_ff / 32;
    if (blockIdx.y == 0) {
        for (int p = 0; p < 2; ++p) {
            const int r0 = (int) blockIdx.x * 64 + p * 32 + warp;
            const int r1 = r0 + 16;
            const unsigned char* w0 = sh_down + (std::size_t) r0 * d_row;
            const unsigned char* w1 = sh_down + (std::size_t) r1 * d_row;
            for (int t = 0; t < n_tok; ++t) {
                const block_q8_1* x = (const block_q8_1*) sh_hq + (std::size_t) t * hb;
                const float s0 = fold_row_dot<D>((const uint8_t*) w0, x, nb, lane);
                const float s1 = r1 < n_embd ? fold_row_dot<D>((const uint8_t*) w1, x, nb, lane) : 0.0f;
                const float sg = 1.0f / (1.0f + expf(-sh_sig[t]));
                if (lane == 0) {
                    sh_out[(std::size_t) t * n_embd + r0] = s0 * sg;
                    if (r1 < n_embd) sh_out[(std::size_t) t * n_embd + r1] = s1 * sg;
                }
            }
        }
        return;
    }
    const int g = (int) blockIdx.y - 1;
    if (g >= grid.count) return;
    const ShexpFoldRow r = grid.row[g];
    if (r.blob == nullptr || r.hq == nullptr || r.down == nullptr) return;
    const unsigned char* blob = (const unsigned char*) r.blob;
    const block_q8_1* x = (const block_q8_1*) r.hq;
    const std::size_t d_off = (std::size_t) down_off;
    for (int p = 0; p < 2; ++p) {
        const int r0 = (int) blockIdx.x * 64 + p * 32 + warp;
        const int r1 = r0 + 16;
        const unsigned char* w0 = blob + d_off + (std::size_t) r0 * d_row;
        const unsigned char* w1 = blob + d_off + (std::size_t) r1 * d_row;
        const float s0 = fold_row_dot<D>((const uint8_t*) w0, x, nb, lane);
        const float s1 = r1 < n_embd ? fold_row_dot<D>((const uint8_t*) w1, x, nb, lane) : 0.0f;
        if (lane == 0) {
            r.down[r0] = s0 * r.weight;
            if (r1 < n_embd) r.down[r1] = s1 * r.weight;
        }
    }
}

uint64_t g_last_launches = 0;

int gu_row_bytes(int type, int n_embd) {
    return type == kShexpFoldQ8_0 ? (n_embd / 32) * 34 : (n_embd / 256) * 136;
}
int down_row_bytes(int type, int n_ff) {
    return type == kShexpFoldQ8_0 ? (n_ff / 32) * 34 : (n_ff / 256) * 176;
}

}  // namespace

int shexp_fold_down_type(int gu_type) noexcept {
    if (gu_type == kShexpFoldIq4Xs) return kShexpFoldQ5K;
    if (gu_type == kShexpFoldQ8_0) return kShexpFoldQ8_0;
    return -1;
}

const char* shexp_fold_refusal(int n_ff, int n_embd, int type) noexcept {
    if (n_embd <= 0 || n_ff <= 0) return "qwen4 shared-expert fold: n_embd/n_ff must be positive";
    if (n_ff % 32 != 0) return "qwen4 shared-expert fold: n_ff is not whole 32-value Q8_1 blocks";
    if (n_embd % 64 != 0) return "qwen4 shared-expert fold: n_embd is not whole 64-row down blocks";
    if (type != kShexpFoldIq4Xs && type != kShexpFoldQ8_0)
        return "qwen4 shared-expert fold: gate/up type has no folded row (only IQ4_XS 23 and Q8_0 8)";
    const int qk_gu = type == kShexpFoldQ8_0 ? 32 : 256;
    if (n_embd % qk_gu != 0) return "qwen4 shared-expert fold: n_embd is not whole gate/up blocks";
    if (n_ff % 256 != 0) return "qwen4 shared-expert fold: n_ff is not whole 256-value down blocks";
    // The scalar gate rides the gate/up grid's one block a 32-value chunk of h, 512 threads: that is gemv_kernel's
    // own thread count only over (1024, 2048] values (kernels/misc/kernels.cu, sum_threads).  A wider or narrower
    // n_embd would sum in another order and the gate would not be the chain's own.
    if (n_embd <= 1024 || n_embd > 2048)
        return "qwen4 shared-expert fold: n_embd is outside the 512-thread window (1024, 2048] the gate dot needs";
    return nullptr;
}

bool shexp_fold_supported(int n_ff, int n_embd, int type) noexcept {
    return shexp_fold_refusal(n_ff, n_embd, type) == nullptr;
}

const char* shexp_fold_lane_refusal(int cc) noexcept {
    if (hyper::core::lane_rules(cc) != nullptr) return nullptr;
    return "qwen4 shared-expert fold: lane not in kLaneRules (no folded row compiled for it)";
}

bool shexp_fold_launch(const ShexpFoldArgs& a) noexcept {
    g_last_launches = 0;
    if (a.gu_type != kShexpFoldIq4Xs && a.gu_type != kShexpFoldQ8_0) return false;
    if (a.d_type != shexp_fold_down_type(a.gu_type)) return false;
    if (shexp_fold_refusal((int) a.n_ff, (int) a.n_embd, a.gu_type) != nullptr) return false;
    if (a.n_tok <= 0) return false;
    if (a.xq_q8_1 == nullptr || a.xn == nullptr || a.sh_gate == nullptr || a.sh_up == nullptr ||
        a.sh_down == nullptr || a.gate_inp == nullptr || a.sh_hq == nullptr || a.sh_sig == nullptr ||
        a.sh_out == nullptr)
        return false;
    // A slot row is all or nothing: a grid row this launch cannot read is a refusal, never a skipped row.
    if (a.grid.count < 0 || a.grid.count > kShexpFoldSlotRows) return false;
    for (int g = 0; g < a.grid.count; ++g) {
        const ShexpFoldRow& r = a.grid.row[g];
        if (r.blob == nullptr || r.x == nullptr) return false;
    }

    const int n_embd = (int) a.n_embd, n_ff = (int) a.n_ff;
    const int gu_row = gu_row_bytes(a.gu_type, n_embd);
    const int d_row = down_row_bytes(a.d_type, n_ff);
    const long long down_off = (long long) ((std::size_t) 2 * n_ff * gu_row);
    const unsigned int grid_y = (unsigned int) (a.grid.count + 1);
    cudaStream_t s = (cudaStream_t) a.stream;

    const auto* xq = (const unsigned char*) a.xq_q8_1;
    const auto* sg = (const unsigned char*) a.sh_gate;
    const auto* su = (const unsigned char*) a.sh_up;
    const auto* sd = (const unsigned char*) a.sh_down;
    const float* gi = a.gate_inp;
    const float* xn = a.xn;
    float* sig = a.sh_sig;
    const unsigned int gx_gu = (unsigned int) (n_ff / 32);
    const unsigned int gx_d = (unsigned int) (n_embd / 64);
    const ShexpFoldGrid grid = a.grid;

#define HYPER_SHEXP_FOLD_PAIR(GU, D)                                                                                 \
    do {                                                                                                             \
        fold_gu_kernel<GU><<<dim3(gx_gu, grid_y), 512, 0, s>>>(                                                      \
            xq, sg, su, a.clamp, a.sh_hq, gi, xn, sig, grid, a.n_tok, n_embd, n_ff, gu_row);                         \
        ++g_last_launches;                                                                                           \
        fold_down_kernel<D><<<dim3(gx_d, grid_y), 512, 0, s>>>(                                                      \
            a.sh_hq, sd, a.sh_sig, a.sh_out, grid, down_off, a.n_tok, n_embd, n_ff, d_row);                          \
        ++g_last_launches;                                                                                           \
    } while (0)

    switch (a.gu_type) {
        case kShexpFoldIq4Xs: HYPER_SHEXP_FOLD_PAIR(23, 13); break;
        case kShexpFoldQ8_0: HYPER_SHEXP_FOLD_PAIR(8, 8); break;
        default: return false;
    }
#undef HYPER_SHEXP_FOLD_PAIR

    return true;
}

uint64_t shexp_fold_last_launches() noexcept { return g_last_launches; }

}  // namespace hyper::qwen4
