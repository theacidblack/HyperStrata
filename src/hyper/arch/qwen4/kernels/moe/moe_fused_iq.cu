// kernels/moe/moe_fused_iq.cu - the fused IQ pair of moe_fused_iq.hpp: the grouped shape (one launch
// a group for gate+up+SwiGLU+Q8_1, one for down, the down rows in the entries' own rows) over this
// engine's arithmetic. Every row is dotted in kernels/misc/kernels.cu's order (moe_row_dot_t_multi's
// walk: IQ4_XS kbx = tid / 8 stride 16, Q5_K kbx = tid / 16 stride 8, the warp partials added in warp
// order, then the warp's XOR tree), so a row here is the row the unfused sequence and the existing pair
// write, bit for bit. The reference tensor-core staging (512 threads, mma.sync over 64-value stages, an 80-byte
// activation layout) is not copied: it sums in another order and would move the bits. The activation is
// swiglu_clamp_rows_kernel's expression and the image is native_quantize_q8_1()'s, both copied here so
// one launch can do them.
#include "kernels/moe/moe_fused_iq.hpp"
#include "kernels/misc/dp4a.hpp"
#include "kernels/misc/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace hyper::qwen4 {
namespace {

constexpr int kW = 32;

// The CUDA Q8_1 block, as llama.cpp lays it out (36 bytes).
struct FusedQ81 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(FusedQ81) == 36, "Q8_1 is 36 bytes");

// IQ4_XS and Q5_K super-blocks, as kernels/misc/kernels.cu lays them out (136 and 176 bytes).
struct FusedIQ4XS { __half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct FusedQ5K { __half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
static_assert(sizeof(FusedIQ4XS) == 136, "IQ4_XS is 136 bytes");
static_assert(sizeof(FusedQ5K) == 176, "Q5_K is 176 bytes");

__device__ __forceinline__ float fused_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, kW);
    return v;
}

__device__ __forceinline__ float fused_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, kW));
    return v;
}

// IQ4_XS's codebook and the 16-entry byte lookup, as kernels/misc/kernels.cu's moe_iq4nl / moe_table16.
__device__ __align__(4) int8_t fused_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 fused_table16(const int8_t* table, int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ float moe_iq4xs_dot(const FusedIQ4XS* __restrict__ w, const FusedQ81* __restrict__ x,
                                                int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = fused_table16(fused_iq4nl, aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = HYPER_DP4A(v.x, u0, sumi);
        sumi = HYPER_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// The 6-bit scales and mins of Q5_K, branchless (llama.cpp; kernels/misc/kernels.cu's moe_k_scale_min).
__device__ __forceinline__ void moe_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}

__device__ __forceinline__ float moe_q5k_dot(const FusedQ5K* __restrict__ w, const FusedQ81* __restrict__ x,
                                              int iqs) {
    int vl[2], vh[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(w->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(w->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    moe_k_scale_min(w->scales, bq8_offset, aux);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const FusedQ81* bq8i = x + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = HYPER_DP4A(v0i, u[2 * i], HYPER_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = HYPER_DP4A(0x01010101, u[2 * i], HYPER_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm = __half22float2(w->dm);
    return dm.x * sumf_d - dm.y * sumf_m;
}

// Multi-entry row dots (kernels/misc/kernels.cu's moe_row_dot_t_multi): the same kbx walk and warp
// partials per entry, each weight super-block read once per block iteration and applied to every
// entry's column, so the result is bit-identical to calling the single-entry dot per entry.
// `part` holds (kMoeFusedIqWarps - 1) * kW floats per entry.
__device__ __forceinline__ void moe_iq4xs_row_dot_multi(const uint8_t* wrow, const FusedQ81* const* xs, int nent,
                                                        int blocks_per_row, int tid, float* part, float* vals) {
    const int lane = tid & 31, warp = tid >> 5;
    float tmp[kMoeFusedIqGroupMax] = {};
    const int kqs = 4 * (tid % 8);
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += 16) {
        const FusedIQ4XS* wb = reinterpret_cast<const FusedIQ4XS*>(wrow) + kbx;
#pragma unroll
        for (int e = 0; e < kMoeFusedIqGroupMax; ++e) {
            if (e >= nent) break;
            tmp[e] += moe_iq4xs_dot(wb, xs[e] + std::size_t(kbx) * 8, kqs);
        }
    }
    if (warp > 0) {
#pragma unroll
        for (int e = 0; e < kMoeFusedIqGroupMax; ++e)
            if (e < nent) part[(e * (kMoeFusedIqWarps - 1) + warp - 1) * kW + lane] = tmp[e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < kMoeFusedIqGroupMax; ++e) {
            if (e >= nent) break;
            float v = tmp[e];
#pragma unroll
            for (int l = 0; l < kMoeFusedIqWarps - 1; ++l) v += part[(e * (kMoeFusedIqWarps - 1) + l) * kW + lane];
            vals[e] = fused_warp_sum(v);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void moe_q5k_row_dot_multi(const uint8_t* wrow, const FusedQ81* const* xs, int nent,
                                                      int blocks_per_row, int tid, float* part, float* vals) {
    const int lane = tid & 31, warp = tid >> 5;
    float tmp[kMoeFusedIqGroupMax] = {};
    const int kqs = 2 * (tid % 16);
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += 8) {
        const uint8_t* wb = wrow + std::size_t(kbx) * kMoeFusedIqQ5kBytes;
#pragma unroll
        for (int e = 0; e < kMoeFusedIqGroupMax; ++e) {
            if (e >= nent) break;
            const FusedQ81* xb = xs[e] + std::size_t(kbx) * 8;
            tmp[e] += moe_q5k_dot(reinterpret_cast<const FusedQ5K*>(wb), xb, kqs);
        }
    }
    if (warp > 0) {
#pragma unroll
        for (int e = 0; e < kMoeFusedIqGroupMax; ++e)
            if (e < nent) part[(e * (kMoeFusedIqWarps - 1) + warp - 1) * kW + lane] = tmp[e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < kMoeFusedIqGroupMax; ++e) {
            if (e >= nent) break;
            float v = tmp[e];
#pragma unroll
            for (int l = 0; l < kMoeFusedIqWarps - 1; ++l) v += part[(e * (kMoeFusedIqWarps - 1) + l) * kW + lane];
            vals[e] = fused_warp_sum(v);
        }
    }
    __syncthreads();
}

// Kernel 1: every entry of a group, gate + up + SwiGLU + clamp + its Q8_1 block, one launch.
// grid (n_ff / 32, n_groups), 128 threads: blockIdx.x is one Q8_1 block of the intermediate row.
__global__ void __launch_bounds__(kMoeFusedIqThreads)
moe_fused_iq_gu_kernel(const void* const* table, const int32_t* grp_expert, const int32_t* grp_start,
                       const int32_t* ent_tok, const int32_t* ent_slot, const FusedQ81* __restrict__ xq,
                       FusedQ81* __restrict__ hq, int n_groups, int n_embd, int n_ff, std::size_t up_off,
                       std::size_t gu_row, float limit) {
    const int g = int(blockIdx.y);
    if (g >= n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const uint8_t* blob = static_cast<const uint8_t*>(table[grp_expert[g]]);
    const uint8_t* gate = blob;
    const uint8_t* up = blob + up_off;
    const int nb = n_embd / kMoeFusedIqQk;   // weight super-blocks a gate/up row
    const int xb = n_embd / kMoeFusedIqBlock;  // Q8_1 blocks a token
    const int hb = n_ff / kMoeFusedIqBlock;    // Q8_1 blocks an entry's intermediate row
    const int r0 = int(blockIdx.x) * kMoeFusedIqGuTile;
    __shared__ float part[(kMoeFusedIqWarps - 1) * kW * kMoeFusedIqGroupMax];
    __shared__ float sg[kMoeFusedIqGroupMax][kMoeFusedIqGuTile];
    __shared__ float su[kMoeFusedIqGroupMax][kMoeFusedIqGuTile];
    for (int ec = e0; ec < e1; ec += kMoeFusedIqGroupMax) {
        const int ne = min(kMoeFusedIqGroupMax, e1 - ec);
        const FusedQ81* xs[kMoeFusedIqGroupMax];
#pragma unroll
        for (int i = 0; i < kMoeFusedIqGroupMax; ++i) xs[i] = i < ne ? xq + std::size_t(ent_tok[ec + i]) * xb : xq;
        float gv[kMoeFusedIqGroupMax], uv[kMoeFusedIqGroupMax];
        for (int r = 0; r < kMoeFusedIqGuTile; ++r) {
            const int row = r0 + r;
            moe_iq4xs_row_dot_multi(gate + std::size_t(row) * gu_row, xs, ne, nb, tid, part, gv);
            if (warp == 0 && lane == 0) {
#pragma unroll
                for (int i = 0; i < kMoeFusedIqGroupMax; ++i) if (i < ne) sg[i][r] = gv[i];
            }
            moe_iq4xs_row_dot_multi(up + std::size_t(row) * gu_row, xs, ne, nb, tid, part, uv);
            if (warp == 0 && lane == 0) {
#pragma unroll
                for (int i = 0; i < kMoeFusedIqGroupMax; ++i) if (i < ne) su[i][r] = uv[i];
            }
        }
        __syncthreads();
        if (warp == 0) {   // the block's 32 values are one Q8_1 block of an entry's row
#pragma unroll
            for (int i = 0; i < kMoeFusedIqGroupMax; ++i) {
                if (i >= ne) break;
                const float g = fminf(sg[i][lane], limit);
                const float u = fminf(fmaxf(su[i][lane], -limit), limit);
                const float xi = g / (1.0f + expf(-g)) * u;
                const float amax = fused_warp_max(fabsf(xi));
                const float sum = fused_warp_sum(xi);
                const float d = kernels::q8_1_finite(amax / 127.0f);
                FusedQ81* y = hq + std::size_t(ent_slot[ec + i]) * hb + blockIdx.x;
                y->qs[lane] = kernels::q8_1_quant(xi, d, amax);
                if (lane == 0) y->ds = kernels::q8_1_ds(d, sum);
            }
        }
        __syncthreads();
    }
}

// Kernel 2: every entry's down rows into the entry's own rows of `out`, one launch.
// grid (ceil(n_embd / 64), n_groups), 128 threads.
__global__ void __launch_bounds__(kMoeFusedIqThreads)
moe_fused_iq_down_kernel(const void* const* table, const int32_t* grp_expert, const int32_t* grp_start,
                         const int32_t* ent_slot, const FusedQ81* __restrict__ hq, float* __restrict__ out,
                         int n_groups, int n_ff, int n_embd, std::size_t down_off, std::size_t d_row) {
    const int g = int(blockIdx.y);
    if (g >= n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const uint8_t* blob = static_cast<const uint8_t*>(table[grp_expert[g]]);
    const uint8_t* down = blob + down_off;
    const int nb = n_ff / kMoeFusedIqQk;   // weight super-blocks a down row
    const int hb = n_ff / kMoeFusedIqBlock;  // Q8_1 blocks an entry's intermediate row
    const int r0 = int(blockIdx.x) * kMoeFusedIqDownTile;
    __shared__ float part[(kMoeFusedIqWarps - 1) * kW * kMoeFusedIqGroupMax];
    for (int ec = e0; ec < e1; ec += kMoeFusedIqGroupMax) {
        const int ne = min(kMoeFusedIqGroupMax, e1 - ec);
        const FusedQ81* xs[kMoeFusedIqGroupMax];
        float* ys[kMoeFusedIqGroupMax];
#pragma unroll
        for (int i = 0; i < kMoeFusedIqGroupMax; ++i) {
            xs[i] = i < ne ? hq + std::size_t(ent_slot[ec + i]) * hb : hq;
            ys[i] = i < ne ? out + std::size_t(ent_slot[ec + i]) * n_embd : out;
        }
        float vals[kMoeFusedIqGroupMax];
        for (int r = 0; r < kMoeFusedIqDownTile; ++r) {
            const int row = r0 + r;
            if (row >= n_embd) break;
            moe_q5k_row_dot_multi(down + std::size_t(row) * d_row, xs, ne, nb, tid, part, vals);
            if (warp == 0 && lane == 0) {
#pragma unroll
                for (int i = 0; i < kMoeFusedIqGroupMax; ++i) if (i < ne) ys[i][row] = vals[i];
            }
        }
    }
}

int g_fused_iq_launches = 0;

}  // namespace

void moe_fused_iq_launch(const MoeFusedIqArgs& a, void* stream) {
    g_fused_iq_launches = 0;
    if (a.table == nullptr || a.grp_expert == nullptr || a.grp_start == nullptr || a.ent_tok == nullptr ||
        a.ent_slot == nullptr || a.xq == nullptr || a.hq == nullptr || a.out == nullptr)
        return;
    if (!moe_fused_iq_supported(a.n_embd, a.n_ff, a.gu_type, a.down_type)) return;
    if (a.n_groups < 1) return;
    if (a.gu_row != moe_fused_iq_gu_row_bytes(a.n_embd) || a.d_row != moe_fused_iq_down_row_bytes(a.n_ff))
        return;   // the row strides the kernels read, or nothing runs
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 gu_grid(unsigned(moe_fused_iq_gu_blocks(a.n_ff)), unsigned(a.n_groups));
    const dim3 d_grid(unsigned(moe_fused_iq_down_blocks(a.n_embd)), unsigned(a.n_groups));
    moe_fused_iq_gu_kernel<<<gu_grid, kMoeFusedIqThreads, 0, s>>>(
        a.table, a.grp_expert, a.grp_start, a.ent_tok, a.ent_slot, static_cast<const FusedQ81*>(a.xq),
        static_cast<FusedQ81*>(a.hq), a.n_groups, a.n_embd, a.n_ff, a.up_off, a.gu_row, a.limit);
    moe_fused_iq_down_kernel<<<d_grid, kMoeFusedIqThreads, 0, s>>>(
        a.table, a.grp_expert, a.grp_start, a.ent_slot, static_cast<const FusedQ81*>(a.hq), a.out, a.n_groups,
        a.n_ff, a.n_embd, a.down_off, a.d_row);
    g_fused_iq_launches = 2;
}

int moe_fused_iq_last_launches() { return g_fused_iq_launches; }

}  // namespace hyper::qwen4
