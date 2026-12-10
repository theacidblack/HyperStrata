// kernels/moe/moe_persistent.cu - the persistent MoE layer of moe_persistent.hpp: one launch a
// layer, queued work units ((entry, row-tile), gate/up first then down), a per-entry arrival
// counter a down unit spins on, one shared-memory Q8_1 activation image a block reuses, and
// the last block out resetting the queue. Structure from the reference k_fused form: the ticket at ctr[0],
// the arrival increment after a barrier and a fence (353-357), the spin with __nanosleep on
// sm_70+ and a plain volatile spin below (364-372), the activation built once a block per entry
// (373-387), and the reset by the last block (406-415). The arithmetic is not the reference form's: every
// row is dotted in kernels/misc/kernels.cu's order - moe_iq4xs_dot / moe_q5k_dot copied there
// and here, the moe_row_dot_multi / moe_row_dot_t_multi walk (IQ4_XS kbx = tid / 8 stride 16,
// Q5_K kbx = tid / 16 stride 8, warp partials in warp order, then the XOR tree), the
// swiglu_clamp expression and the native_quantize_q8_1 image - so a row here is the row
// moe_gu_q_kernel<1> / moe_down_q_kernel<3> write, bit for bit. One entry a unit, so the
// multi-entry dots run at nent = 1; their per-entry sum is the single-entry dot's sum, in the
// same order (kernels/misc/kernels.cu:3696-3697).
#include "kernels/moe/moe_persistent.hpp"
#include "kernels/misc/dp4a.hpp"
#include "kernels/misc/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace hyper::qwen4 {
namespace {

constexpr int kW = 32;

// The CUDA Q8_1 block, as llama.cpp lays it out (36 bytes).
struct PersistentQ81 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(PersistentQ81) == 36, "Q8_1 is 36 bytes");

// IQ4_XS and Q5_K super-blocks, as kernels/misc/kernels.cu lays them out (136 and 176 bytes).
struct PersistentIQ4XS { __half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct PersistentQ5K { __half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
static_assert(sizeof(PersistentIQ4XS) == 136, "IQ4_XS is 136 bytes");
static_assert(sizeof(PersistentQ5K) == 176, "Q5_K is 176 bytes");

__device__ __forceinline__ float persistent_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, kW);
    return v;
}

__device__ __forceinline__ float persistent_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, kW));
    return v;
}

// IQ4_XS's codebook and the 16-entry byte lookup, as kernels/misc/kernels.cu's moe_iq4nl /
// moe_table16 (kernels/misc/kernels.cu:3528-3556).
__device__ __align__(4) int8_t persistent_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 persistent_table16(const int8_t* table, int q4) {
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

__device__ __forceinline__ float moe_iq4xs_dot(const PersistentIQ4XS* __restrict__ w,
                                                const PersistentQ81* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = persistent_table16(persistent_iq4nl, aux_q4);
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

// The 6-bit scales and mins of Q5_K, branchless (llama.cpp; kernels/misc/kernels.cu's
// moe_k_scale_min, kernels/misc/kernels.cu:3578-3588).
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

__device__ __forceinline__ float moe_q5k_dot(const PersistentQ5K* __restrict__ w,
                                             const PersistentQ81* __restrict__ x, int iqs) {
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
        const PersistentQ81* bq8i = x + bq8_offset + i;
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

// Multi-entry row dots (kernels/misc/kernels.cu's moe_row_dot_t_multi, kernels/misc/kernels.cu:
// 3698-3743): the same kbx walk and warp partials per entry, each weight super-block read once
// per block iteration and applied to every entry's column, so the result is bit-identical to
// calling the single-entry dot per entry. This kernel runs them at nent = 1 (one entry a work
// unit). `part` holds (kMoePersistentWarps - 1) * kW floats per entry.
__device__ __forceinline__ void persistent_iq4xs_row_dot_multi(const uint8_t* wrow,
                                                               const PersistentQ81* const* xs, int nent,
                                                               int blocks_per_row, int tid, float* part,
                                                               float* vals) {
    const int lane = tid & 31, warp = tid >> 5;
    float tmp[kMoePersistentGroupMax] = {};
    const int kqs = 4 * (tid % 8);
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += 16) {
        const PersistentIQ4XS* wb = reinterpret_cast<const PersistentIQ4XS*>(wrow) + kbx;
#pragma unroll
        for (int e = 0; e < kMoePersistentGroupMax; ++e) {
            if (e >= nent) break;
            tmp[e] += moe_iq4xs_dot(wb, xs[e] + std::size_t(kbx) * 8, kqs);
        }
    }
    if (warp > 0) {
#pragma unroll
        for (int e = 0; e < kMoePersistentGroupMax; ++e)
            if (e < nent) part[(e * (kMoePersistentWarps - 1) + warp - 1) * kW + lane] = tmp[e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < kMoePersistentGroupMax; ++e) {
            if (e >= nent) break;
            float v = tmp[e];
#pragma unroll
            for (int l = 0; l < kMoePersistentWarps - 1; ++l) v += part[(e * (kMoePersistentWarps - 1) + l) * kW + lane];
            vals[e] = persistent_warp_sum(v);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void persistent_q5k_row_dot_multi(const uint8_t* wrow,
                                                             const PersistentQ81* const* xs, int nent,
                                                             int blocks_per_row, int tid, float* part,
                                                             float* vals) {
    const int lane = tid & 31, warp = tid >> 5;
    float tmp[kMoePersistentGroupMax] = {};
    const int kqs = 2 * (tid % 16);
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += 8) {
        const uint8_t* wb = wrow + std::size_t(kbx) * kMoePersistentQ5kBytes;
#pragma unroll
        for (int e = 0; e < kMoePersistentGroupMax; ++e) {
            if (e >= nent) break;
            const PersistentQ81* xb = xs[e] + std::size_t(kbx) * 8;
            tmp[e] += moe_q5k_dot(reinterpret_cast<const PersistentQ5K*>(wb), xb, kqs);
        }
    }
    if (warp > 0) {
#pragma unroll
        for (int e = 0; e < kMoePersistentGroupMax; ++e)
            if (e < nent) part[(e * (kMoePersistentWarps - 1) + warp - 1) * kW + lane] = tmp[e];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < kMoePersistentGroupMax; ++e) {
            if (e >= nent) break;
            float v = tmp[e];
#pragma unroll
            for (int l = 0; l < kMoePersistentWarps - 1; ++l) v += part[(e * (kMoePersistentWarps - 1) + l) * kW + lane];
            vals[e] = persistent_warp_sum(v);
        }
    }
    __syncthreads();
}

// One token's experts in one launch: the queue, the spin and the reset are
// the reference k_fused form, verbatim in structure; only the dots,
// the swiglu-clamp-quantize epilogue and the down rows are this engine's. ctr[0] is the ticket,
// ctr[1] the exit count, ctr[2 + p] entry p's gate/up arrival counter.
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

__global__ void __launch_bounds__(kMoePersistentThreads)
moe_persistent_kernel(const void* const* table, const int32_t* ent_expert, const int32_t* ent_tok,
                      const int32_t* ent_slot, const PersistentQ81* __restrict__ xq,
                      PersistentQ81* __restrict__ hq, float* __restrict__ out, int32_t* ctr,
                      int n_entries, int n_embd, int n_ff, std::size_t up_off, std::size_t gu_row,
                      std::size_t down_off, std::size_t d_row, float limit) {
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int s_unit;
    float* part = reinterpret_cast<float*>(smem);
    float* sg = part + kMoePersistentPartFloats;                    // [kMoePersistentGroupMax][kMoePersistentGuTile]
    float* su = sg + kMoePersistentTileFloats;                      // [kMoePersistentGroupMax][kMoePersistentGuTile]
    PersistentQ81* act = reinterpret_cast<PersistentQ81*>(smem + kMoePersistentActOffsetBytes);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int nb_gu = n_embd / kMoePersistentQk;     // weight super-blocks a gate/up row
    const int nb_down = n_ff / kMoePersistentQk;     // weight super-blocks a down row
    const int xb = n_embd / kMoePersistentBlock;     // Q8_1 blocks a token
    const int hb = n_ff / kMoePersistentBlock;       // Q8_1 blocks an entry's intermediate row
    const int u1 = n_ff / kMoePersistentGuTile;                                 // gate/up units an entry
    const int u2 = (n_embd + kMoePersistentDownTile - 1) / kMoePersistentDownTile;  // down units an entry
    const int n1 = n_entries * u1;
    const int n2 = n_entries * u2;
    int cur = -1;   // the entry whose activation image `act` holds; -1: none built yet
    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        __syncthreads();
        const int u = s_unit;
        __syncthreads();
        if (u >= n1 + n2) break;
        if (u < n1) {   // gate/up rows of entry p, one 32-row tile: gate + up + SwiGLU + Q8_1
            const int p = u / u1, tile = u % u1;
            const int r0 = tile * kMoePersistentGuTile;
            const uint8_t* blob = static_cast<const uint8_t*>(table[ent_expert[p]]);
            const uint8_t* gate = blob;
            const uint8_t* up = blob + up_off;
            const PersistentQ81* xs[kMoePersistentGroupMax];
#pragma unroll
            for (int i = 0; i < kMoePersistentGroupMax; ++i) xs[i] = i < 1 ? xq + std::size_t(ent_tok[p]) * xb : xq;
            float gv[kMoePersistentGroupMax], uv[kMoePersistentGroupMax];
            for (int r = 0; r < kMoePersistentGuTile; ++r) {
                const int row = r0 + r;
                persistent_iq4xs_row_dot_multi(gate + std::size_t(row) * gu_row, xs, 1, nb_gu, tid, part, gv);
                if (warp == 0 && lane == 0) {
#pragma unroll
                    for (int i = 0; i < kMoePersistentGroupMax; ++i) if (i < 1) sg[i * kMoePersistentGuTile + r] = gv[i];
                }
                persistent_iq4xs_row_dot_multi(up + std::size_t(row) * gu_row, xs, 1, nb_gu, tid, part, uv);
                if (warp == 0 && lane == 0) {
#pragma unroll
                    for (int i = 0; i < kMoePersistentGroupMax; ++i) if (i < 1) su[i * kMoePersistentGuTile + r] = uv[i];
                }
            }
            __syncthreads();
            if (warp == 0) {   // the tile's 32 values are one Q8_1 block of the entry's row
                const float g = fminf(sg[lane], limit);
                const float upv = fminf(fmaxf(su[lane], -limit), limit);
                const float xi = g / (1.0f + expf(-g)) * upv;
                const float amax = persistent_warp_max(fabsf(xi));
                const float sum = persistent_warp_sum(xi);
                const float d = kernels::q8_1_finite(amax / 127.0f);
                PersistentQ81* y = hq + std::size_t(ent_slot[p]) * hb + tile;
                y->qs[lane] = kernels::q8_1_quant(xi, d, amax);
                if (lane == 0) y->ds = kernels::q8_1_ds(d, sum);
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {   // down rows of entry p, one 64-row tile, against its shared activation image
            const int v = u - n1, p = v / u2, rbase = (v % u2) * kMoePersistentDownTile;
            if (cur != p) {   // this entry's image: wait for its gate/up units, then build it once
                if (tid == 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
#else
                    while (ld_volatile_int(&ctr[2 + p]) < u1) {}   // __nanosleep is sm_70+ (Pascal: plain spin on the volatile counter)
#endif
                    __threadfence();
                }
                __syncthreads();
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + std::size_t(ent_slot[p]) * hb);
                uint32_t* dst = reinterpret_cast<uint32_t*>(act);
                const int words = hb * 9;   // 36 bytes a Q8_1 block, a word a copy
                for (int w = tid; w < words; w += kMoePersistentThreads) dst[w] = src[w];
                __syncthreads();
                cur = p;
            }
            const uint8_t* blob = static_cast<const uint8_t*>(table[ent_expert[p]]);
            const uint8_t* down = blob + down_off;
            const PersistentQ81* xs[kMoePersistentGroupMax];
            float* ys[kMoePersistentGroupMax];
#pragma unroll
            for (int i = 0; i < kMoePersistentGroupMax; ++i) {
                xs[i] = act;
                ys[i] = i < 1 ? out + std::size_t(ent_slot[p]) * n_embd : out;
            }
            float vals[kMoePersistentGroupMax];
            for (int r = 0; r < kMoePersistentDownTile; ++r) {
                const int row = rbase + r;
                if (row >= n_embd) break;
                persistent_q5k_row_dot_multi(down + std::size_t(row) * d_row, xs, 1, nb_down, tid, part, vals);
                if (warp == 0 && lane == 0) {
#pragma unroll
                    for (int i = 0; i < kMoePersistentGroupMax; ++i) if (i < 1) ys[i][row] = vals[i];
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {   // the last block out resets the queue and the counters for the next layer / step
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < n_entries; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

int g_persistent_launches = 0;

}  // namespace

bool moe_persistent_launch(const MoePersistentArgs& a, void* stream) {
    g_persistent_launches = 0;
    if (a.table == nullptr || a.ent_expert == nullptr || a.ent_tok == nullptr || a.ent_slot == nullptr ||
        a.xq == nullptr || a.hq == nullptr || a.out == nullptr || a.ctr == nullptr)
        return false;
    if (!moe_persistent_supported(a.n_embd, a.n_ff, uint32_t(a.gu_type), uint32_t(a.d_type))) return false;
    if (a.n_entries < 1 || a.sm_count < 1) return false;
    if (a.gu_row != moe_persistent_gu_row_bytes(a.n_embd) || a.d_row != moe_persistent_down_row_bytes(a.n_ff))
        return false;   // the row strides the kernels read, or nothing runs
    const int units = moe_persistent_units(a.n_entries, a.n_embd, a.n_ff);
    const int ctas = moe_persistent_ctas(a.sm_count, units);
    if (ctas < 1) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    moe_persistent_kernel<<<ctas, kMoePersistentThreads, moe_persistent_smem_bytes(a.n_ff), s>>>(
        a.table, a.ent_expert, a.ent_tok, a.ent_slot, static_cast<const PersistentQ81*>(a.xq),
        static_cast<PersistentQ81*>(a.hq), a.out, a.ctr, a.n_entries, a.n_embd, a.n_ff, a.up_off, a.gu_row,
        a.down_off, a.d_row, a.limit);
    g_persistent_launches = 1;
    return true;
}

int moe_persistent_last_launches() { return g_persistent_launches; }

}  // namespace hyper::qwen4
