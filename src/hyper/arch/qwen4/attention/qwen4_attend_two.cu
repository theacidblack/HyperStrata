// src/hyper/arch/qwen4/attention/qwen4_attend_two.cu - the two-cell decode kernel behind qwen4_attend_two.hpp.
//
// Ported from the reference two-cell decode form,
// attn_chunk_pre75_body with NC = 2: two KV cells a step in the score phase, the four-cell value fold, and
// the reduce12 scatter reduction. A reference measurement of that kernel was 83 -> 55 us a
// layer at 4K on another card; this engine's gain is PENDING until a same-binary A/B here.
//
// Tailoring to this engine, and what did not survive it:
// - Group 8, not 12. part[16] still carries the eight real heads with part[8..15] zero, so reduce12
//   runs unchanged and heads 8..15 are never written (head_of_lane >= 8 lanes store nothing).
// - Our q4_0 layout, not the reference pool blocks: scales live in their own arrays (ks/vs, a half a 32), the code
//   bytes are bare. load_k8 below is the load8_q4 form repointed at that layout (the same indexing
//   qwen4_attend_flash.cuh's flash_load_tile and qwen4_attend_mask.cu's mask_key use), and the value load is
//   the load_v1 q4_0 form on the same layout.
// - Our selection, not the reference ids/step arrays: thread 0 of each CTA walks the row's AttendMaskWalk - the
//   top 512 complete blocks (kQsaTopBlocks when sel_stride is the production ceiling: 512 blocks, four
//   positions a block) plus the trailing incomplete block, always - in the walk's ascending order, and
//   fills this CTA's 64 cells from it. The indexer (MQA, 128 wide, ratio 4) only ever produces that
//   selection; pooling before norm before RoPE and the rectified score are upstream of this file and
//   untouched. A walk the direct path cannot reproduce (dense, or a selection breaking the walk's
//   contract) runs entirely inside chunk 0, as the flash split arm's plain walk does.
// - No page table: positions index the contiguous cache directly, through row_slot when the caller passes
//   one. A -1 slot masks the cell instead of being read, where the flash arm dereferences what it is given.
// - Probabilities get their own shared array instead of aliasing sq (the reference storage trick): a loop-all
//   CTA reuses sq for its second and later chunks, so sq must survive the softmax. Storage only.
// - Not shipped: the query swizzle, the lane-cell score form, DPP/HIP shuffles and merge-v2. The merge here
//   is the plain attn_merge_kernel arithmetic (ascending chunks, -FLT_MAX chunks skipped), which is
//   the order the bit-exact claim in the header is made against.
//
// Accumulation order per value (the header states the scope): score dots are the left-associated
// eight-product expression; reduce12 pairs operands exactly as warp_sum's xor butterfly does; the value
// fold loads four cells' V elements together, then folds cell c, c+1, c+2, c+3 in that order into every
// head accumulator. Loads move; adds do not.
#include "qwen4_attend_two.hpp"
#include "qwen4_attend_mask.hpp"  // AttendMaskWalk: the one selection walk flash and mask also use

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace hyper::qwen4 {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8 warps, one query head a warp in the softmax phase

__device__ __forceinline__ float two_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float two_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The reduce12 form (the DPP=false form): the twelve heads' lane sums (here heads 8..15 are the zero pad),
// reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1). Every output adds the same two
// operands at every level, so each sum is bit for bit the per-head warp_sum's (float addition commutes),
// for 16 shuffles instead of one warp_sum a head. Lane l ends holding head head_of_lane(l); lanes l and
// l^1 agree.
__device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

__device__ __forceinline__ int two_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

__device__ __forceinline__ float two_scale_at(const uint16_t* s) {
    return __half2float(__ushort_as_half(*s));
}

// Eight consecutive K values of one cached position, dimensions [d0, d0+8), q4_0 on this engine's layout:
// 32 values a block, byte m carries value 32b+m in its low nibble and 32b+m+16 in its high nibble, one
// half scale a block in ks. The strides are the caller's (bytes a token over all KV heads, scales a token
// over all KV heads, and this KV head's offsets in those units), exactly as flash_load_tile indexes them.
__device__ __forceinline__ void two_load_k8(const uint8_t* kq, const uint16_t* ks, int64_t p, size_t krow,
                                            size_t srow, size_t kstride, size_t sstride, int d0, float* out) {
    const int b = d0 >> 5;
    const int rem = d0 & 31;
    const uint8_t* bytes = kq + (size_t) p * krow + kstride + (size_t) (16 * b) + (rem < 16 ? rem : rem - 16);
    const float sc = two_scale_at(ks + (size_t) p * srow + sstride + (size_t) b);
    if (rem < 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) ((int) (bytes[j] & 0x0F) - 8) * sc;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) ((int) (bytes[j] >> 4) - 8) * sc;
    }
}

// One V element (dimension d, the value loop's own thread index) of one cached position, q4_0 as above.
__device__ __forceinline__ float two_load_v1(const uint8_t* vq, const uint16_t* vs, int64_t p, size_t krow,
                                             size_t srow, size_t kstride, size_t sstride, int d) {
    const int b = d >> 5;
    const int rem = d & 31;
    const uint8_t byte =
        vq[(size_t) p * krow + kstride + (size_t) (16 * b) + (size_t) (rem & 15)];
    const int nibble = rem < 16 ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
    return (float) nibble * two_scale_at(vs + (size_t) p * srow + sstride + (size_t) b);
}

// One cell's eight probabilities (two broadcast float4 loads) into the eight accumulators: every
// accumulator takes one fmaf, in head order, as the plain per-head loop's does.
__device__ __forceinline__ void two_fold_cell(float (&acc)[kTwoGroup], const float* w, float v) {
    const float4 w0 = reinterpret_cast<const float4*>(w)[0];
    const float4 w1 = reinterpret_cast<const float4*>(w)[1];
    acc[0] = fmaf(w0.x, v, acc[0]);
    acc[1] = fmaf(w0.y, v, acc[1]);
    acc[2] = fmaf(w0.z, v, acc[2]);
    acc[3] = fmaf(w0.w, v, acc[3]);
    acc[4] = fmaf(w1.x, v, acc[4]);
    acc[5] = fmaf(w1.y, v, acc[5]);
    acc[6] = fmaf(w1.z, v, acc[6]);
    acc[7] = fmaf(w1.w, v, acc[7]);
}

// One 64-cell chunk: scores with two cells a step, per-head chunk softmax into cell-major probabilities,
// then the value fold four cells at a time. sq holds this KV head's eight query heads; sp is head-major
// scores, spt cell-major probabilities; srow[c] is the resolved cache row of cell c (-1 masked). On
// return acc[h] is thread t's dimension slice of the chunk's unnormalised value for head h, and
// sMc/sLc[h] that head's chunk max and exp-sum (written by warp h's lane 0). The caller synchronises
// before reading sMc/sLc and before the next chunk overwrites sp/spt.
__device__ __forceinline__ void two_chunk_body(const float* sq, float* sp, float* spt, const int64_t* srow,
                                               int n_here, const uint8_t* kq, const uint16_t* ks,
                                               const uint8_t* vq, const uint16_t* vs, size_t krow, size_t srow_stride,
                                               size_t kstride, size_t sstride, float scale, float* sMc, float* sLc,
                                               float (&acc)[kTwoGroup]) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int hd = two_head_of_lane(lane);
    // Scores: each warp takes cells warp, warp+8, ... in pairs (two KV cells a step); each lane holds 8
    // of the 256 dimensions. A lane's q slice comes out of shared memory once for both cells of the
    // pair, which cuts the shared traffic that bounds this phase by two; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    for (int base = warp; base < kTwoChunk; base += kWarps * 2) {
        const int cc[2] = {base, base + kWarps};
        const bool ok0 = cc[0] < n_here && srow[cc[0]] >= 0;
        const bool ok1 = cc[1] < n_here && srow[cc[1]] >= 0;
        if (ok0 && ok1) {
            float kk[2][8];
            two_load_k8(kq, ks, srow[cc[0]], krow, srow_stride, kstride, sstride, lane * 8, kk[0]);
            two_load_k8(kq, ks, srow[cc[1]], krow, srow_stride, kstride, sstride, lane * 8, kk[1]);
            float pp[2][16];
#pragma unroll
            for (int h = 0; h < kTwoGroup; ++h) {
                const float4 qa = reinterpret_cast<const float4*>(&sq[h * kTwoDim + lane * 8])[0];
                const float4 qb = reinterpret_cast<const float4*>(&sq[h * kTwoDim + lane * 8 + 4])[0];
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int h = kTwoGroup; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12(pp[j], lane);
                if ((lane & 1) == 0 && hd < kTwoGroup) sp[hd * kTwoChunk + cc[j]] = sj * scale;
            }
        } else {
            // A masked or out-of-range cell in the pair: one cell at a time, same expressions.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = cc[j];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < kTwoGroup) sp[lane * kTwoChunk + c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                two_load_k8(kq, ks, srow[c], krow, srow_stride, kstride, sstride, lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < kTwoGroup; ++h) {
                    const float4 qa = reinterpret_cast<const float4*>(&sq[h * kTwoDim + lane * 8])[0];
                    const float4 qb = reinterpret_cast<const float4*>(&sq[h * kTwoDim + lane * 8 + 4])[0];
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = kTwoGroup; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12(part, lane);
                if ((lane & 1) == 0 && hd < kTwoGroup) sp[hd * kTwoChunk + c] = s * scale;
            }
        }
    }
    __syncthreads();
    // Per-head chunk max and exp-sum: warp w handles head w (eight warps, eight heads). Probabilities
    // land cell-major, so the value loop reads one cell's eight weights as two broadcast float4 loads.
    {
        const int h = warp;
        const float a = sp[h * kTwoChunk + lane];
        const float b = sp[h * kTwoChunk + lane + 32];
        const float m = two_warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane * kTwoGroup + h] = ea;
        spt[(lane + 32) * kTwoGroup + h] = eb;
        const float l = two_warp_sum(ea + eb);
        if (lane == 0) {
            sMc[h] = m;
            sLc[h] = l;
        }
    }
    __syncthreads();
    // Values: thread t owns dimension t for all eight heads. The four-cell fold at a time: the four V
    // loads are issued together (the plain loop was one dependent load chain a cell), then folded in
    // ascending cell order, so every accumulator adds in the plain loop's order. A group holding a
    // masked cell leaves the fast loop and the scalar tail finishes the chunk.
#pragma unroll
    for (int h = 0; h < kTwoGroup; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const int64_t r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = two_load_v1(vq, vs, r0, krow, srow_stride, kstride, sstride, t);
        const float v1 = two_load_v1(vq, vs, r1, krow, srow_stride, kstride, sstride, t);
        const float v2 = two_load_v1(vq, vs, r2, krow, srow_stride, kstride, sstride, t);
        const float v3 = two_load_v1(vq, vs, r3, krow, srow_stride, kstride, sstride, t);
        two_fold_cell(acc, &spt[c * kTwoGroup], v0);
        two_fold_cell(acc, &spt[(c + 1) * kTwoGroup], v1);
        two_fold_cell(acc, &spt[(c + 2) * kTwoGroup], v2);
        two_fold_cell(acc, &spt[(c + 3) * kTwoGroup], v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;  // masked above, weight 0
        two_fold_cell(acc, &spt[c * kTwoGroup],
                      two_load_v1(vq, vs, srow[c], krow, srow_stride, kstride, sstride, t));
    }
}

// One CTA is one (query row, KV head, 64-cell chunk) on the direct walk: grid (chunks, n_kv, rows), 256
// threads. Two CTAs loop instead of writing one partial a chunk (the header names the rounding cost):
// chunk 0 when the walk is not direct (dense or a broken selection - it walks to the end, as the flash
// split arm's plain chunk does), and the last chunk when the walk runs past the grid the host sized from
// sel_stride. Every other CTA writes its chunk's partial directly, the plain partial for that chunk.
__global__ void __launch_bounds__(kThreads)
attend_two_chunk_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq,
                        const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vq,
                        const uint16_t* __restrict__ vs, int64_t pos, int rows, int n_head, int n_kv,
                        float scale, const int32_t* __restrict__ sel_block, int sel_stride,
                        const int32_t* __restrict__ sel_tail, float* __restrict__ scratch, int n_chunks,
                        const long long* __restrict__ at_pos, const int32_t* __restrict__ row_slot) {
    __shared__ __align__(16) float sq[kTwoGroup * kTwoDim];
    __shared__ float sp[kTwoGroup * kTwoChunk];
    __shared__ float spt[kTwoChunk * kTwoGroup];
    __shared__ int64_t srow[kTwoChunk];
    __shared__ float sMc[kTwoGroup];
    __shared__ float sLc[kTwoGroup];
    __shared__ int sN;
    __shared__ int sDirect;

    const int chunk = blockIdx.x, kvh = blockIdx.y, row = blockIdx.z;
    if (row >= rows) return;
    const int t = threadIdx.x;
    const int64_t here = (at_pos ? (int64_t) at_pos[0] : pos) + row;
    const size_t krow = (size_t) (n_kv * kTwoDim / 2);
    const size_t srow_stride = (size_t) (n_kv * kTwoDim / 32);
    const size_t kstride = (size_t) kvh * (size_t) (kTwoDim / 2);
    const size_t sstride = (size_t) kvh * (size_t) (kTwoDim / 32);

    const int32_t* sel = sel_block != nullptr
                             ? sel_block + (size_t) row * (size_t) (sel_stride > 0 ? sel_stride : 0)
                             : nullptr;
    const int64_t t_first = sel_tail[2 * (size_t) row];
    const int64_t t_last = sel_tail[2 * (size_t) row + 1];

    // Thread 0's walk fills every chunk this CTA owns; the other threads only consume srow.
    AttendMaskWalk wlk;
    if (t == 0) {
        wlk.init(sel, sel_stride, here, t_first, t_last);
        sDirect = wlk.walk ? 1 : 0;
    }
    const float* qbase = q + ((size_t) row * (size_t) n_head + (size_t) (kvh * kTwoGroup)) * (size_t) kTwoDim;
    for (int i = t; i < kTwoGroup * kTwoDim; i += kThreads) sq[i] = qbase[i];
    __syncthreads();

    const bool direct = sDirect != 0;
    bool owner = false;
    int start_chunk = 0;
    if (direct) {
        owner = true;
        start_chunk = chunk;
    } else {
        owner = (chunk == 0);
    }
    float* part = scratch + (((size_t) row * (size_t) n_kv + (size_t) kvh) * (size_t) n_chunks + (size_t) chunk) *
                                (size_t) kTwoPartFloats;
    if (!owner) {
        // The empty-chunk partial: the merge skips exactly these (m == -FLT_MAX) before reading l/o.
        if (t < kTwoGroup) {
            part[t] = -FLT_MAX;
            part[kTwoGroup + t] = 0.0f;
        }
        return;
    }
    const bool loop_all = !direct || chunk == n_chunks - 1;

    if (t == 0 && start_chunk > 0) {
        int64_t skip = (int64_t) start_chunk * kTwoChunk;
        int64_t p = 0;
        while (skip > 0 && wlk.next(p)) --skip;
    }

    float m_run[kTwoGroup], l_run[kTwoGroup], o_run[kTwoGroup];
    bool have[kTwoGroup];
#pragma unroll
    for (int h = 0; h < kTwoGroup; ++h) {
        m_run[h] = -FLT_MAX;
        l_run[h] = 0.0f;
        o_run[h] = 0.0f;
        have[h] = false;
    }

    for (;;) {
        if (t == 0) {
            for (int i = 0; i < kTwoChunk; ++i) srow[i] = -1;
            int n = 0;
            int64_t p = 0;
            while (n < kTwoChunk && wlk.next(p)) {
                int64_t rp = p;
                if (row_slot != nullptr) rp = (int64_t) row_slot[p];
                srow[n++] = rp;
            }
            sN = n;
        }
        __syncthreads();
        const int n_here = sN;
        if (n_here <= 0) break;
        float acc_c[kTwoGroup];
        two_chunk_body(sq, sp, spt, srow, n_here, kq, ks, vq, vs, krow, srow_stride, kstride, sstride, scale, sMc,
                       sLc, acc_c);
        __syncthreads();
        // Fold this chunk into the running partial (a no-op past the first store on one-chunk CTAs: the
        // first chunk is stored, not merged, so a direct CTA's partial is the plain partial, bit for bit).
#pragma unroll
        for (int h = 0; h < kTwoGroup; ++h) {
            const float mc = sMc[h];
            if (mc == -FLT_MAX) continue;
            if (!have[h]) {
                m_run[h] = mc;
                l_run[h] = sLc[h];
                o_run[h] = acc_c[h];
                have[h] = true;
            } else {
                const float m_new = fmaxf(m_run[h], mc);
                const float alpha = m_run[h] == -FLT_MAX ? 0.0f : __expf(m_run[h] - m_new);
                const float beta = __expf(mc - m_new);
                m_run[h] = m_new;
                l_run[h] = fmaf(sLc[h], beta, l_run[h] * alpha);
                o_run[h] = fmaf(acc_c[h], beta, o_run[h] * alpha);
            }
        }
        if (!loop_all) break;
    }

    if (t < kTwoGroup) {
        part[t] = m_run[t];
        part[kTwoGroup + t] = l_run[t];
    }
    float* obase = part + 2 * kTwoGroup;
#pragma unroll
    for (int h = 0; h < kTwoGroup; ++h) obase[h * kTwoDim + t] = o_run[h];
}

// The merge, in the plain form: chunks folded in ascending order against the final max, -FLT_MAX
// chunks skipped, one division at the end. Grid (n_head, rows), 256 threads a head.
__global__ void __launch_bounds__(kTwoDim)
attend_two_merge_kernel(const float* __restrict__ scratch, int rows, int n_head, int n_kv, int n_chunks,
                        float* __restrict__ out) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int kvh = h / kTwoGroup, hl = h % kTwoGroup;
    const int d = threadIdx.x;
    const float* base = scratch + (((size_t) row * (size_t) n_kv + (size_t) kvh) * (size_t) n_chunks) *
                                      (size_t) kTwoPartFloats;
    float m_final = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) m_final = fmaxf(m_final, base[(size_t) c * kTwoPartFloats + hl]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float* p = base + (size_t) c * kTwoPartFloats;
        const float mc = p[hl];
        if (mc == -FLT_MAX) continue;
        const float w = __expf(mc - m_final);
        l = fmaf(p[kTwoGroup + hl], w, l);
        acc = fmaf(p[2 * kTwoGroup + hl * kTwoDim + d], w, acc);
    }
    out[((size_t) row * (size_t) n_head + (size_t) h) * (size_t) kTwoDim + (size_t) d] = l > 0.0f ? acc / l : 0.0f;
}

}  // namespace

bool attend_two_q4(const float* q, const uint8_t* kq, const uint16_t* ks, const uint8_t* vq, const uint16_t* vs,
                   int64_t pos, int rows, int dim, int n_head, int n_kv, float scale, const int32_t* sel_block,
                   int sel_stride, const int32_t* sel_tail, float* out, void* scratch, void* stream,
                   const long long* at, const int32_t* row_slot) {
    if (!attend_two_enabled()) return false;
    if (rows <= 0 || rows > 65535 || scratch == nullptr || !attend_two_supported(dim, n_head, n_kv)) return false;
    const int chunks = attend_two_chunk_count(sel_stride);
    cudaStream_t s = (cudaStream_t) stream;
    attend_two_chunk_kernel<<<dim3((unsigned) chunks, (unsigned) n_kv, (unsigned) rows), kThreads, 0, s>>>(
        q, kq, ks, vq, vs, pos, rows, n_head, n_kv, scale, sel_block, sel_stride, sel_tail, (float*) scratch, chunks,
        at, row_slot);
    attend_two_merge_kernel<<<dim3((unsigned) n_head, (unsigned) rows), kTwoDim, 0, s>>>((const float*) scratch, rows,
                                                                                         n_head, n_kv, chunks, out);
    return true;
}

}  // namespace hyper::qwen4
