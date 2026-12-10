// src/hyper/arch/qwen4/drafter/qwen4_mtp.cu - the MTP block's input packing, inside the Qwen4 unit.
#include "qwen4_mtp.hpp"

#include "drafter/argmax_multi.hpp"
#include "kernels/misc/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace hyper::qwen4 {
namespace {

__global__ void mtp_pack_kernel(const float* __restrict__ en, const float* __restrict__ hn,
                                float* __restrict__ cat, int e, int hc, long long total) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long row = i / (2LL * e);
        const int lane = (int) (i - row * 2LL * e);
        cat[i] = mtp_pack_value(en, hn, row, lane, e, hc);
    }
}

}  // namespace

void mtp_pack(const float* en, const float* hn, float* cat, int e, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const long long total = mtp_pack_total(e, hc, rows);
    const int grid = (int) ((total + 255) / 256 < 65535 ? (total + 255) / 256 : 65535);
    mtp_pack_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(en, hn, cat, e, hc, total);
}

// The draft head over candidate rows.  output.weight is 540 MB a token; a draft step reads it again, so a guess
// that scores a few recent tokens reads a few rows instead of the whole matrix.  The accumulation is the layer
// head's Q8_0 GEMV order exactly (kernels/misc/kernels.cu, q8_0_head_tile_kernel with ROWS = 1): the same block a
// thread group, the same two dp4a an activation block, the same cross-warp partials and warp tree.  Only the row
// address changes, so a candidate row's score is the full head's score for that row to the bit.
namespace {

constexpr int kHeadWarp = 32;
constexpr int kHeadWarps = 4;                        // native_mmvq's one-column block (WARPS there)
constexpr int kHeadBpi = 2 * kHeadWarps * kHeadWarp / 8;   // 32 activation blocks a step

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

__device__ __forceinline__ int head_int2(const int8_t* p, int i32) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return int(h[2 * i32]) | (int(h[2 * i32 + 1]) << 16);
}

__device__ __forceinline__ float head_warp_sum(float x) {
#pragma unroll
    for (int o = kHeadWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, kHeadWarp);
    return x;
}

__global__ void head_subset_kernel(const HeadQ80Block* __restrict__ w, const HeadQ81Block* __restrict__ x,
                                   const int32_t* __restrict__ rows, float* __restrict__ y, int n_in, int n_out,
                                   int n_rows) {
    const int c = int(blockIdx.x);
    if (c >= n_rows) return;
    const int row = rows[c];
    if (row < 0 || row >= n_out) return;
    const int tid = kHeadWarp * int(threadIdx.y) + int(threadIdx.x);
    const int bpr = n_in / 32;
    const int kqs = 2 * (tid % 4);
    float tmp = 0.f;
    for (int kbx = tid / 4; kbx < bpr; kbx += kHeadBpi) {
        const HeadQ81Block* xb = x + kbx;
        const float d1 = __low2float(xb->ds);
        const int u0 = head_int2(xb->qs, kqs);
        const int u1 = head_int2(xb->qs, kqs + 1);
        const HeadQ80Block* wr = w + std::size_t(row) * bpr + kbx;
        int sumi = HYPER_DP4A(head_int2(wr->qs, kqs), u0, 0);
        sumi = HYPER_DP4A(head_int2(wr->qs, kqs + 1), u1, sumi);
        tmp += (float) wr->d * d1 * (float) sumi;
    }
    __shared__ float partial[kHeadWarps - 1][kHeadWarp];
    if (threadIdx.y > 0) partial[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int l = 0; l < kHeadWarps - 1; ++l) tmp += partial[l][threadIdx.x];
    tmp = head_warp_sum(tmp);
    if (threadIdx.x == 0) y[row] = tmp;
}

__global__ void head_mask_kernel(float* __restrict__ y, int n) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) y[i] = -INFINITY;
}

// The draft sampler's own bins and reductions.  One block: the vocabulary is walked twice (the maximum, then the
// mass), and the top-p nucleus is cut on a histogram of the same log2 bins the host mirror uses.  Everything lives
// in shared memory, so a guess allocates nothing.
__device__ __forceinline__ float block_max(float v, float* warp) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o, 32));
    const int lane = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5;
    if (lane == 0) warp[wid] = v;
    __syncthreads();
    const int nw = (int(blockDim.x) + 31) >> 5;
    v = threadIdx.x < nw ? warp[threadIdx.x] : -INFINITY;
    if (wid == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o, 32));
        if (lane == 0) warp[0] = v;
    }
    __syncthreads();
    return warp[0];
}

__device__ __forceinline__ float block_sum(float v, float* warp) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, 32);
    const int lane = int(threadIdx.x) & 31, wid = int(threadIdx.x) >> 5;
    if (lane == 0) warp[wid] = v;
    __syncthreads();
    const int nw = (int(blockDim.x) + 31) >> 5;
    v = threadIdx.x < nw ? warp[threadIdx.x] : 0.f;
    if (wid == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, 32);
        if (lane == 0) warp[0] = v;
    }
    __syncthreads();
    return warp[0];
}

__global__ void mtp_draft_kernel(const float* __restrict__ logits, int n, float inv_t, float top_p, float min_p,
                                 MtpDraftPick* __restrict__ out) {
    __shared__ float warp[32];
    __shared__ float hist[kMtpBins];
    __shared__ int top_i;
    __shared__ int reject;
    const int tid = int(threadIdx.x), nt = int(blockDim.x);
    if (tid < kMtpBins) hist[tid] = 0.f;
    if (tid == 0) top_i = 0x7fffffff;
    __syncthreads();
    float lmax = -INFINITY;
    for (int i = tid; i < n; i += nt) lmax = fmaxf(lmax, logits[i]);
    lmax = block_max(lmax, warp);
    // The first of the largest, as likeliest() takes it: the tie goes to the smallest row, so a repeat is the same
    // pick.
    for (int i = tid; i < n; i += nt)
        if (logits[i] == lmax) atomicMin(&top_i, i);
    __syncthreads();
    const int top = top_i == 0x7fffffff ? -1 : top_i;
    if (top < 0 || !isfinite(lmax)) {
        if (tid == 0) out->token = 0, out->prob = 0.f;   // no finite logit: a dropped draft, never an invalid id
        return;
    }
    float q_sum = 0.f;
    for (int i = tid; i < n; i += nt) q_sum += expf((logits[i] - lmax) * inv_t);
    const float z = block_sum(q_sum, warp);
    if (tid == 0) reject = (z <= 0.f || !isfinite(z) || (min_p > 0.f && 1.f / z < min_p)) ? 1 : 0;
    __syncthreads();
    if (reject) {
        if (tid == 0) out->token = top, out->prob = 0.f;
        return;
    }
    for (int i = tid; i < n; i += nt) {
        const float q = expf((logits[i] - lmax) * inv_t);
        int b = int(-log2f(q) / kMtpBinWidth);
        b = min(max(b, 0), kMtpBins - 1);
        atomicAdd(&hist[b], q);
    }
    __syncthreads();
    // The smallest run of bins from the top whose mass reaches top_p of the total.  One thread reads 64 bins, so the
    // order the atomics landed in cannot change the cut.
    float kept = 0.f;
    const float need = fminf(fmaxf(top_p, 0.f), 1.f) * z;
    for (int b = 0; b < kMtpBins; ++b) {
        kept += hist[b];
        if (kept >= need) break;
    }
    if (tid == 0) out->token = top, out->prob = kept > 0.f ? 1.f / kept : 1.f / z;
}

// The multi-block argmax's pick, in device memory: the value (also the kernel's `lmax`) and the row.
struct MtpTop {
    float val;
    int32_t idx;
};

// The tail of the sampler when the multi-block argmax already found the minimum-index maximum: the mass, the min-p
// rejection and the top-p nucleus, over the same values and in the same thread order as mtp_draft_kernel, so the
// pick and its probability are the ones the one-block kernel computes for the same logits.
__global__ void mtp_draft_from_top_kernel(const float* __restrict__ logits, int n, float inv_t, float top_p, float min_p,
                                          const MtpTop* __restrict__ pick, MtpDraftPick* __restrict__ out) {
    __shared__ float warp[32];
    __shared__ float hist[kMtpBins];
    __shared__ int reject;
    const int tid = int(threadIdx.x), nt = int(blockDim.x);
    if (tid < kMtpBins) hist[tid] = 0.f;
    __syncthreads();
    const float lmax = pick->val;
    const int top = pick->idx;
    if (top < 0 || !isfinite(lmax)) {
        if (tid == 0) out->token = 0, out->prob = 0.f;   // no finite logit: a dropped draft, never an invalid id
        return;
    }
    float q_sum = 0.f;
    for (int i = tid; i < n; i += nt) q_sum += expf((logits[i] - lmax) * inv_t);
    const float z = block_sum(q_sum, warp);
    if (tid == 0) reject = (z <= 0.f || !isfinite(z) || (min_p > 0.f && 1.f / z < min_p)) ? 1 : 0;
    __syncthreads();
    if (reject) {
        if (tid == 0) out->token = top, out->prob = 0.f;
        return;
    }
    for (int i = tid; i < n; i += nt) {
        const float q = expf((logits[i] - lmax) * inv_t);
        int b = int(-log2f(q) / kMtpBinWidth);
        b = min(max(b, 0), kMtpBins - 1);
        atomicAdd(&hist[b], q);
    }
    __syncthreads();
    float kept = 0.f;
    const float need = fminf(fmaxf(top_p, 0.f), 1.f) * z;
    for (int b = 0; b < kMtpBins; ++b) {
        kept += hist[b];
        if (kept >= need) break;
    }
    if (tid == 0) out->token = top, out->prob = kept > 0.f ? 1.f / kept : 1.f / z;
}

// The multi-block pick's device slot, allocated once and reused by every guess.
MtpTop* top_once() {
    static MtpTop* p = [] {
        MtpTop* q = nullptr;
        if (cudaMalloc((void**) &q, sizeof(MtpTop)) != cudaSuccess) {
            cudaGetLastError();
            return (MtpTop*) nullptr;
        }
        return q;
    }();
    return p;
}

}  // namespace

bool mtp_head_subset(const void* weights, const void* x_q8_1, const int32_t* rows, float* logits, int n_in, int n_out,
                     int n_rows, void* stream) {
    if (!weights || !x_q8_1 || !rows || !logits || !stream || n_in <= 0 || n_out <= 0 || n_in % 32 != 0 ||
        n_rows <= 0)
        return false;
    const auto* w = static_cast<const HeadQ80Block*>(weights);
    const auto* xq = static_cast<const HeadQ81Block*>(x_q8_1);
    const dim3 threads(kHeadWarp, kHeadWarps);
    head_subset_kernel<<<unsigned(n_rows), threads, 0, (cudaStream_t) stream>>>(w, xq, rows, logits, n_in, n_out,
                                                                              n_rows);
    return true;
}

void mtp_head_mask(float* logits, int n_out, void* stream) {
    if (!logits || !stream || n_out <= 0) return;
    const int grid = (n_out + 255) / 256;
    head_mask_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(logits, n_out);
}

void mtp_draft_pick(const float* logits, int n, float temperature, float top_p, float min_p, MtpDraftPick* out,
                    void* stream) {
    if (!logits || !out || !stream || n <= 0) return;
    const float inv_t = 1.f / (temperature > 0.f ? temperature : 1.f);   // 0: greed, which no temperature moves
    // HYPER_QWEN4_ARGMAX_MULTI=1: the ~151K logits are scanned across the card's blocks and the tickets merged, then
    // this tail reads that (value, row) and computes the same mass, so the pick never disagrees with mtp_draft_kernel
    // (arg_take is the same rule).  Off, argmax_multi_launch is never called and mtp_draft_kernel runs exactly as it
    // always did.  A fallback (past the block cap) returns false and mtp_draft_kernel is the source; that only
    // happens past 524288 logits, never at this model's vocabulary.
    if (argmax_multi_enabled()) {
        MtpTop* pick = top_once();
        if (pick != nullptr && argmax_multi_launch(logits, n, &pick->val, &pick->idx, stream)) {
            mtp_draft_from_top_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(logits, n, inv_t, top_p, min_p, pick, out);
            return;
        }
    }
    mtp_draft_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(logits, n, inv_t, top_p, min_p, out);
}

}  // namespace hyper::qwen4
