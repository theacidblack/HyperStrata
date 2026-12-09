// src/hyper/arch/qwen4/drafter/qwen4_mtp.cu - the MTP block's input packing, inside the Qwen4 unit.
#include "qwen4_mtp.hpp"

#include "kernels/misc/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

}  // namespace hyper::qwen4
