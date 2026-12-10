// src/hyper/arch/qwen4/drafter/argmax_multi.cu - S7: the multi-block greedy argmax with a ticket merge.
//
// Ported from Strata's verify_kernels.cu (b6644b8ca): 256 threads a block over ~4K logits a block, one partial
// (value, index) a block in a device array, and the block that draws the last ticket merges the partials in tile
// order.  The comparison is their `arg_take`, which is also this engine's: the larger value, and on equality the
// lower index.  That single line is what makes the result bit-identical to the serial scan, ties included; a NaN
// fails both operands of `>` and is never picked, while +inf is picked exactly where the serial scan picks it.
//
// Two things are this engine's, not theirs: the grid is sized from the card's SM count through the platform
// resolver (46 here, never a constant) as well as from n, and a vocabulary past the block cap falls back to the
// one-block scan instead of growing the merge array.  The fallback is reported once.
#include "drafter/argmax_multi.hpp"

#include "platform/device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace hyper::qwen4 {

namespace {

constexpr int kArgThreads = 256;    // threads a block
constexpr int kArgTile = 4096;      // logits a block scans
constexpr int kMaxBlocks = 128;     // the merge array's width and the block cap
constexpr int kBlocksPerSm = 8;     // waves offered to the card; only caps the grid on a small lane

// The larger value, on equality the lower index.  Copied from kernels/verify/verify_kernels.cu's arg_take so the
// pick, a tie and a NaN cannot differ between this file and the one-block path.
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// A block's (value, index) pick, left in thread 0; `none` is the index of no candidate.
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// The launch's scratch: the ticket counter first (its own 16B line, so the partials and it never share one),
// then the blocks' values and indices.  One allocation, reused by every window, left zero.
struct Args {
    unsigned counter;
    unsigned pad[3];
    float v[kMaxBlocks];
    int i[kMaxBlocks];
};

// grid (blocks): block b scans [b * per_block, +per_block) of the row
__global__ void argmax_multi_kernel(const float* __restrict__ logits, int n, int per_block,
                                    Args* __restrict__ scratch, float* __restrict__ out_val,
                                    int32_t* __restrict__ out_idx) {
    const int b = (int) blockIdx.x, nb = (int) gridDim.x;
    float* pv = scratch->v;
    int* pi = scratch->i;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf: no candidate yet
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = logits[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        __threadfence();
        last = atomicAdd(&scratch->counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        out_val[0] = bv;
        out_idx[0] = bi < n ? bi : 0;   // no value above -inf: 0, as the one-block scan
        scratch->counter = 0;           // the next window's first ticket starts from zero
    }
}

// The one-block scan: the fallback, and the shape the multi-block pick must equal.  Same arg_take, same seed.
__global__ void argmax_one_block_kernel(const float* __restrict__ logits, int n, float* __restrict__ out_val,
                                        int32_t* __restrict__ out_idx) {
    float bv = __int_as_float(0xff800000);
    int bi = n;
    for (int v = (int) threadIdx.x; v < n; v += (int) blockDim.x) {
        const float s = logits[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        out_val[0] = bv;
        out_idx[0] = bi < n ? bi : 0;
    }
}

// The launch's scratch, allocated once.  Zeroed at allocation, and every launch leaves the counter zero.
Args* args_once() {
    static Args* a = [] {
        Args* p = nullptr;
        if (cudaMalloc((void**) &p, sizeof(Args)) != cudaSuccess) {
            cudaGetLastError();
            return (Args*) nullptr;
        }
        if (cudaMemset(p, 0, sizeof(Args)) != cudaSuccess) {
            cudaGetLastError();
            (void) cudaFree(p);
            return (Args*) nullptr;
        }
        return p;
    }();
    return a;
}

// The card's SM count, through the platform resolver: this file never reads the card itself.
int sm_count() {
    static const int sms = [] {
        int cc = 0, smem = 0, n = 0;
        if (!hyper::core::device_lane_facts(hyper::core::primary_device(), cc, smem, n) || n <= 0) return 0;
        return n;
    }();
    return sms > 0 ? sms : 1;
}

void one_block(const float* logits, int n, float* out_val, int32_t* out_idx, void* stream) {
    argmax_one_block_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(logits, n, out_val, out_idx);
}

}  // namespace

bool argmax_multi_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_ARGMAX_MULTI");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool argmax_multi_launch(const float* logits, int n, float* out_val, int32_t* out_idx, void* stream) {
    if (logits == nullptr || out_val == nullptr || out_idx == nullptr || n <= 0) return false;
    if (!argmax_multi_enabled()) {
        one_block(logits, n, out_val, out_idx, stream);
        return false;
    }
    Args* scratch = args_once();
    const int cap = kMaxBlocks * kArgTile;
    if (scratch == nullptr || n > cap) {
        if (n > cap) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "argmax_multi: n=%d is past the %d-value block cap; one-block scan\n", n, cap);
            }
        }
        one_block(logits, n, out_val, out_idx, stream);
        return false;
    }
    int nb = (n + kArgTile - 1) / kArgTile;
    nb = std::min(nb, kMaxBlocks);
    nb = std::min(nb, sm_count() * kBlocksPerSm);
    nb = std::max(nb, 1);
    const int per_block = (n + nb - 1) / nb;
    argmax_multi_kernel<<<nb, kArgThreads, 0, (cudaStream_t) stream>>>(logits, n, per_block, scratch, out_val, out_idx);
    return true;
}

}  // namespace hyper::qwen4
