// src/hyper/arch/qwen4/hyper_connections/qwen4_hc_merge.cu - Qwen4's one-launch branch merge plus
// inject, inside the Qwen4 unit.  See qwen4_hc_merge.hpp for trap 5, the refusal order and why the
// result is the separate inject-plus-combine steps' bit for bit.
#include "qwen4_hc_merge.hpp"

#include <cstdlib>

#include <cuda_runtime.h>

namespace hyper::qwen4 {
namespace {

// One block a (256-channel group of e, row): the per-stream weights b are computed once by the
// first threads into shared memory, then each thread owns one channel d and writes all four
// streams at that channel through hc_apply, the combine step's own expression.
__global__ void hc_merge1_kernel(float* __restrict__ h, const float* __restrict__ y,
                                 const float* __restrict__ raw, int hc, int e) {
    __shared__ float sb[kHcMerge1Hc];
    const int t = blockIdx.y;
    if ((int) threadIdx.x < hc)
        sb[threadIdx.x] = hc_merge1_weight(raw[(std::size_t) t * hc + threadIdx.x], hc);
    __syncthreads();
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= e) return;
    const float yv = y[(std::size_t) t * e + d];
    float* ht = h + (std::size_t) t * hc * e;
    for (int c = 0; c < hc; ++c) {
        float* dst = ht + (std::size_t) c * e + d;
        *dst = hc_apply(*dst, yv, sb[c]);
    }
}

}  // namespace

bool hc_merge1_matches(int hc, int e) { return hc == kHcMerge1Hc && e == kHcMerge1E; }

bool hc_merge1_enabled() {
    // Read once: default OFF until a same-binary A/B on this card turns it on.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HC_MERGE1");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool hc_merge1(float* h, const float* y, const float* raw, int hc, int e, int rows, void* stream) {
    if (!hc_merge1_enabled()) return false;
    if (!hc_merge1_matches(hc, e) || rows <= 0) return false;
    if (h == nullptr || y == nullptr || raw == nullptr) return false;
    const dim3 grid((unsigned) ((e + 255) / 256), (unsigned) rows);
    void* args[] = {&h, &y, &raw, &hc, &e};
    return cudaLaunchKernel((const void*) hc_merge1_kernel, grid, dim3(256), args, 0,
                            (cudaStream_t) stream) == cudaSuccess;
}

}  // namespace hyper::qwen4
