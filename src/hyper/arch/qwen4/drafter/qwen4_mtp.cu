// src/hyper/arch/qwen4/drafter/qwen4_mtp.cu - the MTP block's input packing, inside the Qwen4 unit.
#include "qwen4_mtp.hpp"

#include <cuda_runtime.h>

namespace strata::poly::qwen4 {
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

}  // namespace strata::poly::qwen4
