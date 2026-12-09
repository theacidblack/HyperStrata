// src/hyper/arch/qwen4/kernels/fwht.cu - see include/hyper/hyper/fwht.hpp.
//
// One block per row, N threads.  The butterfly is the Sylvester construction the reference
// (src/kernels/cuda/kv_q4.cu) uses: stage h pairs index i with i ^ h, the low half sums, the high
// half subtracts.  The orthonormal scale 1/sqrt(N) is applied once on the way out.  Since the raw
// transform squares to N*I, the normalized one is its own inverse, which is what lets the same call
// rotate the query and un-rotate the output.

#include "kernels/misc/fwht.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace hyper {
namespace {

template <int N>
__global__ void fwht_kernel(float* __restrict__ x) {
    __shared__ float s[N];
    const int t = threadIdx.x;
    const long long r = blockIdx.x;
    s[t] = x[r * N + t];
    __syncthreads();
    for (int h = 1; h < N; h <<= 1) {
        const float a = s[t], b = s[t ^ h];
        __syncthreads();   // every partner value is read before any is written
        s[t] = (t & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    x[r * N + t] = s[t] * rsqrtf((float) N);
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void fwht_rows(float* x, int rows, int width, void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    switch (width) {
        case 64: fwht_kernel<64><<<rows, 64, 0, s>>>(x); break;
        case 128: fwht_kernel<128><<<rows, 128, 0, s>>>(x); break;
        case 256: fwht_kernel<256><<<rows, 256, 0, s>>>(x); break;
        default:
            throw std::runtime_error("fwht_rows: a width of " + std::to_string(width) +
                                     " is not a KV head of 64, 128 or 256 values");
    }
    check(cudaGetLastError(), "fwht_rows");
}

}  // namespace hyper
