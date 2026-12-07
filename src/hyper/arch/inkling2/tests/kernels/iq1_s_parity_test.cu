// src/hyper/arch/inkling2/tests/kernels/iq1_s_parity_test.cu - IQ1_S (ggml type 19) against a host reference.
//
// The engine now runs IQ1_S natively.  Its dot product and its dequantizer are transcribed from llama.cpp
// 3cf03257f2 ggml/src/ggml-cuda/vecdotq.cuh `vec_dot_iq1_s_q8_1` and dequantize.cuh `dequantize_iq1_s`.
// The two are independent code paths over the same block_iq1_s, so this test cross-checks them against a
// host dot: dequantize one block on the card, dot it with the same 256 floats on the host, and require the
// q8_1 kernel to agree.  It also pins the row arithmetic (50 bytes a 256-value block).
//
// usage: hyper_ink_iq1_s_parity_test   (exit 0: agrees; 77: no card)
//
// Needs a CMake row in dev/CMakeLists.txt (target + add_test + SKIP_RETURN_CODE 77); it is not wired by this
// change because root CMakeLists.txt belongs to the orchestrator.
#include "kernels/iq_kernels.hpp"
#include "kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ggml's block layouts (ggml-common.h).  The half is stored as its bits so the test needs no ggml include.
struct Iq1S {
    uint16_t d;
    uint8_t qs[32];
    uint16_t qh[8];
};
struct Q81 {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(Iq1S) == 50, "block_iq1_s is 2 + 32 + 16 bytes");
static_assert(sizeof(Q81) == 36, "block_q8_1 is 2 + 2 + 32 bytes");

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("hyper_ink_iq1_s_parity_test: no card\n");
        return 77;
    }

    constexpr int kBlocks = 8;          // 8 x 256 = 2048 values
    constexpr int kN = kBlocks * 256;

    if (hyper::kernels::iq_row_bytes(19, 256) != sizeof(Iq1S)) {
        std::fprintf(stderr, "iq_row_bytes(19, 256) = %zu, expected %zu\n",
                     hyper::kernels::iq_row_bytes(19, 256), sizeof(Iq1S));
        return 1;
    }

    // One row: grid indices inside 0..2047, no sign bit, a 3-bit scale factor.  Values are arbitrary; the
    // reference reads the block back from the card, so only the layout has to be right here.
    std::vector<Iq1S> w(kBlocks);
    for (int b = 0; b < kBlocks; ++b) {
        w[(size_t) b].d = __half_as_ushort(__float2half(1.0f));
        for (int i = 0; i < 32; ++i) w[(size_t) b].qs[i] = (uint8_t) (i * 7 + b * 13 + 3);
        for (int i = 0; i < 8; ++i) w[(size_t) b].qh[i] = (uint16_t) (0x1000 | ((i * 3 + b) & 0x07));
    }

    // Activations: -1, 0 or 1, so q8_1 is close to exact; the host reference uses the floats as given.
    std::vector<float> x(kN);
    for (int i = 0; i < kN; ++i) x[(size_t) i] = (float) ((i % 3) - 1);

    std::vector<Q81> xq(kN / 32);
    for (int b = 0; b < kN / 32; ++b) {
        const float* p = &x[(size_t) b * 32];
        float amax = 0.0f, sum = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(p[i])), sum += p[i];
        const float d = amax > 0 ? amax / 127.0f : 0.0f;
        xq[(size_t) b].d = __half_as_ushort(__float2half(d));
        xq[(size_t) b].s = __half_as_ushort(__float2half(sum));
        for (int i = 0; i < 32; ++i) {
            const int q = d > 0 ? (int) std::lround(p[i] / d) : 0;
            xq[(size_t) b].qs[i] = (int8_t) (q > 127 ? 127 : q < -127 ? -127 : q);
        }
    }

    Iq1S* dw = nullptr;
    Q81* dxq = nullptr;
    float* dfloat = nullptr;
    float* dy = nullptr;
    if (cudaMalloc(&dw, w.size() * sizeof(Iq1S)) != cudaSuccess ||
        cudaMalloc(&dxq, xq.size() * sizeof(Q81)) != cudaSuccess ||
        cudaMalloc(&dfloat, kN * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dy, sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "hyper_ink_iq1_s_parity_test: cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(dw, w.data(), w.size() * sizeof(Iq1S), cudaMemcpyHostToDevice);
    cudaMemcpy(dxq, xq.data(), xq.size() * sizeof(Q81), cudaMemcpyHostToDevice);

    hyper::kernels::iq_dequant_f32(19, dw, kN, dfloat, nullptr);
    hyper::kernels::iq_mmvq(19, dw, dxq, dy, kN, 1, 1, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "hyper_ink_iq1_s_parity_test: kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    std::vector<float> ref(kN);
    float got = 0.0f;
    cudaMemcpy(ref.data(), dfloat, kN * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got, dy, sizeof(float), cudaMemcpyDeviceToHost);

    double want = 0.0;
    for (int i = 0; i < kN; ++i) want += (double) ref[(size_t) i] * (double) x[(size_t) i];
    const double tol = 2e-3 * (1.0 + std::fabs(want));
    if (std::fabs((double) got - want) > tol) {
        std::fprintf(stderr, "hyper_ink_iq1_s_parity_test: dot %.6f, host reference %.6f, tol %.3g\n", got, want, tol);
        return 1;
    }

    std::printf("hyper_ink_iq1_s_parity_test: PASS (dot %.6f, reference %.6f)\n", got, want);
    return 0;
}
