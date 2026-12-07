// src/hyper/arch/inkling2/tests/kernels/mmq_fallback_test.cu - Mmq::mul never reaches mul_mat_q_case's abort.
//
// Mmq::mul switches on the tensor type and calls mul_mat_q_case, whose upstream switch ends in GGML_ABORT when
// no tile matches the card.  fits() is what proves a tile exists, but it is evaluated for the shape the caller
// checked; a later shape, or a lower-minor build on a same-major newer card, could reach the switch with none.
// The fix re-checks fits() inside mul() and takes the engine's own non-MMQ path (native_mmvq) when the layout
// allows, else refuses by name.  Q2_0 (42) is a native type this build has no MMQ instance for (mmq.cu's
// HYPER_MMQ_TYPES omits it), so fits(42, ...) is false on every card: a deterministic stand-in for
// "no tile here".  The test requires the fallback to be bitwise equal to native_mmvq called directly.
//
// usage: hyper_ink_mmq_fallback_test   (exit 0: fallback matches; 77: no card)
//
// Needs a CMake row in dev/CMakeLists.txt (target + add_test + SKIP_RETURN_CODE 77); it is not wired by this
// change because root CMakeLists.txt belongs to the orchestrator.
#include "kernels/mmq.hpp"
#include "kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

struct Q20 {   // ggml's block_q2_0: 64 values, 18 bytes (ggml-common.h)
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(Q20) == 18, "block_q2_0 is 2 + 16 bytes");

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("hyper_ink_mmq_fallback_test: no card\n");
        return 77;
    }

    constexpr int kRows = 4, kCols = 512;   // 8 Q2_0 blocks a row of 512 values
    if (hyper::Mmq::fits(42, kRows, kCols)) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: Q2_0 now has an MMQ tile; pick another stand-in type\n");
        return 1;
    }

    std::vector<Q20> w((size_t) kRows * kCols / 64);
    for (size_t b = 0; b < w.size(); ++b) {
        w[b].d = __half_as_ushort(__float2half(0.25f));
        for (int i = 0; i < 16; ++i) w[b].qs[i] = (uint8_t) (i * 11 + b * 5 + 1);
    }
    std::vector<float> x(kCols);
    for (int i = 0; i < kCols; ++i) x[(size_t) i] = (float) ((i % 9) - 4) / 4.0f;

    Q20* dw = nullptr;
    float* dx = nullptr;   // the quantizer reads device memory: x itself is host data
    void* xq = nullptr;
    float* dref = nullptr;
    float* dgot = nullptr;
    if (cudaMalloc(&dw, w.size() * sizeof(Q20)) != cudaSuccess ||
        cudaMalloc(&dx, kCols * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&xq, hyper::kernels::native_q8_1_bytes(kCols)) != cudaSuccess ||
        cudaMalloc(&dref, kRows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dgot, kRows * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(dw, w.data(), w.size() * sizeof(Q20), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), kCols * sizeof(float), cudaMemcpyHostToDevice);
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: cudaStreamCreate failed\n");
        return 1;
    }
    hyper::kernels::native_quantize_q8_1(dx, xq, kCols, 1, s);

    // the reference the engine's own non-MMQ path takes
    hyper::kernels::native_mmvq(42, dw, xq, dref, kCols, kRows, 1, s);

    hyper::Mmq mmq;
    try {
        mmq.mul(dw, 42, kRows, kCols, 0, 1, xq, nullptr, nullptr, 1, 1, dgot, kRows, s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: mul threw: %s\n", e.what());
        return 1;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    std::vector<float> ref(kRows), got(kRows);
    cudaMemcpy(ref.data(), dref, kRows * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), dgot, kRows * sizeof(float), cudaMemcpyDeviceToHost);
    if (std::memcmp(ref.data(), got.data(), kRows * sizeof(float)) != 0) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: fallback differs at row 0: %.8g vs %.8g\n", got[0], ref[0]);
        return 1;
    }

    // a layout the fallback cannot read (Mmq::q8_bytes pads rows to 512) is refused by name, never aborted
    bool refused = false;
    try {
        mmq.mul(dw, 42, kRows, 256, 0, 1, xq, nullptr, nullptr, 1, 1, dgot, kRows, nullptr);
    } catch (const std::runtime_error&) {
        refused = true;
    } catch (...) {
    }
    if (!refused) {
        std::fprintf(stderr, "hyper_ink_mmq_fallback_test: a padded-row shape was not refused by name\n");
        return 1;
    }

    std::printf("hyper_ink_mmq_fallback_test: PASS (Q2_0 fallback equals native_mmvq, padded shape refused)\n");
    return 0;
}
