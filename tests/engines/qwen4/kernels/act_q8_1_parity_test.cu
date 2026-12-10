// tests/engines/qwen4/kernels/act_q8_1_parity_test.cu
//
// S10 Q8_1-in-epilogue (RAW/ref/qwen4-upstream-2026-12-10/q81-epilogue-s10-design.md section 5): the fused act kernel
// writes the same Q8_1 image native_quantize_q8_1 writes over swiglu_clamp_rows' output, and with write_out the same
// h_ floats, byte for byte.  Law: for seeded random gate_up, n = 512 and rows in {1, 8, 32}, with non-unit gate/up
// scales and a non-unit limit, experts_act_q8_1(write_out = true)'s q8_ buffer is memcmp-equal to
// swiglu_clamp_rows into a reference buffer + native_quantize_q8_1 on it.  This test fails if the epilogue is reverted
// (the fused function disappears).
//
// Needs a card; skips 77 with a printed reason when there is none.  Register with:
//   hyper_add_suite_test(qwen4_act_q8_1_parity_test tests/engines/qwen4/kernels/act_q8_1_parity_test.cu
//                        src/hyper/arch/qwen4/kernels/misc/kernels.cu
//                        src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
// and the include directories the other qwen4 kernel tests carry.  Registration in the shared CMakeLists.txt is owed.

#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.hpp"

using hyper::test::check;
using hyper::test::check_eq;

namespace {

uint32_t rng = 0x9e3779b9u;
uint32_t next_u32() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
}
float next_unit() { return float(next_u32() >> 8) / float(1u << 24) - 0.5f; }   // [-0.5, 0.5)

void* dmalloc_bytes(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess) {
        std::printf("skip: cudaMalloc of %zu bytes failed\n", n);
        std::exit(77);
    }
    return p;
}

// One case: rows tokens of n gate values then n up values; the fused call against the today pair.
void run_case(int rows, int n, float limit) {
    const size_t gu = (size_t) rows * 2 * n;
    std::vector<float> host_gu(gu);
    for (float& v : host_gu) v = next_unit() * 16.0f;

    // Non-unit per-expert scales: ExpertScales with e[] (ids null) and gate/up arrays over 8 experts.
    constexpr int kExperts = 8;
    std::vector<float> host_gate(kExperts), host_up(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        host_gate[(size_t) e] = 0.5f + 1.5f * (float) (next_u32() % 16) / 15.0f;
        host_up[(size_t) e] = 0.5f + 1.5f * (float) (next_u32() % 16) / 15.0f;
    }
    float* d_gate = (float*) dmalloc_bytes((size_t) kExperts * sizeof(float));
    float* d_up = (float*) dmalloc_bytes((size_t) kExperts * sizeof(float));
    cudaMemcpy(d_gate, host_gate.data(), (size_t) kExperts * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, host_up.data(), (size_t) kExperts * sizeof(float), cudaMemcpyHostToDevice);

    hyper::ExpertScales scales;
    scales.gate = d_gate;
    scales.up = d_up;
    scales.ids = nullptr;
    for (int r = 0; r < rows; ++r) scales.e[r] = (int32_t) (next_u32() % kExperts);

    float* d_gu = (float*) dmalloc_bytes(gu * sizeof(float));
    cudaMemcpy(d_gu, host_gu.data(), gu * sizeof(float), cudaMemcpyHostToDevice);

    const size_t h_bytes = (size_t) rows * n * sizeof(float);
    const size_t q_bytes = hyper::kernels::native_q8_1_bytes(n * rows);
    float* h_ref = (float*) dmalloc_bytes(h_bytes);
    float* h_fused = (float*) dmalloc_bytes(h_bytes);
    void* q_ref = dmalloc_bytes(q_bytes);
    void* q_fused = dmalloc_bytes(q_bytes);
    cudaMemset(h_ref, 0, h_bytes);
    cudaMemset(h_fused, 0, h_bytes);
    cudaMemset(q_ref, 0, q_bytes);
    cudaMemset(q_fused, 0, q_bytes);

    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);

    // today's pair: act into h, then the quantizer over h
    hyper::swiglu_clamp_rows(d_gu, h_ref, n, rows, limit, s, &scales);
    hyper::kernels::native_quantize_q8_1(h_ref, q_ref, n * rows, 1, s);

    // S10: the fused epilogue, writing the image and the floats
    hyper::experts_act_q8_1(d_gu, h_fused, q_fused, n, rows, limit, scales, true, s);
    cudaStreamSynchronize(s);

    std::vector<uint8_t> qr(q_bytes), qf(q_bytes);
    cudaMemcpy(qr.data(), q_ref, q_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(qf.data(), q_fused, q_bytes, cudaMemcpyDeviceToHost);
    check(std::memcmp(qr.data(), qf.data(), q_bytes) == 0,
          "rows: the fused Q8_1 image is the act + quantize pair's bytes, block for block");

    std::vector<float> hr((size_t) rows * n), hf((size_t) rows * n);
    cudaMemcpy(hr.data(), h_ref, h_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hf.data(), h_fused, h_bytes, cudaMemcpyDeviceToHost);
    check(std::memcmp(hr.data(), hf.data(), h_bytes) == 0, "write_out: the fused h_ rows are the act kernel's floats");

    // the image is 36 bytes a 32 values, one scale/sum pair a block: q_bytes says the partition the down launch reads
    check_eq(q_bytes, (size_t) (n * rows / 32) * 36, "layout: Q8_1 is 36 bytes per 32 values");

    cudaStreamDestroy(s);
    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_gu);
    cudaFree(h_ref);
    cudaFree(h_fused);
    cudaFree(q_ref);
    cudaFree(q_fused);
}

}  // namespace

int main() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("qwen4_act_q8_1_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::printf("qwen4_act_q8_1_parity_test: skip 77, needs a CUDA card\n");
        return 77;
    }
    std::printf("qwen4_act_q8_1_parity_test on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    run_case(1, 512, 7.0f);
    run_case(8, 512, 5.5f);
    run_case(32, 512, 11.0f);
    return 0;
}
