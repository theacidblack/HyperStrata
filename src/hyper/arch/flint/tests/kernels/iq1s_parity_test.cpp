// src/hyper/arch/flint/tests/kernels/iq1s_parity_test.cpp
// IQ1_S (ggml type 19) against a host reference built from the ggml block layout, then the dot against the same
// dequantized values.  The reference reads block_iq1_s and the CPU grid iq1s_grid (ggml-common.h, uint64_t: one
// int8 a byte) and does llama.cpp's dequantize_iq1_s arithmetic; the kernels are the transcriptions in
// iq_kernels.cu.  A mismatch is a wrong grid index, block scale or delta, the three things that make IQ1_S
// silently wrong.
//
// Needs a card (iq_dequant_f32 / iq_mmvq are CUDA calls); no model.  Exit 0 prints "iq1s_parity_test: PASS".
#include "kernels/iq_kernels.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct q8_1_block {          // llama.cpp's block_q8_1: half d, half s, int8 qs[32] (36 bytes)
    ggml_half d, s;
    int8_t qs[QK8_1];
};

static_assert(sizeof(block_iq1_s) == 50, "IQ1_S block is 50 bytes per 256 values");   // ggml-common.h
static_assert(sizeof(q8_1_block) == 36, "q8_1 block is 36 bytes per 32 values");

// dequantize_iq1_s, one block of 256 values, written from the block's fields.
void ref_dequant(const block_iq1_s& b, float* y) {
    const float d0 = ggml_fp16_to_fp32((ggml_fp16_t) b.d);
    for (int tid = 0; tid < 32; ++tid) {
        const int il = tid / 8, ib = tid % 8;
        // The CPU grid already carries -1/0/1 per value (ggml-quants.c dequantize_row_iq1_s),
        // so delta is the half-scale correction alone: +-IQ1S_DELTA.  The CUDA kernel adds the
        // same correction to nibbles that are the grid shifted by +1, which is why its delta
        // reads -1 +- IQ1S_DELTA; copying that -1 here would subtract one from every value.
        const float delta = (b.qh[ib] & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
        const float d = d0 * (2 * ((b.qh[ib] >> 12) & 7) + 1);
        const int idx = b.qs[4 * ib + il] | (((b.qh[ib] >> 3 * il) & 7) << 8);
        const uint64_t g = iq1s_grid[idx];   // 8 int8 values, low byte first
        for (int j = 0; j < 8; ++j) {
            const int8_t q = (int8_t) (uint8_t) (g >> (8 * j));
            y[32 * ib + 8 * il + j] = d * ((float) q + delta);
        }
    }
}

int check(int seed) {
    block_iq1_s b;
    std::memset(&b, 0, sizeof b);
    b.d = (ggml_half) ggml_fp32_to_fp16(0.011f + 0.001f * (float) (seed % 7));
    for (int i = 0; i < QK_K / 8; ++i) b.qs[i] = (uint8_t) ((seed * 37 + i * 11) & 0xFF);
    for (int i = 0; i < QK_K / 32; ++i)
        b.qh[i] = (uint16_t) ((((seed * 53 + i * 29) & 0x7) << 12) | (((seed * 7 + i * 5) & 0x7) << 3) |
                              (((seed + i) & 1) ? 0x8000 : 0) | ((seed * 3 + i) & 0x7));

    std::vector<float> ref(QK_K), got(QK_K);
    ref_dequant(b, ref.data());

    block_iq1_s* db = nullptr;
    float* dg = nullptr;
    cudaMalloc((void**) &db, sizeof b);
    cudaMalloc((void**) &dg, QK_K * sizeof(float));
    cudaMemcpy(db, &b, sizeof b, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    hyper::kernels::iq_dequant_f32(19, db, QK_K, dg, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dg, QK_K * sizeof(float), cudaMemcpyDeviceToHost);

    int bad = 0;
    float worst = 0.f;
    for (int i = 0; i < QK_K; ++i) {
        const float e = std::fabs(got[(size_t) i] - ref[(size_t) i]);
        worst = std::max(worst, e);
        if (e > 1e-6f * std::max(1.f, std::fabs(ref[(size_t) i]))) ++bad;
    }

    // The dot: this block as one row, one q8_1 column.  Reference: the same dequantized weights times the
    // dequantized activation, which is what the kernel's integer chain evaluates.
    std::vector<q8_1_block> q8(QK_K / QK8_1);
    std::vector<float> act(QK_K);
    for (int k = 0; k < QK_K / QK8_1; ++k) {
        q8_1_block& q = q8[(size_t) k];
        const float d = 0.004f + 0.0001f * (float) k;
        q.d = (ggml_half) ggml_fp32_to_fp16(d);
        int sum = 0;
        for (int i = 0; i < QK8_1; ++i) {
            q.qs[i] = (int8_t) (((seed * 13 + k * 7 + i * 3) % 255) - 127);
            sum += q.qs[i];
        }
        q.s = (ggml_half) ggml_fp32_to_fp16(ggml_fp16_to_fp32((ggml_fp16_t) q.d) * (float) sum);
        for (int i = 0; i < QK8_1; ++i)
            act[(size_t) (k * QK8_1 + i)] = ggml_fp16_to_fp32((ggml_fp16_t) q.d) * (float) q.qs[i];
    }
    float ref_dot = 0.f;
    for (int i = 0; i < QK_K; ++i) ref_dot += ref[(size_t) i] * act[(size_t) i];

    q8_1_block* dq8 = nullptr;
    float* dy = nullptr;
    cudaMalloc((void**) &dq8, q8.size() * sizeof(q8_1_block));
    cudaMalloc((void**) &dy, sizeof(float));
    cudaMemcpy(dq8, q8.data(), q8.size() * sizeof(q8_1_block), cudaMemcpyHostToDevice);
    hyper::kernels::iq_mmvq(19, db, dq8, dy, QK_K, 1, 1, s);
    cudaStreamSynchronize(s);
    float got_dot = 0.f;
    cudaMemcpy(&got_dot, dy, sizeof(float), cudaMemcpyDeviceToHost);

    const float dot_tol = 2e-3f * std::max(1.f, std::fabs(ref_dot));
    if (!(std::fabs(got_dot - ref_dot) <= dot_tol)) {
        std::fprintf(stderr, "iq1s_parity_test: seed %d dot %g vs %g\n", seed, got_dot, ref_dot);
        ++bad;
    }

    cudaFree(db), cudaFree(dg), cudaFree(dq8), cudaFree(dy);
    cudaStreamDestroy(s);
    if (bad) std::fprintf(stderr, "iq1s_parity_test: seed %d, %d values differ, worst %g\n", seed, bad, worst);
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int bad = 0;
    for (int seed = 0; seed < 16; ++seed) bad += check(seed);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        return 1;
    }
    if (bad) {
        std::fprintf(stderr, "iq1s_parity_test: %d block(s) failed\n", bad);
        return 1;
    }
    std::printf("iq1s_parity_test: PASS\n");
    return 0;
}
