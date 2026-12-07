// src/hyper/arch/qwen35/tests/kernels/iq1_s_test.cu
//
// IQ1_S (ggml type 19) against a host reference built from the ggml block layout: random blocks with a
// half's scale, random qs and qh (grid index, 3-bit scale, delta sign), decoded by ggml's own row
// dequantizer (dequantize_row_iq1_s, the definition this engine transcribes) and multiplied by float
// activations the card quantizes to Q8_1.  Three things must agree:
//
//   1. iq_dequant_f16(19, ...) against that host float decode, block for block;
//   2. native_mmvq(19, ...) against the host product of the reference floats and the Q8_1 blocks the card
//      actually wrote (the same contract IQ1_M has, since it is the same block layout and grid);
//   3. the slots launch against three single launches, bit for bit.
//
// The type is not in any file of the Unsloth repo; third-party quantisations of this family ship it, which is
// why it is native at all (TODO.md W11).
//
// usage: hyper_iq1_s_test   (exit 0: all agree)

#include "hyper/kernels/iq_kernels.hpp"
#include "hyper/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace hyper;

constexpr int kIq1s = 19, kQk = 256, kBlock = 50;   // ggml-common.h: 2 (d) + QK_K/8 (qs) + QK_K/16 (qh)
constexpr int kQ8Block = 36;                        // a Q8_1 block: a half2 (scale, sum) and 32 int8

double most_dequant = 0;   // the largest dequant error, as a share of the largest value
double most_dot = 0;       // the largest product error to the quantized activations

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

// A block whose every field is exercised: the 3-bit scale in qh bits 12-14, the delta sign in bit 15, and
// 12 bits of grid index across the eight 32-value sub-blocks.
void fill_blocks(std::vector<uint8_t>& w, std::mt19937& rng) {
    for (size_t b = 0; b < w.size() / kBlock; ++b) {
        uint8_t* blk = w.data() + b * kBlock;
        const uint16_t dh = (uint16_t) (0x2800 + rng() % 0x0800);   // a finite half, no NaN or zero
        std::memcpy(blk, &dh, sizeof dh);
        for (int j = 2; j < 2 + kQk / 8; ++j) blk[j] = (uint8_t) rng();   // qs
        for (int j = 0; j < kQk / 32; ++j) {
            const uint16_t qh = (uint16_t) rng();   // grid bits, scale bits and the delta sign
            std::memcpy(blk + 2 + kQk / 8 + 2 * j, &qh, sizeof qh);
        }
    }
}

// Returns the failures of one shape.
int check(int n_in, int n_out, std::mt19937& rng) {
    const int blocks = n_in / kQk;
    std::vector<uint8_t> w((size_t) n_out * blocks * kBlock);
    fill_blocks(w, rng);

    // 1. the host reference: ggml's own row dequantizer over the same bytes
    std::vector<float> wf((size_t) n_out * n_in);
    const ggml_type_traits* t = ggml_get_type_traits(GGML_TYPE_IQ1_S);
    if (t == nullptr || t->to_float == nullptr) {
        std::fprintf(stderr, "FAIL: this ggml has no IQ1_S row dequantizer to compare against\n");
        return 1;
    }
    for (int r = 0; r < n_out; ++r)
        t->to_float(w.data() + (size_t) r * blocks * kBlock, wf.data() + (size_t) r * n_in, n_in);

    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) 8 * n_in);
    for (float& v : x) v = nd(rng);

    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    uint8_t* dw = upload(w);
    float* dx = upload(x);
    void* xq = nullptr;
    cudaMalloc(&xq, kernels::native_q8_1_bytes(n_in, 8));
    float* dy = nullptr;
    cudaMalloc(&dy, (size_t) 8 * n_out * sizeof(float));
    uint16_t* dh = nullptr;
    cudaMalloc(&dh, (size_t) n_out * n_in * sizeof(uint16_t));

    int fails = 0;

    // 1. dequant: the card's IQ1_S rows against ggml's decode of the same bytes
    kernels::iq_dequant_f16(kIq1s, dw, (int64_t) n_out * n_in, dh, s);
    cudaStreamSynchronize(s);
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %d x %d: iq_dequant_f16(19) refused or failed\n", n_out, n_in);
        return fails + 1;
    }
    const std::vector<uint16_t> hq = download(dh, (size_t) n_out * n_in);
    {
        double worst = 0, scale = 0;
        for (size_t i = 0; i < hq.size(); ++i) {
            const double got = __half2float(*reinterpret_cast<const __half*>(&hq[i]));
            worst = std::max(worst, std::fabs((double) wf[i] - got));
            scale = std::max(scale, std::fabs((double) wf[i]));
        }
        most_dequant = std::max(most_dequant, scale > 0 ? worst / scale : 0.0);
        // one half's rounding of the block's own float decode, and nothing more
        if (!(scale > 0) || !(worst <= 2e-3 * scale)) {
            std::fprintf(stderr, "FAIL: %d x %d: dequant off by %.3g of %.3g\n", n_out, n_in, worst, scale);
            ++fails;
        }
    }

    // 2. and 3. the product, then the slots launch
    std::vector<float> one;
    for (int ncols = 1; ncols <= 8; ++ncols) {
        kernels::native_quantize_q8_1(dx, xq, n_in, ncols, s);
        kernels::native_mmvq(kIq1s, dw, xq, dy, n_in, n_out, ncols, s);
        cudaStreamSynchronize(s);
        if (cudaGetLastError() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: %d x %d, %d columns: the launch failed\n", n_out, n_in, ncols);
            return fails + 1;
        }
        const std::vector<float> y = download(dy, (size_t) ncols * n_out);
        if (ncols == 1) one = y;
        const std::vector<uint8_t> q = download((const uint8_t*) xq, kernels::native_q8_1_bytes(n_in, ncols));
        double worst_q = 0, scale = 0;
        const int qb = n_in / 32;   // q8_1 blocks in a row; one per 32 values, not one per 256-value weight block
        // The kernel's delta term rides the block's stored `s` (a half2 member), so the reference must
        // use that same rounded value, not the exact sum of the int8s: otherwise the f16 rounding of
        // every block shows up as a ~0.5% product error that no kernel change can remove.
        constexpr double kIq1sDelta = 0.125;   // ggml-common.h IQ1S_DELTA
        for (int c = 0; c < ncols; ++c)
            for (int r = 0; r < n_out; ++r) {
                const float* wr = wf.data() + (size_t) r * n_in;
                double ref_q = 0;
                for (int b = 0; b < qb; ++b) {
                    const uint8_t* blk = q.data() + ((size_t) c * qb + b) * kQ8Block;
                    __half d;
                    std::memcpy(&d, blk, sizeof d);
                    double sum = 0, q8sum = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int8_t qi = (int8_t) blk[4 + i];
                        sum += (double) wr[b * 32 + i] * qi;
                        q8sum += qi;
                    }
                    const double dq = (double) __half2float(d);
                    // The weight sub-block's own scale and delta, as the kernel reads them.
                    const uint8_t* wblk = w.data() + ((size_t) r * blocks + b / 8) * kBlock;
                    const int ib = b % 8;
                    uint16_t qh = 0;
                    std::memcpy(&qh, wblk + 2 + kQk / 8 + 2 * ib, sizeof qh);
                    __half wd;
                    std::memcpy(&wd, wblk, sizeof wd);
                    const double d1q = (double) __half2float(wd) * (2.0 * ((qh >> 12) & 7) + 1.0);
                    const double delta = (qh & 0x8000) ? -1.0 - kIq1sDelta : -1.0 + kIq1sDelta;
                    __half sh;
                    std::memcpy(&sh, blk + 2, sizeof sh);
                    const double s_stored = (double) __half2float(sh);
                    ref_q += sum * dq + d1q * delta * (s_stored - dq * q8sum);
                }
                const double got = y[(size_t) c * n_out + r];
                worst_q = std::max(worst_q, std::fabs(ref_q - got));
                scale = std::max(scale, std::fabs(ref_q));
            }
        most_dot = std::max(most_dot, scale > 0 ? worst_q / scale : 0.0);
        if (!(scale > 0) || !(worst_q <= 1e-5 * scale)) {
            std::fprintf(stderr, "FAIL: %d x %d, %d columns: product off by %.3g of %.3g\n", n_out, n_in, ncols,
                         worst_q, scale);
            ++fails;
        }
    }

    // three experts in one launch, each the same matrix and column as the single launch: the same bits
    kernels::native_quantize_q8_1(dx, xq, n_in, 1, s);
    kernels::MmvqSlots slots{};
    float* dys = nullptr;
    cudaMalloc(&dys, (size_t) 3 * n_out * sizeof(float));
    for (int j = 0; j < 3; ++j) {
        slots.w[j] = dw;
        slots.x[j] = xq;
        slots.y[j] = dys + (size_t) j * n_out;
    }
    if (!kernels::native_mmvq_slots(kIq1s, slots, 3, n_in, n_out, s)) {
        std::fprintf(stderr, "FAIL: %d x %d: no slots kernel for IQ1_S\n", n_out, n_in);
        ++fails;
    } else {
        cudaStreamSynchronize(s);
        const std::vector<float> ys = download(dys, (size_t) 3 * n_out);
        for (int j = 0; j < 3; ++j)
            if (std::memcmp(ys.data() + (size_t) j * n_out, one.data(), (size_t) n_out * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: %d x %d: slot %d differs from the single launch\n", n_out, n_in, j);
                ++fails;
            }
    }

    cudaFree(dys);
    cudaFree(dh);
    cudaFree(dy);
    cudaFree(xq);
    cudaFree(dx);
    cudaFree(dw);
    cudaStreamDestroy(s);
    return fails;
}

}  // namespace

int main() {
    std::mt19937 rng(19);
    int fails = 0;
    // This model's shapes (n_embd 2048, expert FF 512), a wide down matrix, and a small one
    for (const auto& [n_in, n_out] : {std::pair{2048, 512}, std::pair{512, 2048}, std::pair{256, 96}})
        fails += check(n_in, n_out, rng);

    // The row size the loader and the kernels agree on, against ggml's own block size: 50 bytes per 256
    // values (sizeof(block_iq1_s) = 2 + QK_K/8 + QK_K/16; qh is uint16_t[QK_K/32]).  A literal, a wrong
    // divisor or a copied-from-IQ2_XXS 66 all fail here.
    const size_t row = kernels::iq_row_bytes(kIq1s, kQk);
    if (row != (size_t) kBlock) {
        std::fprintf(stderr, "FAIL: iq_row_bytes(19, 256) is %zu, not %d\n", row, kBlock);
        ++fails;
    }
    if (row != (size_t) ggml_type_size(GGML_TYPE_IQ1_S) ||
        kernels::iq_row_bytes(kIq1s, 4 * kQk) != 4 * (size_t) ggml_type_size(GGML_TYPE_IQ1_S)) {
        std::fprintf(stderr, "FAIL: iq_row_bytes(19) disagrees with ggml's block size %zu\n",
                     (size_t) ggml_type_size(GGML_TYPE_IQ1_S));
        ++fails;
    }
    std::printf("iq_row_bytes(19, 256) = %zu bytes (%d values), ggml block size %zu\n", row, kQk,
                (size_t) ggml_type_size(GGML_TYPE_IQ1_S));

    std::printf("hyper_iq1_s_test: %d failures; dequant %.2g, product %.2g of the largest output\n", fails,
                most_dequant, most_dot);
    return fails ? 1 : 0;
}
