// tests/engines/qwen4/kernels/mmvq_splitk_parity_test.cu
//
// HYPER_QWEN4_SPLITK: the 1..3-row decode GEMV split across n blocks must stay inside the bound the arm claims, and
// the same call must give the same bits on every run.  Two laws:
//   - parity: for Q8_0, Q5_K and IQ4_XS at the real 2048 x 8192 shapes, the arm's output is within 1e-5 relative
//     difference (per-column L2 norm) of the n=1 kernel's.  The bound is the one the kernel comments derive:
//     ceil(blocks/split) per partial plus log2(split) <= 3 tree levels, at fp32 unit roundoff.
//   - determinism: running the arm twice on the same input gives identical bytes, which is what a fixed range per
//     split and a fixed reduction tree buy.  Bit identity with n=1 is NOT asserted and is not true.
// It also pins the refusals: the arm off, ncols above 3, and a row with fewer blocks than the split width.
//
// Needs a card; skips 77 with a printed reason when there is none.

#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// GGUF block layouts, as native_mmvq.cu declares them; the static_asserts catch a layout drift.
struct TestQ80 {
    uint16_t d;
    int8_t qs[32];
};
struct TestQ5K {
    uint16_t dm[2];
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct TestIQ4XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(TestQ80) == 34, "Q8_0 is 34 bytes per 32 values");
static_assert(sizeof(TestQ5K) == 176, "Q5_K is 176 bytes per 256 values");
static_assert(sizeof(TestIQ4XS) == 136, "IQ4_XS is 136 bytes per 256 values");

struct Case {
    int type;
    int div;
    int block_bytes;
    const char* name;
};
const Case kCases[] = {
    {8, 32, 34, "Q8_0"},
    {13, 256, 176, "Q5_K"},
    {23, 256, 136, "IQ4_XS"},
};
constexpr int kNin = 2048;    // the dense decode GEMV's reduction width
constexpr int kNout = 8192;   // attn_q / attn_qkv_gate rows
constexpr int kSplits[] = {2, 4, 8};
constexpr int kCols[] = {1, 3};

uint32_t rng = 0x12345678u;
uint8_t next_byte() {
    rng = rng * 1664525u + 1013904223u;
    return (uint8_t) (rng >> 24);
}

// Blocks with a finite scale of 1.0 and random codes and scales: the arithmetic is what is under test, not a
// dequantizer.  Zero dm's second half keeps Q5_K's minus term at zero, so a value stays a plain random dot.
void fill_weights(int type, int block_bytes, int blocks_per_row, int n_out, std::vector<uint8_t>& w) {
    for (uint8_t& b : w) b = next_byte();
    for (int row = 0; row < n_out; ++row) {
        for (int k = 0; k < blocks_per_row; ++k) {
            uint8_t* p = w.data() + ((size_t) row * blocks_per_row + k) * block_bytes;
            if (type == 8) {
                p[0] = 0x00;
                p[1] = 0x3C;   // half 1.0
            } else if (type == 13) {
                p[0] = 0x00;
                p[1] = 0x3C;   // dm.x = 1.0
                p[2] = 0x00;
                p[3] = 0x00;   // dm.y = 0
            } else {
                p[0] = 0x00;
                p[1] = 0x3C;   // d = 1.0
            }
        }
    }
}

int failures = 0;
void check(bool ok, const char* what, const char* fmt, int at, double got, double want) {
    if (ok) return;
    std::fprintf(stderr, "mmvq_splitk_parity: %s (%s) at %d (got %.9g, want %.9g)\n", what, fmt, at, got, want);
    ++failures;
}

// The relative difference of one column's output vector: ||arm - n1|| / ||n1||.  A near-zero element cannot be held
// to a relative bound (its own rounding is not small against itself), which is why the law is on the vector norm.
bool column_relative(const std::vector<float>& ref, const std::vector<float>& got, int n_out, int col, double* out) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n_out; ++i) {
        const double a = ref[(size_t) col * n_out + i];
        const double b = got[(size_t) col * n_out + i];
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        num += (a - b) * (a - b);
        den += a * a;
    }
    *out = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return true;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("mmvq_splitk_parity: SKIP - no CUDA device\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("mmvq_splitk_parity: SKIP - cannot create a stream\n");
        return 77;
    }

    int checks = 0;
    const int kPartialsMax = 3 * kNout * 8;
    float* d_part = nullptr;
    if (cudaMalloc((void**) &d_part, (size_t) kPartialsMax * sizeof(float)) != cudaSuccess) {
        std::printf("mmvq_splitk_parity: SKIP - cannot allocate device memory\n");
        cudaStreamDestroy(stream);
        return 77;
    }

    for (const Case& c : kCases) {
        const int bpr = kNin / c.div;
        const size_t blocks = (size_t) kNout * bpr;
        std::vector<uint8_t> w(blocks * (size_t) c.block_bytes);
        fill_weights(c.type, c.block_bytes, bpr, kNout, w);

        void* d_w = nullptr;
        void* d_xq = nullptr;
        float* d_x = nullptr;
        float* d_ref = nullptr;
        float* d_a = nullptr;
        float* d_b = nullptr;
        cudaMalloc(&d_w, w.size());
        cudaMalloc((void**) &d_x, (size_t) 3 * kNin * sizeof(float));
        cudaMalloc((void**) &d_ref, (size_t) 3 * kNout * sizeof(float));
        cudaMalloc((void**) &d_a, (size_t) 3 * kNout * sizeof(float));
        cudaMalloc((void**) &d_b, (size_t) 3 * kNout * sizeof(float));
        cudaMalloc(&d_xq, hyper::kernels::native_q8_1_bytes(kNin, 3));
        cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice);

        std::vector<float> x((size_t) 3 * kNin);
        for (float& v : x) v = ((int) next_byte() - 127) / 128.0f;
        cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

        for (int ncols : kCols) {
            hyper::kernels::native_quantize_q8_1(d_x, d_xq, kNin, ncols, stream);
            hyper::kernels::native_mmvq(c.type, d_w, d_xq, d_ref, kNin, kNout, ncols, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> ref((size_t) ncols * kNout);
            cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);

            for (int split : kSplits) {
                hyper::kernels::native_mmvq_splitk_tune(split);
                const bool ran = hyper::kernels::native_mmvq_splitk_run(c.type, d_w, d_xq, d_a, kNin, kNout, ncols,
                                                                        d_part, (size_t) kPartialsMax, stream);
                check(ran, "the arm ran", c.name, split, 0.0, 1.0);
                hyper::kernels::native_mmvq_splitk_run(c.type, d_w, d_xq, d_b, kNin, kNout, ncols, d_part,
                                                       (size_t) kPartialsMax, stream);
                cudaStreamSynchronize(stream);
                std::vector<float> a((size_t) ncols * kNout), b((size_t) ncols * kNout);
                cudaMemcpy(a.data(), d_a, a.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), d_b, b.size() * sizeof(float), cudaMemcpyDeviceToHost);

                check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "the arm is not deterministic",
                      c.name, split, 0.0, 1.0);
                ++checks;
                for (int col = 0; col < ncols; ++col) {
                    double rel = 0.0;
                    const bool finite = column_relative(ref, a, kNout, col, &rel);
                    check(finite, "a non-finite value", c.name, col, 0.0, 1.0);
                    check(rel <= 1e-5, "relative difference above 1e-5", c.name, col, rel, 1e-5);
                    ++checks;
                }
            }
        }

        // Refusals: the arm off, more than three columns, and a row with fewer blocks than the split width.
        hyper::kernels::native_mmvq_splitk_tune(1);
        check(!hyper::kernels::native_mmvq_splitk_run(c.type, d_w, d_xq, d_a, kNin, kNout, 1, d_part,
                                                      (size_t) kPartialsMax, stream),
              "the arm ran while off", c.name, 0, 0.0, 1.0);
        hyper::kernels::native_mmvq_splitk_tune(2);
        check(!hyper::kernels::native_mmvq_splitk_run(c.type, d_w, d_xq, d_a, kNin, kNout, 4, d_part,
                                                      (size_t) kPartialsMax, stream),
              "the arm took 4 columns", c.name, 0, 0.0, 1.0);
        if (c.div == 32) {
            hyper::kernels::native_mmvq_splitk_tune(8);
            check(!hyper::kernels::native_mmvq_splitk_run(c.type, d_w, d_xq, d_a, 64, 8192, 1, d_part,
                                                          (size_t) kPartialsMax, stream),
                  "the arm took a 2-block row at split 8", c.name, 0, 0.0, 1.0);
        }
        hyper::kernels::native_mmvq_splitk_tune(0);
        ++checks;

        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_ref);
        cudaFree(d_a);
        cudaFree(d_b);
    }

    cudaFree(d_part);
    cudaStreamDestroy(stream);
    if (failures != 0) {
        std::fprintf(stderr, "mmvq_splitk_parity: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mmvq_splitk_parity: %d checks; split-K within 1e-5 of n=1 and bit-identical to itself\n", checks);
    return 0;
}
