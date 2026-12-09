// tests/engines/qwen4/kernels/head_tile_parity_test.cu
//
// HYPER_QWEN4_HEAD_TILE: the layer head's one-column Q8_0 GEMV, laid out with several output rows a block
// (kernels/misc/kernels.cu, q8_0_head_tile), must give the one-row launch's answer.  Three laws:
//   - parity: at the layer head's real shapes, rows = 4 and rows = 8 give the SAME BITS as
//     native_mmvq(8, ..., ncols = 1).  The launch keeps that kernel's thread-to-block mapping, its per-row
//     accumulation order, its cross-warp partials and its warp tree, and only adds a loop over consecutive weight
//     rows with the activation block read once, so equality is exact and not a tolerance.  The test also reports
//     the worst relative difference, so a future tiling that changes the accumulation order is visible rather
//     than silently tolerated.
//   - shape: the grid covers every output row exactly once.  For each (n_out, rows) the test walks the block-to-row
//     map the launch implies (block b owns rows [rows * b, rows * b + rows), clipped at n_out) and asserts the
//     union is [0, n_out) with no repeat and no hole; then the device run writes every row (a NaN sentinel is
//     replaced everywhere).
//   - refusal: an unsupported row count or a row width that is not a whole number of Q8_0 blocks enqueues
//     nothing and returns false, so the caller keeps native_mmvq().
//
// Needs a card; skips 77 with a printed reason when there is none.  Register with:
//   add_executable(qwen4_head_tile_parity_test tests/engines/qwen4/kernels/head_tile_parity_test.cu
//                  src/hyper/arch/qwen4/kernels/native/native_mmvq.cu
//                  src/hyper/arch/qwen4/kernels/misc/kernels.cu)
// and the include directories the other qwen4 kernel tests carry.

#include "kernels/misc/kernels.hpp"
#include "kernels/native/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kQ8K = 32;              // values a Q8_0 block
constexpr int kQ8Bytes = 34;          // one Q8_0 block in the GGUF layout

// The layer head's shapes, from the model page: qkv 2048 -> 12288, wo 4096 -> 2048, the shared expert's
// 2048 -> 512 and its down 512 -> 2048, the hyper-connection up 256 -> 8192 and down 8192 -> 260.
struct Shape {
    int n_in, n_out;
};
const Shape kShapes[] = {
    {2048, 8192},
    {2048, 12288},
    {4096, 2048},
    {2048, 512},
    {512, 2048},
    {256, 8192},
    {8192, 260},
};
constexpr int kRows[] = {4, 8};

uint32_t rng = 0x2468ace0u;
uint8_t next_byte() {
    rng = rng * 1664525u + 1013904223u;
    return (uint8_t) (rng >> 24);
}

// Random int8 codes under a scale of 1.0: the arithmetic is what is under test, not a dequantizer.
void fill_weights(int n_in, int n_out, std::vector<uint8_t>& w) {
    const int bpr = n_in / kQ8K;
    for (uint8_t& b : w) b = next_byte();
    for (int row = 0; row < n_out; ++row) {
        for (int k = 0; k < bpr; ++k) {
            uint8_t* p = w.data() + ((size_t) row * bpr + k) * kQ8Bytes;
            p[0] = 0x00;
            p[1] = 0x3C;   // half 1.0
        }
    }
}

int failures = 0;
void check(bool ok, const char* what, const char* shape, int rows, double got, double want) {
    if (ok) return;
    std::fprintf(stderr, "head_tile_parity: %s (%s, rows %d) got %.9g want %.9g\n", what, shape, rows, got, want);
    ++failures;
}

// The block-to-row map the launch implies, checked on the host: every row once, no hole, no repeat.  `blocks` is
// the launch's grid, (n_out + rows - 1) / rows, and block b owns rows [rows * b, rows * b + rows) clipped at n_out.
bool rows_covered_once(int n_out, int rows) {
    const int blocks = (n_out + rows - 1) / rows;
    std::vector<int> hits((size_t) n_out, 0);
    for (int b = 0; b < blocks; ++b) {
        for (int i = 0; i < rows; ++i) {
            const int row = rows * b + i;
            if (row < n_out) ++hits[(size_t) row];
        }
    }
    for (int row = 0; row < n_out; ++row)
        if (hits[(size_t) row] != 1) return false;
    return true;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("head_tile_parity: SKIP - no CUDA device\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("head_tile_parity: SKIP - cannot create a stream\n");
        return 77;
    }

    int checks = 0;
    double worst = 0.0;
    for (const Shape& s : kShapes) {
        const int bpr = s.n_in / kQ8K;
        const size_t blocks = (size_t) s.n_out * bpr;
        std::vector<uint8_t> w(blocks * (size_t) kQ8Bytes);
        fill_weights(s.n_in, s.n_out, w);
        char name[64];
        std::snprintf(name, sizeof name, "%dx%d", s.n_in, s.n_out);

        void* d_w = nullptr;
        void* d_xq = nullptr;
        float* d_x = nullptr;
        float* d_ref = nullptr;
        float* d_arm = nullptr;
        if (cudaMalloc(&d_w, w.size()) != cudaSuccess || cudaMalloc((void**) &d_x, (size_t) s.n_in * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_ref, (size_t) s.n_out * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_arm, (size_t) s.n_out * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_xq, hyper::kernels::native_q8_1_bytes(s.n_in, 1)) != cudaSuccess) {
            std::printf("head_tile_parity: SKIP - cannot allocate device memory\n");
            cudaStreamDestroy(stream);
            return 77;
        }
        cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice);

        std::vector<float> x((size_t) s.n_in);
        for (float& v : x) v = ((int) next_byte() - 127) / 128.0f;
        cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        hyper::kernels::native_quantize_q8_1(d_x, d_xq, s.n_in, 1, stream);
        hyper::kernels::native_mmvq(8, d_w, d_xq, d_ref, s.n_in, s.n_out, 1, stream);

        for (int rows : kRows) {
            // The shape law first: it is arithmetic, so a grid that skipped or doubled a row is named before a
            // bitwise difference is blamed on the arithmetic.
            check(rows_covered_once(s.n_out, rows), "the grid does not cover every row exactly once", name, rows, 0.0, 1.0);
            ++checks;

            // A NaN sentinel: the launch must replace every one of n_out values.
            std::vector<float> poison((size_t) s.n_out, std::nanf(""));
            cudaMemcpy(d_arm, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice);
            const bool ran = hyper::q8_0_head_tile(d_w, d_xq, d_arm, s.n_in, s.n_out, rows, stream);
            check(ran, "the launch refused a shape it takes", name, rows, 0.0, 1.0);
            cudaStreamSynchronize(stream);

            std::vector<float> ref((size_t) s.n_out), arm((size_t) s.n_out);
            cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(arm.data(), d_arm, arm.size() * sizeof(float), cudaMemcpyDeviceToHost);

            check(std::memcmp(ref.data(), arm.data(), ref.size() * sizeof(float)) == 0,
                  "the tiled launch is not bitwise the one-row launch", name, rows, 0.0, 1.0);
            for (int i = 0; i < s.n_out; ++i) {
                check(std::isfinite(arm[(size_t) i]), "a row was left unwritten", name, rows, i, 1.0);
                const double a = ref[(size_t) i], b = arm[(size_t) i];
                const double rel = std::fabs(a) > 1e-30 ? std::fabs(a - b) / std::fabs(a) : std::fabs(a - b);
                if (rel > worst) worst = rel;
            }
            ++checks;
        }

        // Refusals: one row and sixteen rows are not this launch's tilings, and a row width that is not a whole
        // number of Q8_0 blocks has no layout here.  Nothing is enqueued, so the caller keeps native_mmvq().
        check(!hyper::q8_0_head_tile(d_w, d_xq, d_arm, s.n_in, s.n_out, 1, stream),
              "the launch took one row a block", name, 1, 0.0, 1.0);
        check(!hyper::q8_0_head_tile(d_w, d_xq, d_arm, s.n_in, s.n_out, 16, stream),
              "the launch took sixteen rows a block", name, 16, 0.0, 1.0);
        check(!hyper::q8_0_head_tile(d_w, d_xq, d_arm, s.n_in + 1, s.n_out, 8, stream),
              "the launch took a row that is not whole Q8_0 blocks", name, 8, 0.0, 1.0);
        check(!hyper::q8_0_head_tile(nullptr, d_xq, d_arm, s.n_in, s.n_out, 8, stream),
              "the launch took a null weight", name, 8, 0.0, 1.0);
        ++checks;

        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(d_ref);
        cudaFree(d_arm);
    }

    cudaStreamDestroy(stream);
    if (failures != 0) {
        std::fprintf(stderr, "head_tile_parity: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("head_tile_parity: %d checks; 4 and 8 rows a block are bitwise the one-row launch, worst relative "
                "difference %.3g\n", checks, worst);
    return 0;
}
