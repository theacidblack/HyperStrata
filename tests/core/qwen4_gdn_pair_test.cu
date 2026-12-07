// tests/core/qwen4_gdn_pair_test.cu - Qwen4's beta|alpha projection: one several-matrix launch must give the
// bytes two single launches give, and the fallback must be taken outside its shape.  Needs a card.
//
// WHY IT EXISTS.  `ssm_beta_alpha` is one GGUF tensor whose first 32 rows are beta and next 32 are alpha, and
// both read the same token image.  Qwen4::gdn() now computes them with gdn_project_beta_alpha(), one
// native_mmvq_slots launch for 2 * rows matrices, instead of two launches.  A merged launch is only a win if its
// output is identical: native_mmvq_slots' contract says matrix i equals native_mmvq(w[i], x[i], y[i], n_in,
// n_out, 1), and this test holds the pair call to the two launches it replaces for the shapes a GDN block has.
//
// THE DATA.  Weights are random bytes with normal fp16 scales in the block headers, as mmvq_multi_parity does:
// random scale bytes would put inf and NaN in the outputs, and every NaN comes out as the same bits.
//
// usage: qwen4_gdn_pair_test   (exit 0: every case matched; exit 77: no card)
#include "gdn/qwen4_gdn.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace q4 = strata::poly::qwen4;

struct Case {
    const char* name;
    int type;          // stable GGML type id, from native_mmvq.hpp
    int block_elems;   // elements per weight block
    int block_bytes;
    int scale_at0;     // byte offsets of the block's fp16 scale(s), -1 = none
    int scale_at1;
};

// The formats a Qwen4 projection takes, with the block layout mmvq_multi_parity reads from native_mmvq.cu.
const Case CASES[] = {
    {"Q4_K", 12, 256, 144, 0, 2},      // Q4KBlock: half2 dm
    {"Q6_K", 14, 256, 210, 208, -1},   // Q6KBlock: half d after ql, qh, scales
    {"Q8_0", 8, 32, 34, 0, -1},        // Q80Block: half d
};

constexpr int kIn = 2048;      // n_embd on Qwen4
constexpr int kHead = 32;      // v_heads, so ssm_beta_alpha is [2048, 64]

// A normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign.
std::uint16_t sane_half(std::mt19937& rng) {
    const std::uint32_t r = rng();
    const std::uint16_t exp = (std::uint16_t) (5 + (r % 5));
    return (std::uint16_t) (((r >> 8) & 0x8000u) | (exp << 10) | (r & 0x03FFu));
}

template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    if (cudaMalloc(&p, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        return nullptr;
    }
    return (T*) p;
}

bool check(const Case& c, int rows, unsigned seed, cudaStream_t st) {
    std::mt19937 rng(seed);
    const int row_bytes = kIn / c.block_elems * c.block_bytes;
    const size_t bytes = (size_t) kHead * (size_t) row_bytes;
    std::vector<std::uint8_t> beta(bytes), alpha(bytes);
    for (auto& b : beta) b = (std::uint8_t) rng();
    for (auto& b : alpha) b = (std::uint8_t) rng();
    // Rewrite each block's fp16 scale bytes with a normal value, for both matrices.
    for (std::vector<std::uint8_t>* m : {&beta, &alpha}) {
        for (int row = 0; row < kHead; ++row) {
            for (int blk = 0; blk < kIn / c.block_elems; ++blk) {
                std::uint8_t* blk_at = m->data() + (size_t) row * (size_t) row_bytes +
                                       (size_t) blk * (size_t) c.block_bytes;
                for (int off : {c.scale_at0, c.scale_at1}) {
                    if (off < 0) continue;
                    const std::uint16_t h = sane_half(rng);
                    std::memcpy(blk_at + off, &h, sizeof(h));
                }
            }
        }
    }
    std::vector<float> x((size_t) rows * kIn);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);

    const size_t out_n = (size_t) rows * kHead;
    std::vector<float> ref_b(out_n, 0.f), ref_a(out_n, 0.f), got_b(out_n, -7.f), got_a(out_n, -7.f);
    std::uint8_t *d_beta = up(beta), *d_alpha = up(alpha);
    float* d_x = up(x);
    float* d_refb = up(ref_b);
    float* d_refa = up(ref_a);
    float* d_gotb = up(got_b);
    float* d_gota = up(got_a);
    void* d_xq = nullptr;
    const size_t qbytes = strata::kernels::native_q8_1_bytes(kIn) * (size_t) rows;
    const bool alloc = d_beta && d_alpha && d_x && d_refb && d_refa && d_gotb && d_gota &&
                       cudaMalloc(&d_xq, qbytes) == cudaSuccess;
    bool ok = alloc;
    if (alloc) {
        // The image quant_xn() writes: each token's blocks back to back, so the pair call can step a token at
        // native_q8_1_bytes(kIn).
        cudaMemsetAsync(d_xq, 0, qbytes, st);
        strata::kernels::native_quantize_q8_1(d_x, d_xq, kIn * rows, 1, st);
        // The two launches the pair call replaces, in groups of the 8 columns a multi-column call takes.
        const size_t token = strata::kernels::native_q8_1_bytes(kIn);
        for (int t0 = 0; t0 < rows; t0 += 8) {
            const int n = rows - t0 < 8 ? rows - t0 : 8;
            const void* xq = (const std::uint8_t*) d_xq + (size_t) t0 * token;
            strata::kernels::native_mmvq(c.type, d_beta, xq, d_refb + (size_t) t0 * kHead, kIn, kHead, n, st);
            strata::kernels::native_mmvq(c.type, d_alpha, xq, d_refa + (size_t) t0 * kHead, kIn, kHead, n, st);
        }
        const bool one = q4::gdn_project_beta_alpha(c.type, d_beta, d_alpha, d_xq, d_gotb, d_gota, rows, kIn,
                                                    kHead, st);
        ok = one && cudaStreamSynchronize(st) == cudaSuccess;
        if (ok) {
            ok = cudaMemcpy(got_b.data(), d_gotb, out_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(got_a.data(), d_gota, out_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(ref_b.data(), d_refb, out_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(ref_a.data(), d_refa, out_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            ok = ok && std::memcmp(got_b.data(), ref_b.data(), out_n * sizeof(float)) == 0 &&
                 std::memcmp(got_a.data(), ref_a.data(), out_n * sizeof(float)) == 0;
        }
        if (ok) {
            ok = cudaMemcpy(got_b.data(), d_gotb, out_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(got_a.data(), d_gota, out_n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            ok = ok && std::memcmp(got_b.data(), ref_b.data(), out_n * sizeof(float)) == 0 &&
                 std::memcmp(got_a.data(), ref_a.data(), out_n * sizeof(float)) == 0;
        }
    }
    cudaFree(d_xq);
    cudaFree(d_gota);
    cudaFree(d_gotb);
    cudaFree(d_refa);
    cudaFree(d_refb);
    cudaFree(d_x);
    cudaFree(d_alpha);
    cudaFree(d_beta);
    std::printf("%s rows=%d: %s\n", c.name, rows, ok ? "ok" : "FAIL");
    return ok;
}

bool check_gate() {
    // One row past the slot list's half (16) must be refused with nothing launched, so the caller keeps its two
    // launches.  A null output is refused the same way, before anything is read.
    float y[64] = {};
    const bool wide = !q4::gdn_project_beta_alpha(12, y, y, y, y, y, strata::kernels::kMmvqSlotsMax / 2 + 1,
                                                  kIn, kHead, nullptr);
    const bool zero = !q4::gdn_project_beta_alpha(12, nullptr, y, y, y, y, 1, kIn, kHead, nullptr);
    const bool ok = wide && zero;
    std::printf("gate: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a failure's lines must arrive before the process ends
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) {
        std::printf("skip: no CUDA stream\n");
        return 77;
    }
    bool ok = check_gate();
    int checks = 1;
    for (const Case& c : CASES) {
        for (int rows : {1, 4, 8, 16}) {
            ok = check(c, rows, (unsigned) (rows * 131 + c.type), st) && ok;
            ++checks;
        }
    }
    cudaStreamDestroy(st);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("FAIL: CUDA %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf("qwen4_gdn_pair: %d checks, %s\n", checks, ok ? "all passed" : "failed");
    return ok ? 0 : 1;
}
