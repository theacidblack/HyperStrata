// tests/core/qwen4_ple_block_batch_test.cpp - Qwen4's per-layer embedding block, batched over a chunk.
//
// The unit's prefill runs the block one chunk at a time: ple_norm, ple_gate, ple_norm, ple_conv and ple_add
// take the chunk's rows in one launch each, and the conv's recent taps read the rows already normed into the
// same buffer.  This test pins both halves of that contract on a card:
//
//   1. Numbers: a chunk of rows through the batch calls equals the same rows through one call each, bit for
//      bit, including a history row set that the conv crosses.
//   2. Launches: the block issues six launches for a chunk whatever its row count, and six per row when it
//      runs one row at a time.  A revert to the per-token composition fails here.
//
// Needs a card; skips (77) without one.
#include "ple/qwen4_ple_block.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace q4 = strata::poly::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

#define CUDA_OK(expr, what)                                                                     \
    do {                                                                                        \
        cudaError_t _e = (expr);                                                                \
        if (_e != cudaSuccess) {                                                                \
            std::printf("FAIL %s: %s\n", (what), cudaGetErrorString(_e));                       \
            ++g_fail;                                                                           \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

float* dev_alloc(size_t count, const std::vector<float>& host) {
    float* p = nullptr;
    if (cudaMalloc(&p, count * sizeof(float)) != cudaSuccess) return nullptr;
    if (!host.empty() && cudaMemcpy(p, host.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return nullptr;
    return p;
}

std::vector<float> pattern(size_t count, unsigned seed, float base) {
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        seed = seed * 1664525u + 1013904223u;
        v[i] = base + (float) (seed >> 9) / 8388608.f;   // a small deterministic spread
    }
    return v;
}

std::vector<float> pull(const float* p, size_t count) {
    std::vector<float> v(count);
    if (cudaMemcpy(v.data(), p, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) v.clear();
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    if (a.size() != b.size() || a.empty()) {
        std::printf("  %-92s FAIL (size)\n", what);
        ++g_checks;
        ++g_fail;
        return false;
    }
    size_t first = (size_t) -1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            first = i;
            break;
        }
    }
    check(first == (size_t) -1, what);
    if (first != (size_t) -1)
        std::printf("      first difference at %zu: batched %.9g, one call %.9g\n", first, a[first], b[first]);
    return first == (size_t) -1;
}

}  // namespace

int main() {
    std::printf("qwen4_ple_block_batch_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("qwen4_ple_block_batch_test: no CUDA device, skipped\n");
        return 77;
    }
    CUDA_OK(cudaFree(nullptr), "card init");

    // The real block is hc 4 and e 2048; a smaller e keeps the test fast and still covers the row layout.
    const int hc = 4, e = 16, taps = 4, dil = 3, hist = (taps - 1) * dil;   // 9
    const int rows = 5;                                                     // crosses the taps for rows 3 and 4
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t rowf = hce;
    const size_t histf = (size_t) hist * rowf;
    const size_t rowsf = (size_t) rows * rowf;

    // Inputs: key/query in [rows][hc][e], value in [rows][e], the conv weights [e*taps] tap-fast.
    const std::vector<float> h_key = pattern(rowsf, 11u, 0.1f);
    const std::vector<float> h_query = pattern(rowsf, 23u, 0.2f);
    const std::vector<float> h_value = pattern((size_t) rows * (size_t) e, 37u, 0.3f);
    std::vector<float> h_gamk(hce), h_gamq(hce), h_gamc(hce), h_w((size_t) e * (size_t) taps);
    for (size_t i = 0; i < hce; ++i) {
        h_gamk[i] = 0.5f + 0.01f * (float) (i % 7);
        h_gamq[i] = 0.7f + 0.01f * (float) (i % 5);
        h_gamc[i] = 0.9f + 0.01f * (float) (i % 3);
    }
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = 0.02f * (float) (1 + i % 11);
    const std::vector<float> h_hist = pattern(histf, 53u, 0.05f);   // non-zero: the conv must use it
    std::vector<float> h_r0 = pattern(rowsf, 71u, 0.4f);

    float *d_key = dev_alloc(rowsf, h_key), *d_query = dev_alloc(rowsf, h_query);
    float* d_value = dev_alloc((size_t) rows * (size_t) e, h_value);
    float *d_gamk = dev_alloc(hce, h_gamk), *d_gamq = dev_alloc(hce, h_gamq), *d_gamc = dev_alloc(hce, h_gamc);
    float* d_w = dev_alloc(h_w.size(), h_w);
    float *d_keyn = dev_alloc(rowsf, {}), *d_qn = dev_alloc(rowsf, {}), *d_gated = dev_alloc(rowsf, {});
    float* d_conv = dev_alloc(rowsf, {});
    float* d_normbuf = dev_alloc(histf + rowsf, h_hist);   // history rows, then the chunk's rows
    float* d_r = dev_alloc(rowsf, h_r0);
    // One-call reference scratch: one row at a time, with its own history.
    float *r_keyn = dev_alloc(rowsf, {}), *r_qn = dev_alloc(rowsf, {}), *r_gated = dev_alloc(rowsf, {});
    float *r_conv = dev_alloc(rowsf, {}), *r_norms = dev_alloc(histf + rowsf, h_hist);
    float* r_r = dev_alloc(rowsf, h_r0);
    if (!d_key || !d_query || !d_value || !d_gamk || !d_gamq || !d_gamc || !d_w || !d_keyn || !d_qn ||
        !d_gated || !d_conv || !d_normbuf || !d_r || !r_keyn || !r_qn || !r_gated || !r_conv || !r_norms ||
        !r_r) {
        std::printf("qwen4_ple_block_batch_test: device allocation failed\n");
        return 1;
    }
    cudaStream_t s = nullptr;

    // The batched chunk, exactly the calls qwen4.cpp's chunk loop makes.
    q4::ple_launch_reset();
    q4::ple_norm(d_key, d_gamk, d_keyn, hc, e, rows, 1e-6f, s);
    q4::ple_norm(d_query, d_gamq, d_qn, hc, e, rows, 1e-6f, s);
    q4::ple_gate(d_keyn, d_qn, d_value, d_gated, hc, e, rows, s);
    q4::ple_norm(d_gated, d_gamc, d_normbuf + histf, hc, e, rows, 1e-6f, s);
    q4::ple_conv(d_normbuf, d_w, d_conv, hc, e, taps, dil, rows, hist, s);
    q4::ple_add(d_r, d_gated, d_conv, hc, e, rows, s);
    const int batched_launches = q4::ple_launch_count();
    CUDA_OK(cudaDeviceSynchronize(), "batched run");

    // The same rows one call at a time, the composition the batching replaced.
    q4::ple_launch_reset();
    for (int r = 0; r < rows; ++r) {
        const size_t at = (size_t) r * rowf;
        q4::ple_norm(d_key + at, d_gamk, r_keyn + at, hc, e, 1, 1e-6f, s);
        q4::ple_norm(d_query + at, d_gamq, r_qn + at, hc, e, 1, 1e-6f, s);
        q4::ple_gate(r_keyn + at, r_qn + at, d_value + (size_t) r * (size_t) e, r_gated + at, hc, e, 1, s);
        // The conv's window moves with the row: row r reads the nine positions before it plus itself, so its
        // norm lands at hist + r and the conv starts at r in the same buffer.  This is what the old per-token
        // loop built a row at a time from the ring.
        q4::ple_norm(r_gated + at, d_gamc, r_norms + histf + at, hc, e, 1, 1e-6f, s);
        q4::ple_conv(r_norms + at, d_w, r_conv + at, hc, e, taps, dil, 1, hist, s);
        q4::ple_add(r_r + at, r_gated + at, r_conv + at, hc, e, 1, s);
    }
    const int per_row_launches = q4::ple_launch_count();
    CUDA_OK(cudaDeviceSynchronize(), "one-call run");

    // 1. Numbers: the batch must be the rows, not an approximation of them.
    same_bits(pull(d_keyn, rowsf), pull(r_keyn, rowsf), "normed key is row for row the one-call result");
    same_bits(pull(d_qn, rowsf), pull(r_qn, rowsf), "normed query is row for row the one-call result");
    same_bits(pull(d_gated, rowsf), pull(r_gated, rowsf), "gate and value broadcast match one call");
    same_bits(pull(d_conv, rowsf), pull(r_conv, rowsf),
              "dilated conv matches one call, history row and within-chunk taps included");
    same_bits(pull(d_r, rowsf), pull(r_r, rowsf), "the residual add matches one call");

    // 2. Launches: six a chunk regardless of rows; six a row when the block runs one row at a time.
    check(batched_launches == 6, "the batched block issues 6 launches for a chunk of rows");
    check(per_row_launches == 6 * rows, "one row at a time issues 6 launches a row, so the batch is 5x fewer");

    // A second chunk shape: the launch count must not grow with the rows either.
    q4::ple_launch_reset();
    q4::ple_norm(d_key, d_gamk, d_keyn, hc, e, 1, 1e-6f, s);
    q4::ple_norm(d_query, d_gamq, d_qn, hc, e, 1, 1e-6f, s);
    q4::ple_gate(d_keyn, d_qn, d_value, d_gated, hc, e, 1, s);
    q4::ple_norm(d_gated, d_gamc, d_normbuf + histf, hc, e, 1, 1e-6f, s);
    q4::ple_conv(d_normbuf, d_w, d_conv, hc, e, taps, dil, 1, hist, s);
    q4::ple_add(d_r, d_gated, d_conv, hc, e, 1, s);
    check(q4::ple_launch_count() == 6, "a one-row chunk still issues 6 launches, the same fixed set");

    cudaFree(d_key);
    cudaFree(d_query);
    cudaFree(d_value);
    cudaFree(d_gamk);
    cudaFree(d_gamq);
    cudaFree(d_gamc);
    cudaFree(d_w);
    cudaFree(d_keyn);
    cudaFree(d_qn);
    cudaFree(d_gated);
    cudaFree(d_conv);
    cudaFree(d_normbuf);
    cudaFree(d_r);
    cudaFree(r_keyn);
    cudaFree(r_qn);
    cudaFree(r_gated);
    cudaFree(r_conv);
    cudaFree(r_norms);
    cudaFree(r_r);

    std::printf("qwen4_ple_block_batch_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
