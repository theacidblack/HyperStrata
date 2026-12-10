// tests/core/qwen4_ple_row_ring_test.cpp - the PLE block run a row at a time, each row on its own position ring.
//
// A batched decode call may carry rows of several sequences (step(), graphs.cpp), and the per-layer embedding must
// hash and convolve each row against that row's own ring.  The engine does that by running the one-sequence span a
// row at a time (model/qwen4.cpp, ple_apply_span), which is exactly the single-row call ple_postops() makes here.
// What this test pins on a card is the property that makes that composition safe:
//
//   1. a row's result is the single-row call alone with that ring, bit for bit, whatever ran before it;
//   2. the call reads only the ring it was handed and writes only that ring's slot for its own position: another
//      sequence's ring is untouched, so one row can never answer from, or spoil, another's history.
//
// Needs a card; skips (77) without one.
#include "ple/qwen4_ple_block.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace q4 = hyper::qwen4;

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
        v[i] = base + (float) (seed >> 9) / 8388608.f;
    }
    return v;
}

std::vector<float> pull(const float* p, size_t count) {
    std::vector<float> v(count);
    if (cudaMemcpy(v.data(), p, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) v.clear();
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    size_t first = (size_t) -1;
    if (a.size() != b.size() || a.empty()) {
        std::printf("  %-92s FAIL (size)\n", what);
        ++g_checks;
        ++g_fail;
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            first = i;
            break;
        }
    check(first == (size_t) -1, what);
    if (first != (size_t) -1) std::printf("      first difference at %zu\n", first);
    return first == (size_t) -1;
}

}  // namespace

int main() {
    std::printf("qwen4_ple_row_ring_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("qwen4_ple_row_ring_test: no CUDA device, skipped\n");
        return 77;
    }
    CUDA_OK(cudaFree(nullptr), "card init");

    // The block's shape, small: hc 4, e 16, four taps three apart, so nine history rows and a ring of 32.
    const int hc = 4, e = 16, taps = 4, dil = 3, hist = (taps - 1) * dil;   // 9
    const int ring_rows = 32;
    const size_t hce = (size_t) hc * (size_t) e;
    const size_t ringf = (size_t) ring_rows * hce;
    const int64_t pos_a = 10, pos_b = 13;   // two sequences, each with its own history behind it

    std::vector<float> h_gamk(hce), h_gamq(hce), h_gamc(hce), h_w((size_t) e * (size_t) taps);
    for (size_t i = 0; i < hce; ++i) {
        h_gamk[i] = 0.5f + 0.01f * (float) (i % 7);
        h_gamq[i] = 0.7f + 0.01f * (float) (i % 5);
        h_gamc[i] = 0.9f + 0.01f * (float) (i % 3);
    }
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = 0.02f * (float) (1 + i % 11);

    const std::vector<float> h_key = pattern(hce, 11u, 0.1f);
    const std::vector<float> h_query = pattern(hce, 23u, 0.2f);
    const std::vector<float> h_val = pattern((size_t) e, 37u, 0.3f);
    const std::vector<float> h_r0 = pattern(hce, 71u, 0.4f);
    const std::vector<float> h_ring_a = pattern(ringf, 91u, 0.05f);
    const std::vector<float> h_ring_b = pattern(ringf, 107u, 0.5f);

    const size_t normf = (size_t) hist * hce + hce;   // the history rows, then the row
    float* d_key = dev_alloc(hce, h_key);
    float* d_query = dev_alloc(hce, h_query);
    float* d_val = dev_alloc((size_t) e, h_val);
    float* d_gamk = dev_alloc(hce, h_gamk);
    float* d_gamq = dev_alloc(hce, h_gamq);
    float* d_gamc = dev_alloc(hce, h_gamc);
    float* d_w = dev_alloc(h_w.size(), h_w);
    float* d_keyn = dev_alloc(hce, {});
    float* d_qn = dev_alloc(hce, {});
    float* d_gated = dev_alloc(hce, {});
    float* d_norm = dev_alloc(normf, {});
    // The two rings, and the two rows' results in one call's r_ (each row starting from the same residual).
    std::vector<float> h_rr = h_r0;
    h_rr.insert(h_rr.end(), h_r0.begin(), h_r0.end());
    float* d_ring_a = dev_alloc(ringf, h_ring_a);
    float* d_ring_b = dev_alloc(ringf, h_ring_b);
    float* d_rr = dev_alloc(2 * hce, h_rr);
    // The solo references: one row, one ring, fresh scratch and a fresh r_.
    float* d_r_alone_a = dev_alloc(hce, h_r0);
    float* d_r_alone_b = dev_alloc(hce, h_r0);
    float *d_keyn2 = dev_alloc(hce, {}), *d_qn2 = dev_alloc(hce, {}), *d_gated2 = dev_alloc(hce, {});
    float* d_norm2 = dev_alloc(normf, {});
    float* d_ring2 = dev_alloc(ringf, {});
    if (!d_key || !d_query || !d_val || !d_gamk || !d_gamq || !d_gamc || !d_w || !d_keyn || !d_qn || !d_gated ||
        !d_norm || !d_ring_a || !d_ring_b || !d_rr || !d_r_alone_a || !d_r_alone_b || !d_keyn2 || !d_qn2 ||
        !d_gated2 || !d_norm2 || !d_ring2) {
        std::printf("qwen4_ple_row_ring_test: device allocation failed\n");
        return 1;
    }
    cudaStream_t s = nullptr;

    // The row path: row 0 on sequence A's ring at its own position, then row 1 on sequence B's, one call each.
    q4::ple_postops(d_key, d_query, d_val, d_gamk, d_gamq, d_gamc, d_w, d_keyn, d_qn, d_gated, d_norm, d_ring_a,
                    ring_rows, pos_a, d_rr, hc, e, taps, dil, 1, hist, 1e-6f, s);
    q4::ple_postops(d_key, d_query, d_val, d_gamk, d_gamq, d_gamc, d_w, d_keyn, d_qn, d_gated, d_norm, d_ring_b,
                    ring_rows, pos_b, d_rr + hce, hc, e, taps, dil, 1, hist, 1e-6f, s);
    CUDA_OK(cudaDeviceSynchronize(), "row path");

    // The same two rows, each made alone on its own ring, into its own r_.
    CUDA_OK(cudaMemcpy(d_ring2, d_ring_a, ringf * sizeof(float), cudaMemcpyDeviceToDevice), "ring a copy");
    q4::ple_postops(d_key, d_query, d_val, d_gamk, d_gamq, d_gamc, d_w, d_keyn2, d_qn2, d_gated2, d_norm2, d_ring2,
                    ring_rows, pos_a, d_r_alone_a, hc, e, taps, dil, 1, hist, 1e-6f, s);
    CUDA_OK(cudaMemcpy(d_ring2, d_ring_b, ringf * sizeof(float), cudaMemcpyDeviceToDevice), "ring b copy");
    q4::ple_postops(d_key, d_query, d_val, d_gamk, d_gamq, d_gamc, d_w, d_keyn2, d_qn2, d_gated2, d_norm2, d_ring2,
                    ring_rows, pos_b, d_r_alone_b, hc, e, taps, dil, 1, hist, 1e-6f, s);
    CUDA_OK(cudaDeviceSynchronize(), "solo runs");

    // What each ring looked like before the other row ran, to show nothing crossed.
    const std::vector<float> ring_a_now = pull(d_ring_a, ringf);
    const std::vector<float> ring_b_now = pull(d_ring_b, ringf);

    // 1. Numbers: a row's result is that row's call alone, whatever ran before it.
    const std::vector<float> row_a = pull(d_rr, hce), row_b = pull(d_rr + hce, hce);
    same_bits(row_a, pull(d_r_alone_a, hce), "row A is its own ring's single-row call, bit for bit");
    same_bits(row_b, pull(d_r_alone_b, hce), "row B is its own ring's single-row call, bit for bit");
    check(std::memcmp(row_a.data(), row_b.data(), hce * sizeof(float)) != 0,
          "two rings give two different rows: the ring a row is handed is read");

    // 2. Isolation: each ring differs from its seeded copy only at the slot its own row wrote.
    const auto only_slot = [&](const std::vector<float>& seeded, const std::vector<float>& now, int64_t pos) {
        const size_t slot = (size_t) (pos % ring_rows);
        for (size_t i = 0; i < (size_t) ring_rows; ++i) {
            if (i == slot) continue;
            if (std::memcmp(&seeded[i * hce], &now[i * hce], hce * sizeof(float)) != 0) return false;
        }
        return true;
    };
    check(only_slot(h_ring_a, ring_a_now, pos_a), "ring A changed only at its own row's slot");
    check(only_slot(h_ring_b, ring_b_now, pos_b), "ring B changed only at its own row's slot");

    cudaFree(d_key);
    cudaFree(d_query);
    cudaFree(d_val);
    cudaFree(d_gamk);
    cudaFree(d_gamq);
    cudaFree(d_gamc);
    cudaFree(d_w);
    cudaFree(d_keyn);
    cudaFree(d_qn);
    cudaFree(d_gated);
    cudaFree(d_norm);
    cudaFree(d_ring_a);
    cudaFree(d_ring_b);
    cudaFree(d_rr);
    cudaFree(d_r_alone_a);
    cudaFree(d_r_alone_b);
    cudaFree(d_keyn2);
    cudaFree(d_qn2);
    cudaFree(d_gated2);
    cudaFree(d_norm2);
    cudaFree(d_ring2);

    std::printf("qwen4_ple_row_ring_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
