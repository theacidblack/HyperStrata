// tests/core/qwen4_select_pack_test.cpp - P1's packing: qsa_select_device's QsaSelection is turned into the
// mask's idx_sel_ rows and idx_tail_ exactly as qwen4.cpp does it (two strided copies), with the -1 padding and
// the int64 tails the mask reads.  Needs a card; skips (77) without one.
#include "qwen4_qsa.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace q4 = strata::poly::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::vector<float> make_scores(int n) {
    std::vector<float> s((size_t) n);
    uint32_t seed = 0x13579bdfu;
    for (int b = 0; b < n; ++b) {
        seed = seed * 1664525u + 1013904223u;
        s[(size_t) b] = (float) (seed >> 8) / 16777216.f;
        if (b % 7 == 0) s[(size_t) b] = 0.5f;   // exact ties
    }
    return s;
}

}  // namespace

int main() {
    std::printf("qwen4_select_pack_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 0) {
        std::printf("qwen4_select_pack_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    constexpr int kMax = 2048;
    q4::QsaSelectWorkspace ws;
    if (!q4::qsa_select_workspace_init(&ws, kMax)) {
        std::printf("qwen4_select_pack_test: workspace allocation failed\n");
        return 1;
    }
    float* d_score = nullptr;
    cudaMalloc(&d_score, sizeof(float) * (size_t) kMax);
    q4::QsaSelection* dsel = nullptr;
    cudaMalloc(&dsel, sizeof(q4::QsaSelection));
    int32_t* d_sel = nullptr;
    int32_t* d_tail = nullptr;
    cudaMalloc(&d_sel, sizeof(int32_t) * (size_t) q4::kQsaTopBlocks);
    cudaMalloc(&d_tail, sizeof(int32_t) * 2);
    if (!d_score || !dsel || !d_sel || !d_tail) {
        std::printf("qwen4_select_pack_test: allocation failed\n");
        return 1;
    }

    const struct {
        int nc;
        int64_t pos;
        int top;
    } cases[] = {{0, 1, 4}, {3, 11, 4}, {7, 30, 4}, {64, 255, 16}, {1024, 4097, 512}};
    for (const auto& c : cases) {
        const std::vector<float> score = make_scores(c.nc);
        q4::QsaSelection host;
        const bool host_ok = q4::qsa_select(score.data(), c.nc, c.pos, &host, q4::kQsaRatio, c.top);
        if (c.nc > 0) cudaMemcpy(d_score, score.data(), sizeof(float) * (size_t) c.nc, cudaMemcpyHostToDevice);
        cudaMemset(dsel, 0xFF, sizeof(q4::QsaSelection));   // -1 block padding, as idx_run() leaves it
        q4::qsa_select_device(c.nc > 0 ? d_score : nullptr, c.nc, c.pos, dsel, &ws, q4::kQsaRatio, c.top);

        // The two copies qwen4.cpp makes from the QsaSelection.
        const size_t sel_row = (size_t) q4::kQsaTopBlocks * sizeof(int32_t);
        cudaMemcpy2D(d_sel, sel_row, (const char*) dsel + offsetof(q4::QsaSelection, block),
                     sizeof(q4::QsaSelection), sel_row, 1, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D(d_tail, 2 * sizeof(int32_t), (const char*) dsel + offsetof(q4::QsaSelection, tail_first),
                     sizeof(q4::QsaSelection), sizeof(int32_t), 1, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D((char*) d_tail + sizeof(int32_t), 2 * sizeof(int32_t),
                     (const char*) dsel + offsetof(q4::QsaSelection, tail_last), sizeof(q4::QsaSelection),
                     sizeof(int32_t), 1, cudaMemcpyDeviceToDevice);
        std::vector<int32_t> got_sel((size_t) q4::kQsaTopBlocks), got_tail(2);
        cudaMemcpy(got_sel.data(), d_sel, sel_row, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_tail.data(), d_tail, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);

        bool ids = host_ok;
        for (int i = 0; i < host.n_block; ++i) ids = ids && got_sel[(size_t) i] == host.block[i];
        for (int i = host.n_block; i < q4::kQsaTopBlocks; ++i) ids = ids && got_sel[(size_t) i] == -1;
        const bool tail = got_tail[0] == (int32_t) host.tail_first && got_tail[1] == (int32_t) host.tail_last;
        char what[160];
        std::snprintf(what, sizeof what, "nc %d pos %lld: packed ids and -1 padding equal the host selection",
                      c.nc, (long long) c.pos);
        check(ids, what);
        std::snprintf(what, sizeof what, "nc %d pos %lld: packed tail equals the host tail", c.nc, (long long) c.pos);
        check(tail, what);
    }

    cudaFree(d_score);
    cudaFree(dsel);
    cudaFree(d_sel);
    cudaFree(d_tail);
    q4::qsa_select_workspace_destroy(&ws);
    if (g_fail) {
        std::printf("qwen4_select_pack_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_select_pack_test: %d checks, all passed\n", g_checks);
    return 0;
}
