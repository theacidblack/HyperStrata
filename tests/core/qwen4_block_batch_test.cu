// tests/core/qwen4_block_batch_test.cu - block 40's attention over n rows is the rows, not an approximation of
// them.  Needs a card; skips (77) without one.
//
// Qwen4::block_attend(pos, n) is the batched form of the stage draft_step() runs for one row.  This test runs the
// same Qwen4 attention shape the block uses (16 heads of 256 on 2 KV heads, scale 1/16, q4_0 cache) over three
// rows at positions base .. base+2, once as a batch and once a row at a time, and requires every row of the batch
// to reproduce the one-row result.  Three arms: dense attend(), the sparse mask with a dense selection (the path
// below the QSA budget), and the sparse mask with the indexer's selected blocks plus its trailing block (the path
// above it).  A batched attention that mixes rows, reads them at the wrong position or drops a row's selection
// fails here before it can silently lower the drafter's acceptance.
#include "attention/qwen4_attend_mask.hpp"
#include "attention/qwen4_qsa.hpp"
#include "strata/hyper/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qwen4_block_batch_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, sizeof(T) * (n ? n : 1)), "cudaMalloc");
    ck(cudaMemset(p, 0, sizeof(T) * (n ? n : 1)), "cudaMemset");
    return p;
}

std::vector<float> pull(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "read back");
    return v;
}

// The largest row-difference between the batch and the row-at-a-time outputs.
double row_delta(const std::vector<float>& batch, const std::vector<float>& one, int rows, int width) {
    double worst = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < width; ++i) {
            const size_t at = (size_t) r * (size_t) width + (size_t) i;
            worst = std::max(worst, (double) std::fabs(batch[at] - one[at]));
        }
    return worst;
}

}  // namespace

int main() {
    std::printf("qwen4_block_batch_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("qwen4_block_batch_test: no CUDA device, skipped\n");
        return 77;
    }
    ck(cudaFree(nullptr), "card init");

    // Qwen4's attention, and block 40's: 16 heads of 256 on 2 KV heads, scale 1/16.
    const int dim = 256, n_head = 16, n_kv = 2;
    const int width = n_kv * dim;
    const float scale = 1.0f / 16.0f;
    const int rows = 3;
    const int keys = 64;                 // 16 complete blocks of 4
    const int64_t base = keys - rows;    // 61: the three rows sit in the last block
    const int row_out = n_head * dim;

    std::mt19937 g(20261206u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) rows * (size_t) row_out), ksrc((size_t) keys * (size_t) width),
        vsrc((size_t) keys * (size_t) width);
    for (auto& x : q) x = nd(g);
    for (auto& x : ksrc) x = nd(g);
    for (auto& x : vsrc) x = nd(g);

    float* dq = dev<float>(q.size());
    float* dk = dev<float>(ksrc.size());
    float* dv = dev<float>(vsrc.size());
    ck(cudaMemcpy(dq, q.data(), sizeof(float) * q.size(), cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(dk, ksrc.data(), sizeof(float) * ksrc.size(), cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dv, vsrc.data(), sizeof(float) * vsrc.size(), cudaMemcpyHostToDevice), "V");

    // The block's own q4_0 cache, written with the engine's store.
    const int nb = width / 32;
    uint8_t* kq = dev<uint8_t>((size_t) keys * (size_t) width / 2);
    uint8_t* vq = dev<uint8_t>((size_t) keys * (size_t) width / 2);
    uint16_t* ks = dev<uint16_t>((size_t) keys * (size_t) nb);
    uint16_t* vs = dev<uint16_t>((size_t) keys * (size_t) nb);
    store_q4(dk, kq, ks, width, 0, keys, nullptr);
    store_q4(dv, vq, vs, width, 0, keys, nullptr);
    ck(cudaDeviceSynchronize(), "stores");

    const size_t score_floats = (size_t) rows * (size_t) n_head * (size_t) (base + rows);
    float* dscore = dev<float>(score_floats);
    float* dscore1 = dev<float>((size_t) n_head * (size_t) (base + rows));
    float* dbatch = dev<float>((size_t) rows * (size_t) row_out);
    float* done = dev<float>((size_t) rows * (size_t) row_out);

    // ---- 1. Dense attend(): one launch of three rows against three launches of one.
    {
        attend(dq, nullptr, nullptr, base, rows, dscore, rows, dbatch, dim, n_head, n_kv, scale, nullptr, 0, 0,
               false, nullptr, 0, 0, Kvq8{}, Kvq8{}, nullptr, 0, Kvq4{kq, ks}, Kvq4{vq, vs});
        ck(cudaGetLastError(), "batched dense attend");
        for (int r = 0; r < rows; ++r)
            attend(dq + (size_t) r * row_out, nullptr, nullptr, base + r, 1, dscore1, 1,
                   done + (size_t) r * row_out, dim, n_head, n_kv, scale, nullptr, 0, 0, false, nullptr, 0, 0,
                   Kvq8{}, Kvq8{}, nullptr, 0, Kvq4{kq, ks}, Kvq4{vq, vs});
        ck(cudaDeviceSynchronize(), "dense attend");
        const double d = row_delta(pull(dbatch, (size_t) rows * row_out), pull(done, (size_t) rows * row_out),
                                   rows, row_out);
        std::printf("  dense attend: max row |diff| %.3e\n", d);
        check(d <= 1e-4, "dense attend over 3 rows reproduces the 3 one-row results");
    }

    // ---- 2. The sparse mask with a dense selection: the block's own path below the QSA budget.
    {
        constexpr int kStride = qwen4::kQsaTopBlocks;
        // dense_selection()'s bytes: no selected block, and the trailing block starts at 0 and is empty.
        std::vector<int32_t> sel((size_t) rows * kStride, -1), tail((size_t) rows * 2);
        for (int r = 0; r < rows; ++r) {
            tail[(size_t) r * 2] = 0;
            tail[(size_t) r * 2 + 1] = -1;
        }
        int32_t* dsel = dev<int32_t>(sel.size());
        int32_t* dtail = dev<int32_t>(tail.size());
        ck(cudaMemcpy(dsel, sel.data(), sizeof(int32_t) * sel.size(), cudaMemcpyHostToDevice), "sel");
        ck(cudaMemcpy(dtail, tail.data(), sizeof(int32_t) * tail.size(), cudaMemcpyHostToDevice), "tail");
        qwen4::attend_mask_q4(dq, kq, ks, vq, vs, base, rows, dim, n_head, n_kv, scale, dsel, kStride, dtail,
                              dbatch, nullptr);
        ck(cudaGetLastError(), "batched dense-selection mask");
        std::vector<int32_t> sel1((size_t) kStride, -1), tail1 = {0, -1};
        for (int r = 0; r < rows; ++r) {
            ck(cudaMemcpy(dsel, sel1.data(), sizeof(int32_t) * sel1.size(), cudaMemcpyHostToDevice), "sel1");
            ck(cudaMemcpy(dtail, tail1.data(), sizeof(int32_t) * tail1.size(), cudaMemcpyHostToDevice), "tail1");
            qwen4::attend_mask_q4(dq + (size_t) r * row_out, kq, ks, vq, vs, base + r, 1, dim, n_head, n_kv, scale,
                                  dsel, kStride, dtail, done + (size_t) r * row_out, nullptr);
        }
        ck(cudaDeviceSynchronize(), "dense-selection mask");
        const double d = row_delta(pull(dbatch, (size_t) rows * row_out), pull(done, (size_t) rows * row_out),
                                   rows, row_out);
        std::printf("  mask, dense selection: max row |diff| %.3e\n", d);
        check(d <= 1e-4, "the mask over 3 rows reproduces the 3 one-row results (dense selection)");
        cudaFree(dsel);
        cudaFree(dtail);
    }

    // ---- 3. The sparse mask with the indexer's selected blocks and each row's trailing block.
    {
        constexpr int kStride = qwen4::kQsaTopBlocks;
        const int complete = (int) (base / 4);   // blocks 0 .. 14; block 15 is the trailing one
        std::vector<int32_t> sel((size_t) rows * kStride, -1), tail((size_t) rows * 2);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < complete; ++b) sel[(size_t) r * kStride + (size_t) b] = b;
            tail[(size_t) r * 2] = (int32_t) (complete * 4);              // 60
            tail[(size_t) r * 2 + 1] = (int32_t) (complete * 4 + 1 + r);  // 61 + r
        }
        int32_t* dsel = dev<int32_t>(sel.size());
        int32_t* dtail = dev<int32_t>(tail.size());
        ck(cudaMemcpy(dsel, sel.data(), sizeof(int32_t) * sel.size(), cudaMemcpyHostToDevice), "sel");
        ck(cudaMemcpy(dtail, tail.data(), sizeof(int32_t) * tail.size(), cudaMemcpyHostToDevice), "tail");
        qwen4::attend_mask_q4(dq, kq, ks, vq, vs, base, rows, dim, n_head, n_kv, scale, dsel, kStride, dtail,
                              dbatch, nullptr);
        ck(cudaGetLastError(), "batched sparse mask");
        std::vector<int32_t> sel1((size_t) kStride, -1), tail1(2);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < complete; ++b) sel1[(size_t) b] = b;
            tail1[0] = (int32_t) (complete * 4);
            tail1[1] = (int32_t) (complete * 4 + 1 + r);
            ck(cudaMemcpy(dsel, sel1.data(), sizeof(int32_t) * sel1.size(), cudaMemcpyHostToDevice), "sel1");
            ck(cudaMemcpy(dtail, tail1.data(), sizeof(int32_t) * tail1.size(), cudaMemcpyHostToDevice), "tail1");
            qwen4::attend_mask_q4(dq + (size_t) r * row_out, kq, ks, vq, vs, base + r, 1, dim, n_head, n_kv, scale,
                                  dsel, kStride, dtail, done + (size_t) r * row_out, nullptr);
        }
        ck(cudaDeviceSynchronize(), "sparse mask");
        const double d = row_delta(pull(dbatch, (size_t) rows * row_out), pull(done, (size_t) rows * row_out),
                                   rows, row_out);
        std::printf("  mask, selected blocks: max row |diff| %.3e\n", d);
        check(d <= 1e-4, "the mask over 3 rows reproduces the 3 one-row results (selected blocks)");
        cudaFree(dsel);
        cudaFree(dtail);
    }

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(kq);
    cudaFree(vq);
    cudaFree(ks);
    cudaFree(vs);
    cudaFree(dscore);
    cudaFree(dscore1);
    cudaFree(dbatch);
    cudaFree(done);

    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("qwen4_block_batch_test: CUDA: %s\n", cudaGetErrorString(e));
        return 1;
    }
    if (g_fail) {
        std::printf("qwen4_block_batch_test: FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("qwen4_block_batch_test: %d checks, all passed\n", g_checks);
    return 0;
}
