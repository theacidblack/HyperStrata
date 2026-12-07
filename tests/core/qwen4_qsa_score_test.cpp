// tests/core/qwen4_qsa_score_test.cpp - Qwen4's indexer score kernel against the exact reduction rule.
//
// The default kernel is key-stationary: a CTA owns a chunk of blocks, keeps a tile of query rows in shared
// memory, loads each pooled key once and loops the tile's rows.  Each head is still reduced with warps in the
// old order.  This test pins two things that are easy to lose:
//
//   1. The value: every score equals the 128-thread shared-tree sum the rule has always used, bit for bit, so
//      the top-512 selection sees the same numbers.  A different summation order fails here.
//   2. The padding: a block past the row's complete count is -INFINITY, as the mask kernel expects.
//
// Needs a card; skips (77) without one.
#include "attention/qwen4_qsa.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

/// IEEE 754 binary16 -> binary32, the same value __half2float returns, so the host reference needs no CUDA.
float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) return s == 0 ? 0.f : -0.f;
        e = 127 - 15 + 1;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        f = s | (e << 23) | (m << 13);
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof out);
    return out;
}

uint32_t g_seed = 0x2468ace1u;
float rnd(float lo, float hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float) (g_seed >> 8) / 16777216.f;
}

/// The rule's score for one (row, block), computed with the shared tree's exact order: 128 leaves, then
/// steps 64, 32, ..., 1, then one ReLU a head, summed in head order.
float host_score(const std::vector<float>& q, const std::vector<uint16_t>& pooled, int row, int block, float scale) {
    float acc = 0.f;
    float sh[128];
    for (int h = 0; h < q4::kQsaHeads; ++h) {
        const float* qh = q.data() + ((size_t) row * q4::kQsaHeads + (size_t) h) * q4::kQsaDim;
        const uint16_t* k = pooled.data() + (size_t) block * q4::kQsaDim;
        for (int d = 0; d < q4::kQsaDim; ++d) sh[d] = qh[d] * half_to_float(k[d]);
        for (int step = 64; step > 0; step >>= 1)
            for (int i = 0; i < step; ++i) sh[i] += sh[i + step];
        if (sh[0] > 0.f) acc += sh[0];
    }
    return acc * scale;
}

}  // namespace

int main() {
    std::printf("qwen4_qsa_score_test\n");
    // The arm test at the end is only meaningful with no arm override in the environment, so the test owns the
    // two flags it reads.  qsa_score_arm() initialises them on this process's first call, which is after this.
#if defined(_WIN32)
    _putenv_s("STRATA_QWEN4_QSA_SPLIT", "");
    _putenv_s("STRATA_QWEN4_QSA_ROWSCORE", "");
#else
    unsetenv("STRATA_QWEN4_QSA_SPLIT");
    unsetenv("STRATA_QWEN4_QSA_ROWSCORE");
#endif
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("qwen4_qsa_score_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    const int rows = 4, n_blocks = 37;
    const int64_t pos0 = 121;   // (pos+1)/4 runs 30..31 over the four rows, so the padding is exercised
    const float scale = 1.f / std::sqrt((float) q4::kQsaDim);
    std::vector<float> q((size_t) rows * q4::kQsaHeads * q4::kQsaDim);
    for (float& v : q) v = rnd(-1.5f, 1.5f);
    std::vector<uint16_t> pooled((size_t) n_blocks * q4::kQsaDim);
    for (size_t i = 0; i < pooled.size(); ++i) {
        // A finite half: sign and mantissa random, exponent 0..29 (no inf, no NaN).
        uint16_t bits = (uint16_t) (rnd(0.f, 1.f) * 65535.f);
        bits = (uint16_t) ((bits & 0x8000u) | (((bits >> 11) % 30u) << 10) | (bits & 0x03FFu));
        pooled[i] = bits;
    }

    float* d_q = nullptr;
    uint16_t* d_pool = nullptr;
    float* d_score = nullptr;
    if (cudaMalloc(&d_q, q.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_pool, pooled.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_score, (size_t) rows * n_blocks * sizeof(float)) != cudaSuccess) {
        std::printf("qwen4_qsa_score_test: device allocation failed\n");
        return 1;
    }
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pool, pooled.data(), pooled.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemset(d_score, 0, (size_t) rows * n_blocks * sizeof(float));
    q4::qsa_score_f16(d_q, d_pool, d_score, n_blocks, rows, pos0, n_blocks, scale, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("qwen4_qsa_score_test: the score kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<float> got((size_t) rows * n_blocks);
    cudaMemcpy(got.data(), d_score, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    int value_bad = 0, pad_bad = 0;
    for (int r = 0; r < rows; ++r) {
        const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
        for (int b = 0; b < n_blocks; ++b) {
            const float g = got[(size_t) r * n_blocks + b];
            if (b >= nc) {
                if (!std::isinf(g) || g > 0.f) ++pad_bad;
            } else {
                const float want = host_score(q, pooled, r, b, scale);
                if (std::memcmp(&g, &want, sizeof(float)) != 0) {
                    if (value_bad == 0)
                        std::printf("      first value difference row %d block %d: got %.9g want %.9g\n", r, b, g, want);
                    ++value_bad;
                }
            }
        }
    }
    check(value_bad == 0, "every complete-block score equals the 128-thread tree sum, bit for bit");
    check(pad_bad == 0, "every block past the row's complete count is -INFINITY (the mask's padding)");

    // A second shape: one row must give the same values as the four-row call's first row.
    std::vector<float> one((size_t) n_blocks);
    cudaMemcpy(d_score, got.data(), (size_t) n_blocks * sizeof(float), cudaMemcpyHostToDevice);
    q4::qsa_score_f16(d_q, d_pool, d_score, n_blocks, 1, pos0, n_blocks, scale, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(one.data(), d_score, (size_t) n_blocks * sizeof(float), cudaMemcpyDeviceToHost);
    int one_bad = 0;
    for (int b = 0; b < n_blocks; ++b)
        if (std::memcmp(&one[(size_t) b], &got[(size_t) b], sizeof(float)) != 0) ++one_bad;
    check(one_bad == 0, "a one-row call gives the same scores as the same row in a four-row call");

    // A decode window's shape: one row over a context-sized block count.  The window kernel splits those blocks
    // across the grid's CTAs and across the warps inside a CTA, so this is where a slicing or an unpaired block
    // would show.  Every value must still be the shared tree's, bit for bit, and the same as another arm's.
    {
        const int nb = 4097;         // 17.5k tokens at ratio 4: 4374 complete blocks, so 723 sentinels
        const int64_t p0 = 17495;
        constexpr int kCmpRows = 16;   // a batch that takes the warp kernel, so the two arms can be compared
        const float sc = 1.f / std::sqrt((float) q4::kQsaDim);
        std::vector<float> qb((size_t) kCmpRows * q4::kQsaHeads * q4::kQsaDim);
        for (float& v : qb) v = rnd(-1.5f, 1.5f);
        std::vector<uint16_t> pool((size_t) nb * q4::kQsaDim);
        for (size_t i = 0; i < pool.size(); ++i) {
            uint16_t bits = (uint16_t) (rnd(0.f, 1.f) * 65535.f);
            bits = (uint16_t) ((bits & 0x8000u) | (((bits >> 11) % 30u) << 10) | (bits & 0x03FFu));
            pool[i] = bits;
        }
        float* d_qb = nullptr;
        uint16_t* d_poolb = nullptr;
        float* d_scoreb = nullptr;
        const size_t row_elems = (size_t) nb;
        if (cudaMalloc(&d_qb, qb.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_poolb, pool.size() * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&d_scoreb, (1 + kCmpRows) * row_elems * sizeof(float)) != cudaSuccess) {
            std::printf("qwen4_qsa_score_test: the decode-shape allocation failed\n");
            return 1;
        }
        cudaMemcpy(d_qb, qb.data(), qb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_poolb, pool.data(), pool.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemset(d_scoreb, 0, (1 + kCmpRows) * row_elems * sizeof(float));

        q4::qsa_score_f16(d_qb, d_poolb, d_scoreb, nb, 1, p0, nb, sc, nullptr);                 // the window kernel
        q4::qsa_score_f16(d_qb, d_poolb, d_scoreb + row_elems, nb, kCmpRows, p0, nb, sc, nullptr);  // the warp kernel
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("qwen4_qsa_score_test: the decode-shape score failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<float> sb((1 + kCmpRows) * row_elems);
        cudaMemcpy(sb.data(), d_scoreb, sb.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const int ncb = (int) ((p0 + 1) / q4::kQsaRatio);
        const std::vector<float> qrow(qb.begin(), qb.begin() + 4 * q4::kQsaDim);
        int value_bad_b = 0, pad_bad_b = 0, arm_bad = 0;
        for (int b = 0; b < nb; ++b) {
            if (b >= ncb) {
                if (!std::isinf(sb[(size_t) b]) || sb[(size_t) b] > 0.f) ++pad_bad_b;
            } else {
                const float want = host_score(qrow, pool, 0, b, sc);
                if (std::memcmp(&sb[(size_t) b], &want, sizeof(float)) != 0) ++value_bad_b;
            }
            if (std::memcmp(&sb[(size_t) b], &sb[row_elems + (size_t) b], sizeof(float)) != 0) ++arm_bad;
        }
        check(value_bad_b == 0, "one row over 4097 blocks: every score is the shared tree's, bit for bit");
        check(pad_bad_b == 0, "one row over 4097 blocks: every block past the row's complete count is -INFINITY");
        check(arm_bad == 0, "one row over 4097 blocks: the one-row kernel equals the warp kernel, bit for bit");
        cudaFree(d_qb);
        cudaFree(d_poolb);
        cudaFree(d_scoreb);
    }

    // The dispatch itself: a decode window must take the window kernel, a prompt batch the warp kernel.  This is
    // the arm the engine runs at 1-4 rows, so a revert to the split-row kernel fails here.
    check(q4::qsa_score_arm(1) == q4::kQsaScoreWarpBlocks, "one row takes the window kernel by default");
    check(q4::qsa_score_arm(4) == q4::kQsaScoreWarpBlocks, "four rows take the window kernel by default");
    check(q4::qsa_score_arm(9) == q4::kQsaScoreWarpRow, "nine rows take the warp kernel by default");

    cudaFree(d_q);
    cudaFree(d_pool);
    cudaFree(d_score);
    std::printf("qwen4_qsa_score_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
