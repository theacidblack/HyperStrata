// tests/core/qwen4_replay_at_test.cu - Qwen4's launches read the position on the card (`at`) exactly as they
// read the host's own: the same bytes in, the same bytes out.
//
// A recorded launch is replayed at positions after the one it was captured at, so every launch that reads a
// position must read it from the device pointer Engine::at_ points at.  This test runs each of Qwen4's
// position-reading steps twice - once with the host position and no `at`, once with a bogus host position and
// `at` holding the real one - and requires the outputs to be bit-identical:
//
//   qsa_store_raw_f16, qsa_pool_f16, qsa_query_f16, qsa_score_f16, qsa_select_device_rows,
//   attend_mask_q4, attend_flash_q4 (where the card supports the tiled kernel).
//
// A stale host position would make the two runs differ, which is exactly the defect a replay would produce.
// Needs a card; skips (77) with a printed reason without one.
#include "attention/qwen4_attend_flash.hpp"
#include "attention/qwen4_attend_mask.hpp"
#include "attention/qwen4_qsa.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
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

uint32_t g_seed = 0x13572468u;
float rnd(float lo, float hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float) (g_seed >> 8) / 16777216.f;
}

uint16_t rnd_half() {
    // A finite half in a sane range: sign and mantissa random, exponent 8..13 (2^-7..2^-2, no inf, no NaN).
    // A wider exponent makes the tiled kernel's fp16 scores overflow, and an all-NaN output would let a real
    // position defect hide behind a byte-equality check.
    uint16_t bits = (uint16_t) (rnd(0.f, 1.f) * 65535.f);
    return (uint16_t) ((bits & 0x8000u) | ((((bits >> 11) % 6u) + 8u) << 10) | (bits & 0x03FFu));
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return d;
}

template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

/// The two positions the test uses: `here` and a wrong one the launch must ignore under `at`.
constexpr int64_t kPos = 1234;
constexpr int64_t kWrong = 7;

}  // namespace

int main() {
    std::printf("qwen4_replay_at_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("qwen4_replay_at_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    // {pos, turn(pos)}: the store kernels read at[0], the QSA ones at[0] too.
    long long h_at[2] = {(long long) kPos, (long long) kPos};
    long long* d_at = upload(std::vector<long long>(h_at, h_at + 2));
    if (d_at == nullptr) {
        std::printf("qwen4_replay_at_test: cannot allocate the position, skipped\n");
        return 77;
    }

    // ------------------------------------------------------------------ store_raw: the row it writes
    {
        const int rows = 1, dim = q4::kQsaDim;
        std::vector<float> raw((size_t) rows * dim);
        for (float& v : raw) v = rnd(-2.f, 2.f);
        float* d_raw = upload(raw);
        std::vector<uint16_t> h_cache((size_t) (kPos + rows + 8) * dim, (uint16_t) 0);
        uint16_t* d_cache = upload(h_cache);
        q4::qsa_store_raw_f16(d_raw, d_cache, kPos, rows, dim, nullptr, nullptr);
        const std::vector<uint16_t> want = download(d_cache, h_cache.size());
        q4::qsa_store_raw_f16(d_raw, d_cache, kWrong, rows, dim, nullptr, d_at);
        const std::vector<uint16_t> got = download(d_cache, h_cache.size());
        check(want == got, "qsa_store_raw_f16 stores at the card's position");
        cudaFree(d_raw);
        cudaFree(d_cache);
    }

    // ------------------------------------------------------------------ pool: the blocks it completes
    {
        const int rows = 4;
        const int64_t raw_rows = kPos + rows + 8;
        const int64_t pooled_blocks = (kPos + rows) / q4::kQsaRatio + 8;
        const size_t raw_halves = (size_t) raw_rows * q4::kQsaDim;
        const size_t total_halves = raw_halves + (size_t) pooled_blocks * q4::kQsaDim;
        std::vector<uint16_t> h_cache(total_halves);
        for (auto& v : h_cache) v = rnd_half();
        const size_t raw_bytes = raw_halves * sizeof(uint16_t);
        uint16_t* d_cache = upload(h_cache);
        std::vector<float> gamma(q4::kQsaDim);
        for (float& v : gamma) v = rnd(0.5f, 1.5f);
        float* d_gamma = upload(gamma);
        const float theta = q4::qsa_theta_scale(q4::kQsaRopeBase, q4::kQsaRotary);
        // The blocks a call of `rows` tokens from kPos completes.
        const int64_t b0 = kPos / q4::kQsaRatio, b1 = (kPos + rows) / q4::kQsaRatio;
        q4::qsa_pool_f16(d_cache, raw_bytes, q4::kQsaRatio, q4::kQsaRotary, d_gamma, theta, b0, (int) (b1 - b0),
                         1e-6f, nullptr, nullptr, 0);
        const std::vector<uint16_t> want = download(d_cache, total_halves);
        q4::qsa_pool_f16(d_cache, raw_bytes, q4::kQsaRatio, q4::kQsaRotary, d_gamma, theta, kWrong / 4, 9, 1e-6f,
                         nullptr, d_at, rows);
        const std::vector<uint16_t> got = download(d_cache, total_halves);
        check(want == got, "qsa_pool_f16 pools the blocks the card's position completes");
        cudaFree(d_cache);
        cudaFree(d_gamma);
    }

    // ------------------------------------------------------------------ query: the rope it applies
    {
        const int rows = 3;
        std::vector<float> raw((size_t) rows * q4::kQsaHeads * q4::kQsaDim);
        for (float& v : raw) v = rnd(-1.5f, 1.5f);
        std::vector<float> gamma(q4::kQsaDim);
        for (float& v : gamma) v = rnd(0.5f, 1.5f);
        float* d_raw = upload(raw);
        float* d_gamma = upload(gamma);
        float* d_out = nullptr;
        cudaMalloc(&d_out, raw.size() * sizeof(float));
        const float theta = q4::qsa_theta_scale(q4::kQsaRopeBase, q4::kQsaRotary);
        q4::qsa_query_f16(d_raw, d_gamma, kPos, rows, theta, 1e-6f, d_out, nullptr, nullptr);
        const std::vector<float> want = download(d_out, raw.size());
        q4::qsa_query_f16(d_raw, d_gamma, kWrong, rows, theta, 1e-6f, d_out, nullptr, d_at);
        const std::vector<float> got = download(d_out, raw.size());
        check(want == got, "qsa_query_f16 turns by the card's position");
        cudaFree(d_raw);
        cudaFree(d_gamma);
        cudaFree(d_out);
    }

    // ------------------------------------------------------------------ score: the window it covers
    {
        const int rows = 2, n_blocks = 400, stride = 512;
        std::vector<float> q((size_t) rows * q4::kQsaHeads * q4::kQsaDim);
        for (float& v : q) v = rnd(-1.5f, 1.5f);
        std::vector<uint16_t> pooled((size_t) stride * q4::kQsaDim);
        for (auto& v : pooled) v = rnd_half();
        float* d_q = upload(q);
        uint16_t* d_pool = upload(pooled);
        float* d_score = nullptr;
        cudaMalloc(&d_score, (size_t) rows * stride * sizeof(float));
        const float scale = 1.f / std::sqrt((float) q4::kQsaDim);
        q4::qsa_score_f16(d_q, d_pool, d_score, stride, rows, kPos, n_blocks, scale, nullptr, nullptr);
        const std::vector<float> want = download(d_score, (size_t) rows * stride);
        q4::qsa_score_f16(d_q, d_pool, d_score, stride, rows, kWrong, n_blocks, scale, nullptr, d_at);
        const std::vector<float> got = download(d_score, (size_t) rows * stride);
        check(want == got, "qsa_score_f16 bounds every row by the card's position");
        cudaFree(d_q);
        cudaFree(d_pool);
        cudaFree(d_score);
    }

    // ------------------------------------------------------------------ selection: the set and the tail
    {
        const int rows = 2, stride = 512;
        std::vector<float> h_score((size_t) rows * stride);
        for (float& v : h_score) v = rnd(0.f, 4.f);
        // Past the row's complete count: the -INFINITY the score kernel writes there.
        for (int r = 0; r < rows; ++r)
            for (int b = (kPos + r + 1) / 4; b < stride; ++b) h_score[(size_t) r * stride + b] = -INFINITY;
        float* d_score = upload(h_score);
        q4::QsaSelectWorkspace ws;
        const bool ws_ok = q4::qsa_select_workspace_init(&ws, stride);
        std::vector<q4::QsaSelection> want, got;
        if (ws_ok) {
            q4::QsaSelection* d_sel = nullptr;
            cudaMalloc(&d_sel, (size_t) rows * sizeof(q4::QsaSelection));
            const bool ok1 = q4::qsa_select_device_rows(d_score, stride, rows, kPos, d_sel, &ws, q4::kQsaRatio,
                                                        q4::kQsaTopBlocks, nullptr, nullptr);
            want = download(d_sel, rows);
            const bool ok2 = q4::qsa_select_device_rows(d_score, stride, rows, kWrong, d_sel, &ws, q4::kQsaRatio,
                                                        q4::kQsaTopBlocks, nullptr, d_at);
            got = download(d_sel, rows);
            check(ok1 && ok2, "qsa_select_device_rows ran both arms");
            cudaFree(d_sel);
        }
        check(ws_ok, "the selector workspace was allocated");
        bool same = ws_ok && want.size() == got.size();
        for (size_t i = 0; same && i < want.size(); ++i) same = std::memcmp(&want[i], &got[i], sizeof(want[i])) == 0;
        check(same, "qsa_select_device_rows selects the same blocks and tail from the card's position");
        q4::qsa_select_workspace_destroy(&ws);
        cudaFree(d_score);
    }

    // ------------------------------------------------------------------ the sparse mask and flash kernels
    {
        const int rows = 2, n_head = 16, n_kv = 2, dim = 256;
        const int width = n_kv * dim;
        std::vector<float> q((size_t) rows * n_head * dim);
        for (float& v : q) v = rnd(-1.5f, 1.5f);
        const int cache_rows = (int) kPos + 8;
        std::vector<uint8_t> quants((size_t) cache_rows * (width / 2));
        std::vector<uint16_t> scales((size_t) cache_rows * (width / 32));
        for (auto& v : quants) v = (uint8_t) (rnd(0.f, 1.f) * 255.f);
        for (auto& v : scales) v = rnd_half();
        float* d_q = upload(q);
        uint8_t* d_q4 = upload(quants);
        uint16_t* d_s = upload(scales);
        float* d_out = nullptr;
        cudaMalloc(&d_out, q.size() * sizeof(float));

        // Ascending complete-block ids, then the tail of each row's own trailing block, as idx_run writes them.
        const int stride = q4::kQsaTopBlocks;
        std::vector<int32_t> h_sel((size_t) rows * stride, -1);
        std::vector<int32_t> h_tail((size_t) rows * 2);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < 6; ++i) h_sel[(size_t) r * stride + i] = i;
            const int64_t here = kPos + r;
            h_tail[(size_t) r * 2] = (int32_t) ((here + 1) / 4 * 4);
            h_tail[(size_t) r * 2 + 1] = (int32_t) here;
        }
        int32_t* d_sel = upload(h_sel);
        int32_t* d_tail = upload(h_tail);
        const float scale = 1.f / std::sqrt((float) dim);

        q4::attend_mask_q4(d_q, d_q4, d_s, d_q4, d_s, kPos, rows, dim, n_head, n_kv, scale, d_sel, stride, d_tail,
                           d_out, nullptr, nullptr);
        const std::vector<float> want_mask = download(d_out, q.size());
        q4::attend_mask_q4(d_q, d_q4, d_s, d_q4, d_s, kWrong, rows, dim, n_head, n_kv, scale, d_sel, stride, d_tail,
                           d_out, nullptr, d_at);
        const std::vector<float> got_mask = download(d_out, q.size());
        // Bitwise, not `==`: the random block scales can be NaN halves, and NaN == NaN is false, so an equality
        // test reports a failure when the two calls are in fact identical.  The law here is byte equality.
        const auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        check(same_bits(want_mask, got_mask), "attend_mask_q4 walks to the card's position");

        if (q4::attend_flash_q4_supported(dim, n_head, n_kv)) {
            q4::attend_flash_q4(d_q, d_q4, d_s, d_q4, d_s, kPos, rows, dim, n_head, n_kv, scale, d_sel, stride,
                                d_tail, d_out, nullptr, nullptr);
            const std::vector<float> want_flash = download(d_out, q.size());
            q4::attend_flash_q4(d_q, d_q4, d_s, d_q4, d_s, kWrong, rows, dim, n_head, n_kv, scale, d_sel, stride,
                                d_tail, d_out, nullptr, d_at);
            const std::vector<float> got_flash = download(d_out, q.size());
            float worst = 0.f;
            size_t ndiff = 0;
            for (size_t i = 0; i < want_flash.size(); ++i) {
                const float d = std::fabs(want_flash[i] - got_flash[i]);
                if (d > worst) worst = d;
                if (want_flash[i] != got_flash[i]) ++ndiff;
            }
            if (!same_bits(want_flash, got_flash))
                std::printf("  attend_flash_q4 at-arm: %zu of %zu differ, worst %.3e; at[0]=%lld\n", ndiff,
                            want_flash.size(), (double) worst, (long long) h_at[0]);
            check(same_bits(want_flash, got_flash), "attend_flash_q4 walks to the card's position");
        } else {
            std::printf("  attend_flash_q4: not supported by this card, arm skipped\n");
        }
        cudaFree(d_q);
        cudaFree(d_q4);
        cudaFree(d_s);
        cudaFree(d_sel);
        cudaFree(d_tail);
        cudaFree(d_out);
    }

    cudaFree(d_at);
    if (g_fail != 0) {
        std::printf("qwen4_replay_at_test: %d of %d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_replay_at_test: %d checks, all passed\n", g_checks);
    return 0;
}
