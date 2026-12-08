// tests/core/qwen4_qsa_packed_test.cpp - the packed indexer cache end to end: raw store, pool, score.
//
// The QSA indexer cache is q4_0 by default and can be q8_0 or f16 (--idx-kv / HYPER_QWEN4_IDX_KV).  A packed
// key is qsa_key_bytes() wide: the quant plane first, then the dim/32 half scales, and a q4_0 key packs
// element j and element j + 16 into byte j (the KV cache's order).  Three kernels carry that layout - the raw
// store, the pool (dequantise the block's four raw keys, mean, RMSNorm, RoPE, requantise) and the score
// (dequantise one value at a time) - and they must agree with each other, with the f16 path and with the host
// rule.
//
// Two positions are distinct here and must stay distinct: the raw keys are tokens 0..n_tokens-1, so the store
// runs at position 0, while the queries sit at pos0 and every row's complete-block count is
// nc = (pos0 + row + 1) / ratio.  Storing at pos0 would leave tokens 0..pos0-1 out of the raw array; scoring at
// 0 would make nc 0 and the kernel would write nothing but the -INFINITY sentinel, which then reads as an
// infinite relative error instead of a failure.
//
// A wrong byte layout, a wrong scale index, a swapped nibble, a pool that skips a block, a pooled array read
// from the wrong offset or a recorded (graph) launch that stores at the capture position instead of the
// replay's all leave fluent looking output, so the defect hides.  The owner reported exactly that: q4_0 and
// q8_0 "break the model" while f16 worked.  This test drives the real kernels on a fixed seed and pins:
//
//   1. The f16 arm equals the host rule (qsa_pool_block over the raw keys, then the rule's 128-leaf rectified
//      head sum) within f16 storage rounding.  That is the reference the packed arms are judged against.
//   2. q8_0 and q4_0 write every complete block and score it within the format's quantisation band of f16.
//   3. The top blocks a row selects overlap f16's heavily: a scrambled key scrambles them, and the selection
//      is the indexer's whole output.
//   4. Every block past a row's complete count is -INFINITY in every format - the sentinel the selector and
//      the mask depend on.
//   5. For every format, the recorded arm (`at`, a device position) stores, pools and scores the same bytes as
//      the host-position arm, so a replay reads the position it runs for.
//
// Every error figure is normalised by the row's peak score, not by a single block's value: a block whose dots
// are all <= 0 scores exactly 0, and a relative error against 0 is noise, not a signal.
//
// The pool runs one block a call with first_block > 0, which is the shape a decode step takes and the shape
// the 2026-12-06 packed-pool bug broke (it compared the block against the count instead of first_block +
// count, so every packed pool after the first chunk was skipped and the score read garbage).
//
// Needs a card (hardware test); skips with 77 and a printed reason without one.
#include "attention/qwen4_qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

uint32_t g_seed = 0x5eed1234u;
float rnd(float lo, float hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float) (g_seed >> 8) / 16777216.f;
}

/// The rule's score for one (row, block), in the order the kernels reproduce: 128 products into 128 leaves,
/// then steps 64, 32, ..., 1, one ReLU a head, the heads summed in head order, then the scale.  kbar is the
/// rule's own pooled key (qsa_pool_block), so this is the value a format with exact storage would give.
float host_score(const std::vector<float>& q, const float* kbar, int row, float scale) {
    float acc = 0.f;
    float sh[q4::kQsaDim];
    for (int h = 0; h < q4::kQsaHeads; ++h) {
        const float* qh = q.data() + ((size_t) row * q4::kQsaHeads + (size_t) h) * (size_t) q4::kQsaDim;
        for (int d = 0; d < q4::kQsaDim; ++d) sh[d] = qh[d] * kbar[d];
        for (int step = q4::kQsaDim / 2; step > 0; step >>= 1)
            for (int i = 0; i < step; ++i) sh[i] += sh[i + step];
        if (sh[0] > 0.f) acc += sh[0];
    }
    return acc * scale;
}

const char* fmt_name(q4::QsaCacheFmt f) {
    return f == q4::QsaCacheFmt::kF16 ? "f16" : (f == q4::QsaCacheFmt::kQ8_0 ? "q8_0" : "q4_0");
}

/// The house call: store the raw keys at `store_pos`, pool each block in its own call (the decode step's
/// launch shape), then score `rows` rows starting at `score_pos0` with the call's own stride.
void run_arm(const float* d_raw, const float* d_q, uint8_t* d_cache, size_t raw_bytes, float* d_score,
             const float* d_gamma, q4::QsaCacheFmt fmt, int n_tokens, int n_blocks, int rows,
             int64_t store_pos, int64_t score_pos0, float theta, float scale) {
    q4::qsa_store_raw_fmt(d_raw, d_cache, store_pos, n_tokens, q4::kQsaDim, fmt, nullptr, nullptr);
    // One block a call with first_block > 0: the shape the 2026-12-06 packed-pool bug broke.
    for (int b = 0; b < n_blocks; ++b)
        q4::qsa_pool_fmt(d_cache, raw_bytes, q4::kQsaRatio, q4::kQsaRotary, d_gamma, theta, b, 1, 1e-6f, nullptr,
                         nullptr, q4::kQsaRatio, fmt);
    q4::qsa_score_fmt(d_q, d_cache + raw_bytes, d_score, n_blocks, rows, score_pos0, n_blocks, scale, nullptr,
                      nullptr, fmt);
}

}  // namespace

int main() {
    std::printf("qwen4_qsa_packed_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("qwen4_qsa_packed_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    const int n_tokens = 256;                       // 64 complete blocks at ratio 4
    const int n_blocks = n_tokens / q4::kQsaRatio;
    const int rows = 2;
    const int64_t pos0 = 200;                       // (pos0+1)/4 is 50, so blocks 50..63 are the padding
    const float scale = 1.f / std::sqrt((float) q4::kQsaDim);
    const float theta = q4::qsa_theta_scale(q4::kQsaRopeBase, q4::kQsaRotary);

    // The position must leave both real blocks and padding, or the padding check and the -INFINITY rule are
    // never exercised.  A score at position 0 selects no block at all, which once made this whole test vacuous.
    {
        const int nc0 = (int) ((pos0 + 1) / q4::kQsaRatio);
        char line[128];
        std::snprintf(line, sizeof line, "the position scores %d blocks and leaves %d as padding", nc0,
                      n_blocks - nc0);
        check(nc0 > 0 && nc0 < n_blocks, line);
    }

    // A fixed input: the raw 128-wide keys the projection would produce, the folded key norm, and the raw
    // queries.  No model file: the arithmetic is the whole subject.
    std::vector<float> raw((size_t) n_tokens * q4::kQsaDim);
    for (float& v : raw) v = rnd(-1.5f, 1.5f);
    std::vector<float> gamma((size_t) q4::kQsaDim);
    for (float& v : gamma) v = rnd(0.5f, 1.5f);
    std::vector<float> qraw((size_t) rows * q4::kQsaHeads * q4::kQsaDim);
    for (float& v : qraw) v = rnd(-1.5f, 1.5f);

    float* d_gamma = nullptr;
    float* d_qraw = nullptr;
    float* d_q = nullptr;
    if (cudaMalloc(&d_gamma, gamma.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_qraw, qraw.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_q, qraw.size() * sizeof(float)) != cudaSuccess) {
        std::printf("qwen4_qsa_packed_test: device allocation failed\n");
        return 1;
    }
    cudaMemcpy(d_gamma, gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qraw, qraw.data(), qraw.size() * sizeof(float), cudaMemcpyHostToDevice);
    // The query is float in every format, so it is turned once by the real kernel and read back.  The reference
    // the scores are judged against then carries no query-kernel error.
    q4::qsa_query_f16(d_qraw, d_gamma, pos0, rows, theta, 1e-6f, d_q, nullptr, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("qwen4_qsa_packed_test: the query kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<float> q(qraw.size());
    cudaMemcpy(q.data(), d_q, q.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // The host reference: block b's pooled key is the mean of raw rows 4b..4b+3, normed and rotated at 4b (the
    // rule's qsa_pool_block), then each (row, block) score.
    std::vector<float> kbar((size_t) n_blocks * q4::kQsaDim);
    for (int b = 0; b < n_blocks; ++b)
        q4::qsa_pool_block(raw.data() + (size_t) b * q4::kQsaRatio * q4::kQsaDim, q4::kQsaRatio, q4::kQsaDim,
                           q4::kQsaRotary, (long long) b * q4::kQsaRatio, gamma.data(), theta, 1e-6f,
                           kbar.data() + (size_t) b * q4::kQsaDim);
    std::vector<float> want((size_t) rows * (size_t) n_blocks);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < n_blocks; ++b)
            want[(size_t) r * n_blocks + b] = host_score(q, kbar.data() + (size_t) b * q4::kQsaDim, r, scale);

    float* d_raw = nullptr;
    if (cudaMalloc(&d_raw, raw.size() * sizeof(float)) != cudaSuccess) {
        std::printf("qwen4_qsa_packed_test: device allocation failed\n");
        return 1;
    }
    cudaMemcpy(d_raw, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice);

    static q4::QsaCacheFmt const kFmts[3] = {q4::QsaCacheFmt::kF16, q4::QsaCacheFmt::kQ8_0,
                                             q4::QsaCacheFmt::kQ4_0};
    std::vector<float> got[3];

    for (int a = 0; a < 3; ++a) {
        const q4::QsaCacheFmt fmt = kFmts[a];
        const q4::QsaCacheLayout lay = q4::qsa_cache_layout_fmt(n_tokens, q4::kQsaRatio, fmt);
        if (!lay.valid()) {
            std::printf("qwen4_qsa_packed_test: %s layout is not valid\n", fmt_name(fmt));
            return 1;
        }
        // A cache filled with a fixed pattern, not zeros: a pool call that never ran then reads as a wrong key
        // instead of a legitimately empty one, so a skipped block can never pass.
        std::vector<uint8_t> fill(lay.total_bytes, 0x3C);
        uint8_t* d_cache = nullptr;
        float* d_score = nullptr;
        if (cudaMalloc(&d_cache, lay.total_bytes) != cudaSuccess ||
            cudaMalloc(&d_score, (size_t) rows * (size_t) n_blocks * sizeof(float)) != cudaSuccess) {
            std::printf("qwen4_qsa_packed_test: device allocation failed\n");
            return 1;
        }
        cudaMemcpy(d_cache, fill.data(), fill.size(), cudaMemcpyHostToDevice);
        run_arm(d_raw, d_q, d_cache, lay.raw_bytes, d_score, d_gamma, fmt, n_tokens, n_blocks, rows, 0, pos0,
                theta, scale);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::printf("qwen4_qsa_packed_test: the %s store/pool/score failed: %s\n", fmt_name(fmt),
                        cudaGetErrorString(e));
            cudaFree(d_cache);
            cudaFree(d_score);
            return 1;
        }
        got[a].resize((size_t) rows * (size_t) n_blocks);
        cudaMemcpy(got[a].data(), d_score, got[a].size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_cache);
        cudaFree(d_score);
    }

    // ---- 1. Every arm wrote every complete block, and the padding is the sentinel.
    for (int a = 0; a < 3; ++a) {
        const char* name = fmt_name(kFmts[a]);
        int finite_bad = 0, pad_bad = 0, complete = 0;
        for (int r = 0; r < rows; ++r) {
            const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
            for (int b = 0; b < n_blocks; ++b) {
                const float g = got[a][(size_t) r * n_blocks + b];
                if (b < nc) {
                    ++complete;
                    if (!std::isfinite(g)) ++finite_bad;
                } else if (!std::isinf(g) || g > 0.f) {
                    ++pad_bad;
                }
            }
        }
        char line[160];
        std::snprintf(line, sizeof line, "%s: all %d complete-block scores are finite", name, complete);
        check(finite_bad == 0 && complete > 0, line);
        std::snprintf(line, sizeof line, "%s: every block past the row's complete count is -INFINITY", name);
        check(pad_bad == 0, line);
    }

    // The row's peak score is the scale every error below is measured against: a block whose four dots are all
    // <= 0 scores exactly 0, and a relative error against 0 says nothing.
    double peak[8] = {};
    for (int r = 0; r < rows; ++r) {
        const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
        for (int b = 0; b < nc; ++b) {
            const double v = std::fabs((double) got[0][(size_t) r * n_blocks + b]);
            if (v > peak[r]) peak[r] = v;
        }
    }

    // ---- 2. f16 is the rule (within f16 storage rounding).
    {
        double worst = 0.0;
        for (int r = 0; r < rows; ++r) {
            const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
            const double den = peak[r] > 0.0 ? peak[r] : 1.0;
            for (int b = 0; b < nc; ++b) {
                const double d = std::fabs((double) got[0][(size_t) r * n_blocks + b] -
                                           (double) want[(size_t) r * n_blocks + b]) / den;
                if (d > worst) worst = d;
            }
        }
        std::printf("      f16 worst error against the host rule: %.3e of the row's peak score\n", worst);
        check(worst < 1e-2, "f16: every complete-block score is the host rule, within f16 rounding");
    }

    // ---- 3/4. The packed arms against f16, as a fraction of the row's peak score, plus the top-block overlap.
    {
        const double mean_band[3] = {0.0, 0.06, 0.20};
        const double max_band[3] = {0.0, 0.30, 0.80};
        const double overlap_band[3] = {1.0, 0.90, 0.70};
        const int k_top = 8;
        for (int a = 1; a < 3; ++a) {
            const char* name = fmt_name(kFmts[a]);
            double sum = 0.0, worst = 0.0;
            int n = 0;
            for (int r = 0; r < rows; ++r) {
                const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
                const double den = peak[r] > 0.0 ? peak[r] : 1.0;
                for (int b = 0; b < nc; ++b) {
                    const double d = std::fabs((double) got[a][(size_t) r * n_blocks + b] -
                                               (double) got[0][(size_t) r * n_blocks + b]) / den;
                    sum += d;
                    if (d > worst) worst = d;
                    ++n;
                }
            }
            const double mean = n > 0 ? sum / n : 1e9;
            std::printf("      %s vs f16: mean error %.4f, worst %.3f of the row's peak score\n", name, mean,
                        worst);

            int overlap = 0, total = 0;
            for (int r = 0; r < rows; ++r) {
                const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
                const int k = nc < k_top ? nc : k_top;
                const float* sa = got[a].data() + (size_t) r * n_blocks;
                const float* sf = got[0].data() + (size_t) r * n_blocks;
                std::vector<int> ia((size_t) nc), ib((size_t) nc);
                for (int i = 0; i < nc; ++i) ia[(size_t) i] = ib[(size_t) i] = i;
                // Higher score first, the lower block id winning a tie: the selector's own total order.
                std::stable_sort(ia.begin(), ia.end(), [sa](int x, int y) {
                    return sa[x] != sa[y] ? sa[x] > sa[y] : x < y;
                });
                std::stable_sort(ib.begin(), ib.end(), [sf](int x, int y) {
                    return sf[x] != sf[y] ? sf[x] > sf[y] : x < y;
                });
                for (int i = 0; i < k; ++i)
                    for (int j = 0; j < k; ++j)
                        if (ia[(size_t) i] == ib[(size_t) j]) {
                            ++overlap;
                            break;
                        }
                total += k;
            }
            const double ov = total > 0 ? (double) overlap / (double) total : 0.0;
            std::printf("      %s vs f16: top-%d block overlap %.1f%%\n", name, k_top, 100.0 * ov);

            char line[176];
            std::snprintf(line, sizeof line, "%s: every complete-block score is within the format's band of f16",
                          name);
            check(mean <= mean_band[a] && worst <= max_band[a], line);
            std::snprintf(line, sizeof line, "%s: the top-%d blocks it selects overlap f16's", name, k_top);
            check(ov >= overlap_band[a], line);
        }
    }

    // ---- 5. The recorded arm: the same bytes from a device position as from the host's.
    {
        long long* d_at = nullptr;
        if (cudaMalloc(&d_at, sizeof(long long)) != cudaSuccess) {
            std::printf("qwen4_qsa_packed_test: the position allocation failed\n");
            return 1;
        }
        for (int a = 0; a < 3; ++a) {
            const q4::QsaCacheFmt fmt = kFmts[a];
            const q4::QsaCacheLayout lay = q4::qsa_cache_layout_fmt(n_tokens, q4::kQsaRatio, fmt);
            uint8_t* d_a = nullptr;
            uint8_t* d_b = nullptr;
            float* d_sa = nullptr;
            float* d_sb = nullptr;
            const size_t score_bytes = (size_t) rows * (size_t) n_blocks * sizeof(float);
            if (cudaMalloc(&d_a, lay.total_bytes) != cudaSuccess || cudaMalloc(&d_b, lay.total_bytes) != cudaSuccess ||
                cudaMalloc(&d_sa, score_bytes) != cudaSuccess || cudaMalloc(&d_sb, score_bytes) != cudaSuccess) {
                std::printf("qwen4_qsa_packed_test: device allocation failed\n");
                return 1;
            }
            // Arm A: host positions everywhere.  Arm B: the real position only on the card, a wrong host one.
            run_arm(d_raw, d_q, d_a, lay.raw_bytes, d_sa, d_gamma, fmt, n_tokens, n_blocks, rows, 0, pos0, theta,
                    scale);
            std::vector<float> sa((size_t) rows * (size_t) n_blocks);
            cudaDeviceSynchronize();
            cudaMemcpy(sa.data(), d_sa, score_bytes, cudaMemcpyDeviceToHost);

            std::vector<uint8_t> empty(lay.total_bytes, 0x3C);
            cudaMemcpy(d_b, empty.data(), empty.size(), cudaMemcpyHostToDevice);
            const long long store_pos = 0;
            cudaMemcpy(d_at, &store_pos, sizeof store_pos, cudaMemcpyHostToDevice);
            q4::qsa_store_raw_fmt(d_raw, d_b, 12345, n_tokens, q4::kQsaDim, fmt, nullptr, d_at);
            // The pool reads at[0] once a block: block b completes at token 4b + 3.
            for (int b = 0; b < n_blocks; ++b) {
                const long long at_b = (long long) b * q4::kQsaRatio + (q4::kQsaRatio - 1);
                cudaMemcpy(d_at, &at_b, sizeof at_b, cudaMemcpyHostToDevice);
                q4::qsa_pool_fmt(d_b, lay.raw_bytes, q4::kQsaRatio, q4::kQsaRotary, d_gamma, theta, 0, 1, 1e-6f,
                                 nullptr, d_at, 1, fmt);
            }
            // The score reads at[0] for every row's count, exactly as the query position pos0 does.
            const long long at_pos = pos0;
            cudaMemcpy(d_at, &at_pos, sizeof at_pos, cudaMemcpyHostToDevice);
            q4::qsa_score_fmt(d_q, d_b + lay.raw_bytes, d_sb, n_blocks, rows, 9999, n_blocks, scale, nullptr, d_at,
                              fmt);
            const cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                std::printf("qwen4_qsa_packed_test: the %s recorded arm failed: %s\n", fmt_name(fmt),
                            cudaGetErrorString(e));
                return 1;
            }
            std::vector<float> sb((size_t) rows * (size_t) n_blocks);
            cudaMemcpy(sb.data(), d_sb, score_bytes, cudaMemcpyDeviceToHost);
            std::vector<uint8_t> ba(lay.total_bytes), bb(lay.total_bytes);
            cudaMemcpy(ba.data(), d_a, ba.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(bb.data(), d_b, bb.size(), cudaMemcpyDeviceToHost);

            char line[176];
            std::snprintf(line, sizeof line, "%s: the recorded raw store writes the host arm's bytes", fmt_name(fmt));
            check(std::memcmp(ba.data(), bb.data(), lay.raw_bytes) == 0, line);
            std::snprintf(line, sizeof line, "%s: the recorded pool writes the host arm's pooled bytes",
                          fmt_name(fmt));
            check(std::memcmp(ba.data() + lay.raw_bytes, bb.data() + lay.raw_bytes, lay.pooled_bytes) == 0, line);
            std::snprintf(line, sizeof line, "%s: the recorded score equals the host arm bit for bit",
                          fmt_name(fmt));
            check(std::memcmp(sa.data(), sb.data(), score_bytes) == 0, line);
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_sa);
            cudaFree(d_sb);
        }
        cudaFree(d_at);
    }

    cudaFree(d_raw);
    cudaFree(d_gamma);
    cudaFree(d_qraw);
    cudaFree(d_q);
    std::printf("qwen4_qsa_packed_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
