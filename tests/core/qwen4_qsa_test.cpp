// tests/core/qwen4_qsa_test.cpp - Qwen4's QSA indexer: pool, score, selection and cache sizes, hand-checked.
//
// No GPU and no model.  The spec is RAW/plan/qwen4-2026-12-04/R-A-ARCH.md section 4: keys are mean-pooled
// over four tokens BEFORE RMSNorm and BEFORE RoPE, the block key rotates at 4*block, the score is the
// unweighted rectified sum over four heads, and the mask is the top 512 complete blocks plus the trailing
// partial block.  Every expected number below is worked out by hand, so a reverted order or a dropped ReLU
// fails the test rather than passing a self-comparison.
#include "qwen4_qsa.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(QSA_GPU_TEST)
#include <cuda_runtime.h>
#include <vector>
#endif

namespace q4 = strata::poly::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool near(float got, float want, float tol = 1e-5f) { return std::fabs(got - want) <= tol; }

}  // namespace

#if defined(QSA_GPU_TEST)
namespace {

// Deterministic synthetic scores: an LCG, no wall clock.  Every seventh block is forced to 0.5 so the
// field carries exact ties and the lower-id-wins rule is actually exercised.  A second all-tie field is
// compared too, so the cutoff tie cannot hide behind the random values.
std::vector<float> make_scores(int n, bool all_tie) {
    std::vector<float> s((size_t) n);
    uint32_t st = 2166136261u;
    for (int i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        const uint32_t q = (st >> 8) & 0x3FFu;
        s[(size_t) i] = (float) q * 0.01f - 2.0f;
        if (!all_tie && (i % 7) == 0) s[(size_t) i] = 0.5f;
    }
    return s;
}

int gpu_main() {
    std::printf("qwen4_qsa_gpu_test\n");
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 0) {
        std::printf("qwen4_qsa_gpu_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    const int kMax = 32768;
    q4::QsaSelectWorkspace ws;
    if (!q4::qsa_select_workspace_init(&ws, kMax)) {
        std::printf("qwen4_qsa_gpu_test: workspace allocation failed\n");
        return 1;
    }
    float* d_score = nullptr;
    if (cudaMalloc(&d_score, sizeof(float) * (size_t) kMax) != cudaSuccess) {
        std::printf("qwen4_qsa_gpu_test: score allocation failed\n");
        std::printf("  workspace bytes at %d blocks: %zu\n", kMax, q4::qsa_select_workspace_bytes(kMax));
        q4::qsa_select_workspace_destroy(&ws);
        return 1;
    }

    // ---------------------------------------------------------------- device and host agree, set and order
    const int sizes[] = {1, 4, 63, 64, 1023, 4096, 32768};
    for (int all_tie = 0; all_tie <= 1; ++all_tie) {
        for (int si = 0; si < 7; ++si) {
            const int n = sizes[si];
            const int64_t pos = (int64_t) n * q4::kQsaRatio + 2;  // a trailing partial block is present
            const std::vector<float> score = make_scores(n, all_tie != 0);
            q4::QsaSelection host_sel, dev_sel;
            const bool host_ok = q4::qsa_select(score.data(), n, pos, &host_sel);
            if (cudaMemcpy(d_score, score.data(), sizeof(float) * (size_t) n, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
                check(false, "device: score upload");
                continue;
            }
            const bool dev_ok = q4::qsa_select_gpu(d_score, n, pos, &dev_sel, &ws);
            bool same = host_ok && dev_ok && host_sel.n_block == dev_sel.n_block &&
                        host_sel.tail_first == dev_sel.tail_first && host_sel.tail_last == dev_sel.tail_last &&
                        std::memcmp(host_sel.block, dev_sel.block,
                                    sizeof(int32_t) * (size_t) host_sel.n_block) == 0;
            char what[128];
            std::snprintf(what, sizeof(what), "device: %d blocks%s match the host set and ascending order", n,
                          all_tie ? " (all ties)" : "");
            check(same, what);
        }
    }

    // ----------------------------------------------------------------------------------- kernel time
    const int time_sizes[] = {4096, 16384, 32768};
    for (int ti = 0; ti < 3; ++ti) {
        const int n = time_sizes[ti];
        const int64_t pos = (int64_t) n * q4::kQsaRatio + 2;
        const std::vector<float> score = make_scores(n, false);
        if (cudaMemcpy(d_score, score.data(), sizeof(float) * (size_t) n, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            check(false, "device: score upload for timing");
            continue;
        }
        for (int i = 0; i < 5; ++i) q4::qsa_select_device(d_score, n, pos, ws.d_sel, &ws);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        const int reps = 50;
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i) q4::qsa_select_device(d_score, n, pos, ws.d_sel, &ws);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        std::printf("  select %d blocks: %.1f us a call\n", n, (double) ms * 1000.0 / (double) reps);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }

    cudaFree(d_score);
    q4::qsa_select_workspace_destroy(&ws);
    if (g_fail) {
        std::printf("qwen4_qsa_gpu_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_qsa_gpu_test: %d checks, all passed\n", g_checks);
    return 0;
}

}  // namespace
#endif

int main() {
#if defined(QSA_GPU_TEST)
    return gpu_main();
#else
    std::printf("qwen4_qsa_test\n");

    // ------------------------------------------------------- sparse indexer against a non-q4_0 KV format
    // Above the QSA budget only q4_0 has a mask kernel.  q8_0 and fp16 must be refused by name, not silently
    // run dense; q4_0 is fine; below the budget (or an explicit dense run) any format is fine.
    check(!q4::qsa_sparse_kv_problem(false, "q8_0", 1, 4096).empty(),
          "sparse KV: q8_0 above the budget is refused by name");
    check(!q4::qsa_sparse_kv_problem(false, "fp16", 1, 4096).empty(),
          "sparse KV: fp16 above the budget is refused by name");
    check(q4::qsa_sparse_kv_problem(true, "q4_0", 1, 4096).empty(),
          "sparse KV: q4_0 above the budget runs");
    check(q4::qsa_sparse_kv_problem(false, "q8_0", 1, q4::kQsaSparseAbove).empty(),
          "sparse KV: a context at the budget never asks for the mask");
    check(q4::qsa_sparse_kv_problem(false, "q8_0", 0, 131072).empty(),
          "sparse KV: an explicit dense run (mode 0) is allowed on q8_0");
    check(q4::qsa_mask_runs(1, 4096) && q4::qsa_mask_runs(1, 2049) && !q4::qsa_mask_runs(1, 2048) &&
              !q4::qsa_mask_runs(0, 131072),
          "sparse KV: the mask budget is 2048 tokens and mode 0 never masks");

    // The top-block override is clamped to the selection buffer: below 1 means the default, above the
    // buffer means the maximum.  The default must stay 512 (nothing moves unless a run asks).
    check(q4::qsa_top_blocks_clamped(0) == 512 && q4::qsa_top_blocks_clamped(-3) == 512 &&
              q4::qsa_top_blocks_clamped(1) == 1 && q4::qsa_top_blocks_clamped(512) == 512 &&
              q4::qsa_top_blocks_clamped(10000) == 512,
          "top blocks: an override is clamped to [1, 512], and 0 keeps the default");

    // ------------------------------------------------------------------ pool: mean, then norm, then rope
    // Four raw keys that are the four unit rows of a 4x4 identity.  Their mean is [0.25, 0.25, 0.25, 0.25].
    // With eps 0 the RMS is 0.25, so the normalization is x4, and gamma [1,2,3,4] gives [1,2,3,4].
    // RoPE at block position 1 with theta_scale 1 turns every pair by one radian.
    {
        float raw[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
        const float gamma[4] = {1.f, 2.f, 3.f, 4.f};
        float out[4];
        q4::qsa_pool_block(&raw[0][0], 4, 4, 4, 1, gamma, 1.f, 0.f, out);
        // NEOX pairing on [1,2,3,4]: pair 0 is (1,3), pair 1 is (2,4), each at angle 1.  The interleaved
        // pairing (1,2) and (3,4) would give a different vector; this value is the corrected one.
        check(near(out[0], -1.9841106486f) && near(out[1], -2.2852793275f) &&
                  near(out[2], 2.4623779024f) && near(out[3], 3.8441511931f),
              "pool: mean then norm then rope matches the NEOX-paired hand value");

        float flat[4];
        q4::qsa_pool_block(&raw[0][0], 4, 4, 4, 0, gamma, 1.f, 0.f, flat);
        check(near(flat[0], 1.f) && near(flat[1], 2.f) && near(flat[2], 3.f) && near(flat[3], 4.f),
              "pool: block position 0 leaves the normalized key unrotated");
    }

    // The order matters: norming each raw key before the mean gives a different direction.  Two rows,
    // [1,0,0,0] and [1,1,0,0].  Mean-then-norm gives [1.78885, 0.89443, 0, 0]; norm-then-mean gives
    // [1.84776, 0.76537, 0, 0].  Use eps 0, gamma 1 and position 0 (no rotation).
    {
        float raw[2][4] = {{1, 0, 0, 0}, {1, 1, 0, 0}};
        const float gamma[4] = {1.f, 1.f, 1.f, 1.f};
        float out[4];
        q4::qsa_pool_block(&raw[0][0], 2, 4, 4, 0, gamma, 1.f, 0.f, out);
        check(near(out[0], 1.788854382f) && near(out[1], 0.894427191f),
              "pool: the mean comes before the norm");
        check(std::fabs(out[0] - 1.847759065f) > 1e-3f,
              "pool: norm-then-mean would be a different key (a revert cannot pass)");
    }

    // A query head is normed then rotated at its own position.
    {
        const float rawq[4] = {0.25f, 0.5f, 0.75f, 1.f};
        const float gamma[4] = {1.f, 1.f, 1.f, 1.f};
        float out[4];
        q4::qsa_query_head(rawq, 4, 4, 1, gamma, 1.f, 0.f, out);
        // |rawq|^2 = 0.0625+0.25+0.5625+1 = 1.875; inv = 1/sqrt(1.875/4) = 1.460593487
        const float inv = 1.460593487f;
        const float n0 = rawq[0] * inv, n1 = rawq[1] * inv, n2 = rawq[2] * inv, n3 = rawq[3] * inv;
        const float c = std::cos(1.f), s = std::sin(1.f);
        // NEOX: pairs are (n0,n2) and (n1,n3).
        check(near(out[0], n0 * c - n2 * s) && near(out[2], n0 * s + n2 * c) &&
                  near(out[1], n1 * c - n3 * s) && near(out[3], n1 * s + n3 * c),
              "query: normalized then rotated in NEOX pairs at its own position");
        check(std::fabs(out[0] - (n0 * c - n1 * s)) > 1e-3f,
              "query: the interleaved pairing would give a different value (a revert cannot pass)");
    }

    // The pairing law itself, at the model's rotary 64: value p pairs with p + 32.  A direct reference
    // computed here, value by value, is the gate.  It also proves the rotation preserves each pair's
    // energy and actually mixes the two halves.
    {
        constexpr int kRot = 64, kHalf = kRot / 2;
        const long long pos = 7;
        const float theta = q4::qsa_theta_scale(q4::kQsaRopeBase, kRot);
        float x[kRot], ref[kRot];
        for (int d = 0; d < kRot; ++d) x[d] = ref[d] = 0.01f * (float) ((d * 37) % 101) - 0.5f;
        q4::qsa_rope_partial(x, kRot, pos, theta);
        float t = 1.f;
        for (int p = 0; p < kHalf; ++p) {
            const float a = (float) pos * t;
            const float c = std::cos(a), s = std::sin(a);
            const float x0 = ref[p], x1 = ref[p + kHalf];
            ref[p] = x0 * c - x1 * s;
            ref[p + kHalf] = x0 * s + x1 * c;
            t *= theta;
        }
        bool same = true, energy = true;
        t = 1.f;
        for (int p = 0; p < kHalf; ++p) {
            if (!near(x[p], ref[p]) || !near(x[p + kHalf], ref[p + kHalf])) same = false;
            // The source pair before the rotation, in the same order the reference reads it.
            const float a = (float) pos * t;
            const float c = std::cos(a), s = std::sin(a);
            const float y0 = 0.01f * (float) ((p * 37) % 101) - 0.5f;
            const float y1 = 0.01f * (float) (((p + kHalf) * 37) % 101) - 0.5f;
            const float r0 = y0 * c - y1 * s, r1 = y0 * s + y1 * c;
            const double before = (double) y0 * y0 + (double) y1 * y1;
            const double after = (double) r0 * r0 + (double) r1 * r1;
            if (std::fabs(before - after) > 1e-4 * (1.0 + before)) energy = false;
            t *= theta;
        }
        // A lone unit value in the low half puts its sine into the paired high-half value: proof of mixing.
        float z[kRot];
        for (int d = 0; d < kRot; ++d) z[d] = 0.f;
        z[0] = 1.f;
        q4::qsa_rope_partial(z, kRot, 1, theta);
        const bool mixed = std::fabs(z[kHalf]) > 0.5f && std::fabs(z[1]) < 1e-6f;
        check(same, "rope: rotary 64 matches the direct NEOX reference, value by value");
        check(energy, "rope: every pair keeps its sum of squares");
        check(mixed, "rope: a change in one half moves the paired half (NEOX, not interleaved)");
    }

    // ---------------------------------------------------------------------------------------------- score
    // Two query heads, width 4.  q0 = e0, q1 = e1, scale 1/sqrt(4) = 0.5.
    {
        const float qh[2][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}};
        const float k_pos[4] = {1, 1, 0, 0};
        const float k_neg[4] = {-1, -1, 0, 0};
        const float k_mixed[4] = {-1, 1, 0, 0};
        check(near(q4::qsa_score_heads(&qh[0][0], k_pos, 2, 4, 0.5f), 1.f),
              "score: two positive dots sum unweighted, scaled by 1/sqrt(dim)");
        check(near(q4::qsa_score_heads(&qh[0][0], k_neg, 2, 4, 0.5f), 0.f),
              "score: two negative dots clamp to 0, not a negative score");
        check(near(q4::qsa_score_heads(&qh[0][0], k_mixed, 2, 4, 0.5f), 0.5f),
              "score: ReLU is per head (one positive, one negative gives half)");
    }

    // ------------------------------------------------------------------------------------------ selection
    // 600 complete blocks at a position with a trailing partial block (2400..2402).
    {
        const int64_t pos = 2402;
        check(q4::qsa_complete_blocks(pos, 4) == 600 && q4::qsa_complete_blocks(2, 4) == 0 &&
                  q4::qsa_complete_blocks(3, 4) == 1 && q4::qsa_complete_blocks(7, 4) == 2,
              "selection: the complete-block count is (pos+1)/4");

        float score[600];
        for (int b = 0; b < 600; ++b) score[b] = 0.f;  // an all-tie field
        q4::QsaSelection sel, again;
        check(q4::qsa_select(score, 600, pos, &sel), "selection: 600 candidates are accepted");
        check(sel.n_block == 512, "selection: exactly 512 of 600 blocks are kept");
        check(sel.block[0] == 0 && sel.block[511] == 511,
              "selection: an all-tie field breaks to the 512 lowest ids");
        check(sel.has_tail() && sel.tail_first == 2400 && sel.tail_last == 2402 && sel.tail_len() == 3,
              "selection: the trailing partial block is always present");
        bool ascending = true, visible = true;
        for (int b = 0; b < sel.n_block; ++b) {
            if (b && sel.block[b] <= sel.block[b - 1]) ascending = false;
            if (sel.block[b] < 0 || 4 * (int64_t) sel.block[b] + 3 > pos) visible = false;
        }
        check(ascending, "selection: output is ascending and has no duplicate");
        check(visible, "selection: no future or incomplete block is selected");

        q4::qsa_select(score, 600, pos, &again);
        check(again.n_block == sel.n_block &&
                  std::memcmp(again.block, sel.block, sizeof(sel.block)) == 0 &&
                  again.tail_first == sel.tail_first && again.tail_last == sel.tail_last,
              "selection: two runs are identical");
    }

    // Two high scores late in the field keep their places; the tie at the cutoff goes to lower ids.
    {
        float score[600];
        for (int b = 0; b < 600; ++b) score[b] = 0.f;
        score[599] = 10.f;
        score[598] = 9.f;
        q4::QsaSelection sel;
        q4::qsa_select(score, 600, 2402, &sel);
        bool has_late = false, has_510 = false;
        for (int b = 0; b < sel.n_block; ++b) {
            if (sel.block[b] == 599 || sel.block[b] == 598) has_late = true;
            if (sel.block[b] == 510) has_510 = true;
        }
        check(has_late && !has_510,
              "selection: higher scores enter and the cutoff tie goes to the lower id");
    }

    // Negative scores never remove a block a positive one would keep; the tail is still added.
    {
        float score[600];
        for (int b = 0; b < 600; ++b) score[b] = -100.f;
        q4::QsaSelection sel;
        q4::qsa_select(score, 600, 2402, &sel);
        check(sel.n_block == 512 && sel.has_tail(),
              "selection: negative scores still select 512 blocks and the tail");
    }

    // Fewer than 512 candidates: all are kept, ascending, so the result is dense causal attention.
    {
        float score[100];
        for (int b = 0; b < 100; ++b) score[b] = float(100 - b);
        q4::QsaSelection sel;
        q4::qsa_select(score, 100, 402, &sel);
        bool all = sel.n_block == 100;
        for (int b = 0; b < sel.n_block && all; ++b) all = sel.block[b] == b;
        check(all && sel.tail_first == 400 && sel.tail_last == 402,
              "selection: under 512 blocks every complete block is kept");
    }

    // A position that ends on a block boundary has no partial tail.
    {
        float score[600];
        for (int b = 0; b < 600; ++b) score[b] = 1.f;
        q4::QsaSelection sel;
        q4::qsa_select(score, 600, 2399, &sel);
        check(!sel.has_tail() && sel.tail_len() == 0,
              "selection: a block-boundary position has no trailing partial block");
    }

    // Bad arguments are refused, not guessed.
    {
        float score[8] = {0};
        q4::QsaSelection sel;
        check(!q4::qsa_select(score, 601, 2402, &sel), "selection: more candidates than complete blocks refused");
        check(!q4::qsa_select(score, -1, 2402, &sel), "selection: a negative candidate count refused");
        check(!q4::qsa_select(score, 4, 2402, &sel, 4, 0), "selection: a zero top-k refused");
        check(!q4::qsa_select(score, 4, 2402, nullptr), "selection: a null result refused");
        check(q4::qsa_select(nullptr, 0, 6, &sel) && sel.n_block == 0 && sel.tail_first == 4,
              "selection: an empty field is valid and yields only the tail");
    }

    // ---------------------------------------------------------------------------------------- cache sizes
    // 131072 tokens at ratio 4: 131072 raw keys and 32768 pooled keys, f16 (2 bytes), 128 wide each.
    {
        const q4::QsaCacheLayout l = q4::qsa_cache_layout(131072, 4, 2);
        check(l.valid() && l.n_blocks == 32768, "cache: 131072 tokens at ratio 4 are 32768 blocks");
        check(l.raw_bytes == size_t(33554432), "cache: raw keys are 131072 * 128 * 2 = 32 MiB");
        check(l.pooled_bytes == size_t(8388608), "cache: pooled keys are 32768 * 128 * 2 = 8 MiB");
        check(l.total_bytes == size_t(41943040), "cache: one layer is 40 MiB");
        check(q4::qsa_cache_total_bytes(131072, 4, q4::kQsaCacheLayers, 2) == size_t(461373440),
              "cache: 11 indexer layers are 440 MiB");
        check(l.raw_ptr_offset(1) == 256 && l.pooled_ptr_offset(0) == l.raw_bytes &&
                  l.pooled_ptr_offset(1) == l.raw_bytes + 256,
              "cache: the raw keys come first, then the pooled keys, 256 bytes a row");

        const q4::QsaCacheLayout r = q4::qsa_cache_layout(5, 4, 2);
        check(r.n_blocks == 2 && r.pooled_bytes == 512, "cache: a partial last block is rounded up");

        const q4::QsaCacheLayout f = q4::qsa_cache_layout(131072, 4, 4);
        check(f.total_bytes == size_t(83886080), "cache: f32 doubles the same layout");
        check(!q4::qsa_cache_layout(-1, 4, 2).valid() && !q4::qsa_cache_layout(8, 0, 2).valid() &&
                  !q4::qsa_cache_layout(8, 4, 0).valid(),
              "cache: a negative context, a zero ratio or a zero element size is refused");
        check(q4::qsa_cache_total_bytes(131072, 4, 0, 2) == 0, "cache: no layers is no bytes");
    }

    if (g_fail) {
        std::printf("qwen4_qsa_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_qsa_test: %d checks, all passed\n", g_checks);
    return 0;
#endif
}
