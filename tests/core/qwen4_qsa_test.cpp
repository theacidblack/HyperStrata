// tests/core/qwen4_qsa_test.cpp - Qwen4's QSA indexer: pool, score, selection and cache sizes, hand-checked.
//
// No GPU and no model.  The spec is RAW/plan/qwen4-2026-12-04/R-A-ARCH.md section 4: keys are mean-pooled
// over four tokens BEFORE RMSNorm and BEFORE RoPE, the block key rotates at 4*block, the score is the
// unweighted rectified sum over four heads, and the mask is the top 512 complete blocks plus the trailing
// partial block.  Every expected number below is worked out by hand, so a reverted order or a dropped ReLU
// fails the test rather than passing a self-comparison.
#include "attention/qwen4_qsa.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

#if defined(QSA_GPU_TEST)
#include <cuda_runtime.h>
#include <vector>

#include "attention/qwen4_attend_mask.hpp"
#endif

namespace q4 = hyper::qwen4;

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

// Deterministic values for the window test: the query rows, the f16 pooled keys and the small attention
// cache.  No wall clock.
uint32_t g_win_seed = 0x51ed270bu;
float rnd(float lo, float hi) {
    g_win_seed = g_win_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float) (g_win_seed >> 8) / 16777216.f;
}

// The visible positions of one row, taken from the one rule the mask kernel walks (qwen4_attend_mask.hpp),
// so "the mask" here is the mask the card would read.
std::vector<int64_t> visible_positions(const std::vector<int32_t>& sel, int stride, int64_t here, int64_t tf,
                                       int64_t tl) {
    hyper::qwen4::AttendMaskWalk walk;
    walk.init(sel.data(), stride, here, tf, tl);
    std::vector<int64_t> out;
    for (int64_t p; walk.next(p);) out.push_back(p);
    return out;
}

// A masked attention output for one row over its visible positions, in double.  The selection, not the
// arithmetic, is what the window test compares, so two identical masks must give the same value.
void masked_attention(const float* q, const std::vector<float>& k, const std::vector<float>& v,
                      const std::vector<int64_t>& vis, int dim, float* out) {
    std::vector<double> w(vis.size(), 0.0);
    double mx = -1e300;
    for (size_t i = 0; i < vis.size(); ++i) {
        const float* kr = k.data() + (size_t) vis[i] * (size_t) dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) dot += (double) q[d] * (double) kr[d];
        w[i] = dot;
        if (dot > mx) mx = dot;
    }
    std::vector<double> acc((size_t) dim, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < vis.size(); ++i) {
        const double e = std::exp(w[i] - mx);
        sum += e;
        const float* vr = v.data() + (size_t) vis[i] * (size_t) dim;
        for (int d = 0; d < dim; ++d) acc[(size_t) d] += e * (double) vr[d];
    }
    for (int d = 0; d < dim; ++d) out[d] = (float) (acc[(size_t) d] / sum);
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

    // ---------------------------------- the decode window and prompt groups: 1..128 rows at once
    // Above 2048 tokens, where the sparse mask really runs, one group-sized call is set against the per-row
    // path: one qsa_score_f16 launch and one qsa_select_device_rows launch for the group against one launch
    // a row.  The scores must be bit-identical, the selected ids and tails identical, the mask (the visible
    // positions the mask kernel walks) identical, and a masked attention output from each mask within 1e-5.
    // The window keeps the per-row top-k, and a tie at the cutoff still goes to the lower block id.
    {
        // 1..8 decode windows and the larger prompt groups (32, 128): the key-stationary default must agree with
        // the old per-row path on every one, so a swapped accumulation order cannot pass.
        constexpr int kWinRows = 128;
        constexpr int kDim = 4;
        const int64_t pos0 = 2400;   // 600+ complete blocks a row: above kQsaSparseAbove (2048 tokens)
        const int nblk = (int) ((pos0 + kWinRows + 1) / q4::kQsaRatio);   // the widest window's block count
        const int windows[] = {1, 2, 4, 8, 32, 128};
        const int n_windows = (int) (sizeof(windows) / sizeof(windows[0]));
        const float scale = 1.f / std::sqrt((float) q4::kQsaDim);
        const size_t win_scores = (size_t) kWinRows * (size_t) nblk;

        std::vector<float> q((size_t) kWinRows * q4::kQsaHeads * q4::kQsaDim);
        for (float& x : q) x = rnd(-1.5f, 1.5f);
        std::vector<uint16_t> pooled((size_t) nblk * q4::kQsaDim);
        for (size_t i = 0; i < pooled.size(); ++i) {
            const uint16_t bits = (uint16_t) (rnd(0.f, 1.f) * 65535.f);
            pooled[i] = (uint16_t) ((bits & 0x8000u) | (((bits >> 11) % 30u) << 10) | (bits & 0x03FFu));
        }

        float* d_q = nullptr;
        uint16_t* d_pool = nullptr;
        float* d_win = nullptr;
        float* d_one = nullptr;
        q4::QsaSelection* d_bat = nullptr;
        q4::QsaSelection* d_per = nullptr;
        const bool alloc_ok =
            cudaMalloc(&d_q, q.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_pool, pooled.size() * sizeof(uint16_t)) == cudaSuccess &&
            cudaMalloc(&d_win, win_scores * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_one, (size_t) nblk * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_bat, sizeof(q4::QsaSelection) * kWinRows) == cudaSuccess &&
            cudaMalloc(&d_per, sizeof(q4::QsaSelection) * kWinRows) == cudaSuccess;
        check(alloc_ok, "window: device buffers allocated");
        if (alloc_ok) {
            cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pool, pooled.data(), pooled.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

            std::vector<float> kb((size_t) (pos0 + kWinRows) * kDim), vb((size_t) (pos0 + kWinRows) * kDim);
            for (float& x : kb) x = rnd(-1.f, 1.f);
            for (float& x : vb) x = rnd(-1.f, 1.f);
            char what[176];

            for (int wi = 0; wi < n_windows; ++wi) {
                const int rows = windows[wi];
                // One field, so across the window only each row's complete-block count differs.
                const std::vector<float> field = make_scores(nblk, false);
                std::vector<float> all(win_scores, -1e30f);
                for (int r = 0; r < rows; ++r)
                    for (int b = 0; b < nblk; ++b) all[(size_t) r * nblk + b] = field[(size_t) b];
                cudaMemcpy(d_win, all.data(), (size_t) rows * nblk * sizeof(float), cudaMemcpyHostToDevice);

                // The window's scores in one launch, then the same rows one launch each.
                q4::qsa_score_f16(d_q, d_pool, d_win, nblk, rows, pos0, nblk, scale, nullptr);
                std::vector<float> batched((size_t) rows * nblk);
                cudaMemcpy(batched.data(), d_win, (size_t) rows * nblk * sizeof(float), cudaMemcpyDeviceToHost);
                bool score_same = cudaDeviceSynchronize() == cudaSuccess;
                for (int r = 0; r < rows && score_same; ++r) {
                    q4::qsa_score_f16(d_q + (size_t) r * q4::kQsaHeads * q4::kQsaDim, d_pool, d_one, nblk, 1,
                                      pos0 + r, nblk, scale, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<float> one((size_t) nblk);
                    cudaMemcpy(one.data(), d_one, (size_t) nblk * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int b = 0; b < nblk && score_same; ++b)
                        score_same = std::memcmp(&one[(size_t) b], &batched[(size_t) r * nblk + (size_t) b],
                                                 sizeof(float)) == 0;
                }
                std::snprintf(what, sizeof(what), "window: %d rows at %lld score bit for bit as one launch a row",
                              rows, (long long) pos0);
                check(score_same, what);

                // The window's selection in one launch, then one launch a row.
                cudaMemset(d_bat, 0xFF, sizeof(q4::QsaSelection) * (size_t) rows);  // -1 block padding
                const bool bat_ok = q4::qsa_select_device_rows(d_win, nblk, rows, pos0, d_bat, &ws,
                                                              q4::kQsaRatio, q4::kQsaTopBlocks, nullptr);
                for (int r = 0; r < rows; ++r) {
                    cudaMemset(d_per + r, 0xFF, sizeof(q4::QsaSelection));
                    const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
                    q4::qsa_select_device(d_win + (size_t) r * nblk, nc, pos0 + r, d_per + r, &ws,
                                          q4::kQsaRatio, q4::kQsaTopBlocks, nullptr);
                }
                std::vector<q4::QsaSelection> bat((size_t) rows), per((size_t) rows);
                cudaMemcpy(bat.data(), d_bat, sizeof(q4::QsaSelection) * (size_t) rows, cudaMemcpyDeviceToHost);
                cudaMemcpy(per.data(), d_per, sizeof(q4::QsaSelection) * (size_t) rows, cudaMemcpyDeviceToHost);
                bool ids = bat_ok;
                for (int r = 0; r < rows && ids; ++r) {
                    if (bat[(size_t) r].n_block != per[(size_t) r].n_block ||
                        bat[(size_t) r].tail_first != per[(size_t) r].tail_first ||
                        bat[(size_t) r].tail_last != per[(size_t) r].tail_last)
                        ids = false;
                    for (int i = 0; i < per[(size_t) r].n_block && ids; ++i)
                        ids = bat[(size_t) r].block[i] == per[(size_t) r].block[i];
                }
                std::snprintf(what, sizeof(what),
                              "window: %d rows at %lld select the same ids and tails as one launch a row", rows,
                              (long long) pos0);
                check(ids, what);

                // The mask and the attention output it produces, row by row, from each selection.
                bool mask_same = true, out_same = true;
                for (int r = 0; r < rows && mask_same; ++r) {
                    const int64_t here = pos0 + r;
                    auto vis_of = [&](const q4::QsaSelection& s) {
                        std::vector<int32_t> sel((size_t) q4::kQsaTopBlocks, -1);
                        for (int i = 0; i < s.n_block; ++i) sel[(size_t) i] = s.block[i];
                        return visible_positions(sel, q4::kQsaTopBlocks, here, s.tail_first, s.tail_last);
                    };
                    const std::vector<int64_t> va = vis_of(bat[(size_t) r]), vp = vis_of(per[(size_t) r]);
                    if (va != vp) {
                        mask_same = false;
                        break;
                    }
                    const float* qr = q.data() + (size_t) r * q4::kQsaHeads * q4::kQsaDim;
                    float oa[kDim], op[kDim];
                    masked_attention(qr, kb, vb, va, kDim, oa);
                    masked_attention(qr, kb, vb, vp, kDim, op);
                    for (int d = 0; d < kDim; ++d)
                        if (!(std::fabs(oa[d] - op[d]) <= 1e-5f * (1.f + std::fabs(oa[d])))) out_same = false;
                }
                std::snprintf(what, sizeof(what), "window: %d rows at %lld walk the same mask as one launch a row",
                              rows, (long long) pos0);
                check(mask_same, what);
                std::snprintf(what, sizeof(what),
                              "window: %d rows at %lld give the same attention output within 1e-5", rows,
                              (long long) pos0);
                check(out_same, what);
            }

            // The cutoff tie: on an all-tie field every row keeps blocks 0..511, the lower ids, in both paths.
            {
                std::vector<float> all(win_scores, 0.f);
                cudaMemcpy(d_win, all.data(), win_scores * sizeof(float), cudaMemcpyHostToDevice);
                // The field is the input to the selection; a score launch here would overwrite the zeros with
                // real scores and the law would never see a tie.
                cudaMemset(d_bat, 0xFF, sizeof(q4::QsaSelection) * kWinRows);
                const bool bat_ok = q4::qsa_select_device_rows(d_win, nblk, kWinRows, pos0, d_bat, &ws,
                                                              q4::kQsaRatio, q4::kQsaTopBlocks, nullptr);
                for (int r = 0; r < kWinRows; ++r) {
                    cudaMemset(d_per + r, 0xFF, sizeof(q4::QsaSelection));
                    const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
                    q4::qsa_select_device(d_win + (size_t) r * nblk, nc, pos0 + r, d_per + r, &ws,
                                          q4::kQsaRatio, q4::kQsaTopBlocks, nullptr);
                }
                std::vector<q4::QsaSelection> bat((size_t) kWinRows), per((size_t) kWinRows);
                cudaMemcpy(bat.data(), d_bat, sizeof(q4::QsaSelection) * kWinRows, cudaMemcpyDeviceToHost);
                cudaMemcpy(per.data(), d_per, sizeof(q4::QsaSelection) * kWinRows, cudaMemcpyDeviceToHost);
                bool tie = bat_ok;
                for (int r = 0; r < kWinRows && tie; ++r) {
                    if (bat[(size_t) r].n_block != q4::kQsaTopBlocks) tie = false;
                    for (int i = 0; i < bat[(size_t) r].n_block && tie; ++i)
                        tie = bat[(size_t) r].block[i] == i && per[(size_t) r].block[i] == i;
                }
                check(tie, "window: an all-tie field keeps the 512 lowest ids for every row");
            }
        }
        cudaFree(d_q);
        cudaFree(d_pool);
        cudaFree(d_win);
        cudaFree(d_one);
        cudaFree(d_bat);
        cudaFree(d_per);
    }

    // ---------------------------------- the long-context decode window: the cooperative packed selector
    // Above the cooperative floor (kQsaSelCoopMin, 8192 blocks) the packed selector splits each row's blocks
    // across the grid instead of giving the row one CTA.  It must write exactly the ids and tails of one
    // qsa_select_device launch a row, the path it replaces, and a short context must keep the row kernel.
    {
        const int long_pos = 4 * 9000 - 2;   // ~9000 complete blocks: above the cooperative floor
        const int nblk = 9000;
        const std::vector<float> field = make_scores(nblk, false);
        for (const int rows : {1, 3}) {
            float* d_score = nullptr;
            int32_t* d_ids = nullptr;
            int32_t* d_tail = nullptr;
            q4::QsaSelection* d_ref = nullptr;
            const bool ok = cudaMalloc(&d_score, (size_t) rows * nblk * sizeof(float)) == cudaSuccess &&
                            cudaMalloc(&d_ids, (size_t) rows * q4::kQsaTopBlocks * sizeof(int32_t)) == cudaSuccess &&
                            cudaMalloc(&d_tail, (size_t) rows * 2 * sizeof(int32_t)) == cudaSuccess &&
                            cudaMalloc(&d_ref, sizeof(q4::QsaSelection) * (size_t) rows) == cudaSuccess;
            check(ok, "long window: buffers allocated");
            if (ok) {
                std::vector<float> all((size_t) rows * nblk, 0.f);
                for (int r = 0; r < rows; ++r)
                    for (int b = 0; b < nblk; ++b) all[(size_t) r * nblk + b] = field[(size_t) b];
                cudaMemcpy(d_score, all.data(), all.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemset(d_ids, 0xFF, (size_t) rows * q4::kQsaTopBlocks * sizeof(int32_t));
                cudaMemset(d_ref, 0xFF, sizeof(q4::QsaSelection) * (size_t) rows);
                const bool packed_ok = q4::qsa_select_device_rows_packed(
                    d_score, nblk, rows, long_pos, d_ids, q4::kQsaTopBlocks, d_tail, &ws, q4::kQsaRatio,
                    q4::kQsaTopBlocks, nullptr);
                for (int r = 0; r < rows; ++r) {
                    const int nc = (int) ((long_pos + r + 1) / q4::kQsaRatio);
                    q4::qsa_select_device(d_score + (size_t) r * nblk, nc, long_pos + r, d_ref + r, &ws,
                                          q4::kQsaRatio, q4::kQsaTopBlocks, nullptr);
                }
                std::vector<int32_t> ids((size_t) rows * q4::kQsaTopBlocks), tails((size_t) rows * 2);
                std::vector<q4::QsaSelection> ref((size_t) rows);
                cudaMemcpy(ids.data(), d_ids, (size_t) rows * q4::kQsaTopBlocks * sizeof(int32_t),
                           cudaMemcpyDeviceToHost);
                cudaMemcpy(tails.data(), d_tail, (size_t) rows * 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(ref.data(), d_ref, sizeof(q4::QsaSelection) * (size_t) rows, cudaMemcpyDeviceToHost);
                bool same = packed_ok && cudaDeviceSynchronize() == cudaSuccess;
                for (int r = 0; r < rows && same; ++r) {
                    const q4::QsaSelection& want = ref[(size_t) r];
                    if (tails[(size_t) 2 * r] != want.tail_first || tails[(size_t) 2 * r + 1] != want.tail_last)
                        same = false;
                    for (int i = 0; i < q4::kQsaTopBlocks && same; ++i)
                        same = ids[(size_t) r * q4::kQsaTopBlocks + i] ==
                               (i < want.n_block ? want.block[i] : -1);
                }
                char what[160];
                std::snprintf(what, sizeof(what),
                              "long window: %d rows at %d blocks select the cooperative packing's ids and tails",
                              rows, nblk);
                check(same, what);
                cudaFree(d_score);
                cudaFree(d_ids);
                cudaFree(d_tail);
                cudaFree(d_ref);
            }
        }
        // The decision itself: a long window takes the cooperative split; a short one and a recorded launch do not.
        check(q4::qsa_decode_coop_select(1, 9000, true), "a one-row window above the floor takes the cooperative split");
        check(q4::qsa_decode_coop_select(3, 9000, true), "a three-row window above the floor takes it");
        check(!q4::qsa_decode_coop_select(3, 4000, true), "a short context keeps the one-CTA-a-row kernel");
        check(!q4::qsa_decode_coop_select(3, 9000, false), "a card without cooperative launch keeps the row kernel");
        check(!q4::qsa_decode_coop_select(9, 9000, true), "a prompt group keeps the row kernel");
    }

    // ------------------------------- the recorded decode select: the capture-safe two-pass grid
    // A recorded (graph-captured) decode used to fall back to the one-CTA-a-row selector, because the grid-wide
    // cooperative launch is not capturable in the normal way: a captured graph gives no grid-wide residency
    // guarantee, so the barrier that launch needs is illegal.  The two-pass arm splits the same 32768 blocks
    // across the grid with two plain launches.  It must reproduce the one-CTA selector (today's recorded arm)
    // bit for bit, and a graph that captures the two-pass launch must produce the eager path's selection.
    {
        const int nblk = 32768;
        const int64_t pos = (int64_t) nblk * q4::kQsaRatio + 2;   // 32768 complete blocks plus a trailing partial one
        const std::vector<float> field = make_scores(nblk, false);
        float* d_sc = nullptr;
        int32_t* d_ids_a = nullptr;
        int32_t* d_ids_e = nullptr;
        int32_t* d_ids_c = nullptr;
        int32_t* d_tail_a = nullptr;
        int32_t* d_tail_e = nullptr;
        int32_t* d_tail_c = nullptr;
        q4::QsaSelection* d_ref = nullptr;
        long long* d_pos = nullptr;
        const bool ok = cudaMalloc(&d_sc, (size_t) nblk * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&d_ids_a, (size_t) q4::kQsaTopBlocks * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&d_ids_e, (size_t) q4::kQsaTopBlocks * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&d_ids_c, (size_t) q4::kQsaTopBlocks * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&d_tail_a, 2 * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&d_tail_e, 2 * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&d_tail_c, 2 * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&d_ref, sizeof(q4::QsaSelection)) == cudaSuccess &&
                        cudaMalloc(&d_pos, sizeof(long long)) == cudaSuccess;
        check(ok, "capture: 32768-block buffers allocated");
        if (ok) {
            cudaMemcpy(d_sc, field.data(), (size_t) nblk * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice);

            // The reference is the recorded one-CTA selector: qsa_select_device with a card position never takes the
            // cooperative grid, so it is the kernel a captured graph runs today.
            cudaMemset(d_ref, 0xFF, sizeof(q4::QsaSelection));
            q4::qsa_select_device(d_sc, nblk, pos, d_ref, &ws, q4::kQsaRatio, q4::kQsaTopBlocks, nullptr, d_pos);
            cudaMemset(d_ids_a, 0x5A, (size_t) q4::kQsaTopBlocks * sizeof(int32_t));
            cudaMemset(d_tail_a, 0x5A, 2 * sizeof(int32_t));
            const bool two_ok = q4::qsa_select_device_rows_packed(d_sc, nblk, 1, -1, d_ids_a, q4::kQsaTopBlocks,
                                                                  d_tail_a, &ws, q4::kQsaRatio, q4::kQsaTopBlocks,
                                                                  nullptr, d_pos);
            check(two_ok, "capture: the recorded two-pass selection runs");
            std::vector<int32_t> ids_a((size_t) q4::kQsaTopBlocks), tail_a(2);
            q4::QsaSelection ref;
            cudaMemcpy(ids_a.data(), d_ids_a, (size_t) q4::kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(tail_a.data(), d_tail_a, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&ref, d_ref, sizeof(q4::QsaSelection), cudaMemcpyDeviceToHost);
            bool same_1cta = cudaDeviceSynchronize() == cudaSuccess && ref.n_block == q4::kQsaTopBlocks;
            for (int i = 0; i < q4::kQsaTopBlocks && same_1cta; ++i)
                same_1cta = ids_a[(size_t) i] == ref.block[i];
            same_1cta = same_1cta && tail_a[0] == (int32_t) ref.tail_first &&
                        tail_a[1] == (int32_t) ref.tail_last;
            check(same_1cta, "capture: 32768 blocks select the one-CTA selector's ids and tail bit for bit");

            // The eager path (at null) takes the cooperative grid.  The captured path (at set) takes the two-pass
            // grid.  Run the same input twice, once captured, and the two selections must agree.
            cudaMemset(d_ids_e, 0x5A, (size_t) q4::kQsaTopBlocks * sizeof(int32_t));
            cudaMemset(d_tail_e, 0x5A, 2 * sizeof(int32_t));
            const bool eager_ok = q4::qsa_select_device_rows_packed(
                d_sc, nblk, 1, pos, d_ids_e, q4::kQsaTopBlocks, d_tail_e, &ws, q4::kQsaRatio, q4::kQsaTopBlocks,
                nullptr, nullptr);
            cudaDeviceSynchronize();   // the eager arm finishes before the capture starts on its own stream
            cudaStream_t cap = nullptr;
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            bool cap_ok = eager_ok && cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking) == cudaSuccess;
            if (cap_ok) {
                cap_ok = cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                if (cap_ok)
                    cap_ok = q4::qsa_select_device_rows_packed(
                        d_sc, nblk, 1, -1, d_ids_c, q4::kQsaTopBlocks, d_tail_c, &ws, q4::kQsaRatio,
                        q4::kQsaTopBlocks, cap, d_pos);
                if (cap_ok) cap_ok = cudaStreamEndCapture(cap, &g) == cudaSuccess && g != nullptr;
                if (cap_ok) cap_ok = cudaGraphInstantiateWithFlags(&ex, g, 0) == cudaSuccess;
                if (g) cudaGraphDestroy(g);
                if (cap_ok) cap_ok = cudaGraphLaunch(ex, cap) == cudaSuccess;
                if (cap_ok) cap_ok = cudaStreamSynchronize(cap) == cudaSuccess;
                if (ex) cudaGraphExecDestroy(ex);
                cudaStreamDestroy(cap);
            }
            check(cap_ok, "capture: the two-pass selection is capturable and replays");
            std::vector<int32_t> ids_e((size_t) q4::kQsaTopBlocks), ids_c((size_t) q4::kQsaTopBlocks), tail_e(2),
                tail_c(2);
            cudaMemcpy(ids_e.data(), d_ids_e, (size_t) q4::kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(ids_c.data(), d_ids_c, (size_t) q4::kQsaTopBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(tail_e.data(), d_tail_e, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(tail_c.data(), d_tail_c, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
            const bool same_cap = cap_ok && ids_e == ids_c && tail_e == tail_c;
            check(same_cap, "capture: the captured selection equals the eager selection on the same scores");

            cudaFree(d_sc);
            cudaFree(d_ids_a);
            cudaFree(d_ids_e);
            cudaFree(d_ids_c);
            cudaFree(d_tail_a);
            cudaFree(d_tail_e);
            cudaFree(d_tail_c);
            cudaFree(d_ref);
            cudaFree(d_pos);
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

    // ------------------------------------------------------- sparse indexer and the KV format
    // Every KV format has a mask kernel now (q4_0, q8_0 and fp16), so the selection is not gated on the
    // format; it is gated on the mode and on the indexer pool existing.
    check(q4::qsa_mask_runs(1, 4096) && q4::qsa_mask_runs(1, 2049) && !q4::qsa_mask_runs(1, 2048) &&
              !q4::qsa_mask_runs(0, 131072),
          "sparse KV: the mask budget is 2048 tokens and mode 0 never masks");

    // ------------------------------------------------------- block 40 selects like a trunk QSA layer
    // The MTP drafter is a QSA layer: above the budget a draft selects the indexer's top blocks, as the reference
    // layer was trained.  HYPER_QWEN4_MTP_QSA=0 keeps it dense over the whole prefix.  The trunk is never the
    // control's subject, so a run with the control must select exactly as a run without it in every trunk layer.
    {
        const long long above = q4::kQsaSparseAbove + 4096, at = q4::kQsaSparseAbove;
        check(q4::qsa_selection_runs(false, above, 1, true, true), "select: a trunk row above the budget selects");
        check(!q4::qsa_selection_runs(false, at, 1, true, true), "select: a trunk row at the budget stays dense");
        check(q4::qsa_selection_runs(true, above, 1, true, true),
              "select: block 40 selects like the trunk by default");
        check(q4::qsa_selection_runs(false, above, 1, true, true) ==
                  q4::qsa_selection_runs(true, above, 1, true, true),
              "select: block 40 and a trunk layer agree above the budget (the drafter's reference rule)");
        check(!q4::qsa_selection_runs(true, above, 1, true, false),
              "select: HYPER_QWEN4_MTP_QSA=0 keeps block 40 dense over the whole prefix");
        check(q4::qsa_selection_runs(false, above, 1, true, false),
              "select: the control changes no trunk layer");
        check(!q4::qsa_selection_runs(true, at, 1, true, true), "select: block 40 stays dense at the budget too");
        check(q4::qsa_selection_runs(true, at, 2, true, true), "select: mode 2 forces block 40 at any length");
        check(!q4::qsa_selection_runs(false, above, 0, true, true), "select: mode 0 is a dense run");
        check(!q4::qsa_selection_runs(false, above, 1, false, true), "select: no indexer pool, no selection");
        check(q4::mtp_qsa_enabled(), "select: the drafter's indexer is on by default");
    }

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

    // ------------------------------------------------- the eager call's own block bound, one stride for both sites
    // An eager prompt call sizes its score stride to the blocks its own positions finish.  room() doubles only
    // when pos + n passes a power of two, so a call ending just past one would score up to 1.33x the blocks it
    // can complete.  The recorded path keeps room()'s count: its grid was baked for the whole band.
    {
        // The two arms are one function's result, so the score kernel and the selector can never take two
        // strides.  A 16k band is 4096 blocks; the call that ends at 12290 can complete only 3072.
        static_assert(q4::qsa_score_stride(false, 12289, 1, 16384, 4) == 3072,
                      "an eager call's stride is its own complete-block count");
        static_assert(q4::qsa_score_stride(true, 12289, 1, 16384, 4) == 4096,
                      "a recorded call keeps room()'s block count");
        check(q4::qsa_call_blocks(0, 16384, 4) == 4096, "call: a 16384-token call from 0 is 4096 complete blocks");
        check(q4::qsa_call_blocks(12289, 1, 4) == 3072,
              "call: a call ending at 12290 is 3072 complete blocks");
        // The band's count is room()'s: 16384 tokens, 4096 blocks.  3072 / 4096 is the 0.75 of the worst band,
        // i.e. 1.33x the work the call can use.  Over a 16k read the bands average nearer 1.30x.
        check(q4::qsa_call_blocks(12289, 1, 4) < 16384 / 4,
              "call: a band inside 16384 tokens is narrower than room()'s count");
        check(q4::qsa_score_stride(true, 12289, 1, 16384, 4) * 3 ==
                  4 * q4::qsa_call_blocks(12289, 1, 4),
              "call: the recorded stride is the band's, 4/3 of the eager stride at this point");
        bool bounded = true;
        for (int64_t r = 0; r < 1024; ++r)
            if (q4::qsa_complete_blocks(12289 + r, 4) > q4::qsa_call_blocks(12289, 1024, 4)) bounded = false;
        check(bounded, "call: every row of a call completes at most the call's block count");
    }

    // The narrower field selects the same blocks and the same tail.  Blocks past a row's complete count are
    // -INFINITY, so they rank below every real score and 512 real blocks always beat them; the tail comes from
    // the position, never from the field's length.
    {
        const int64_t pos = 12289;
        const int nc = (int) q4::qsa_call_blocks(0, pos + 1, 4);   // 3072: the eager stride at this row
        static float narrow[3072];
        static float wide[4096];
        for (int b = 0; b < 4096; ++b) {
            const float v = (b == 10) ? 9.f : ((b % 7 == 0) ? 0.5f : 0.01f * (float) (b % 13));
            wide[b] = b < nc ? v : -INFINITY;   // what the score kernel writes past the row's count
            if (b < nc) narrow[b] = v;
        }
        q4::QsaSelection nsel, wsel;
        check(q4::qsa_select(narrow, nc, pos, &nsel), "call: the eager field selects");
        check(q4::qsa_select(wide, nc, pos, &wsel), "call: the recorded field's prefix selects");
        check(nsel.n_block == q4::kQsaTopBlocks && wsel.n_block == nsel.n_block &&
                  std::memcmp(nsel.block, wsel.block, sizeof(nsel.block)) == 0 &&
                  nsel.tail_first == wsel.tail_first && nsel.tail_last == wsel.tail_last,
              "call: the narrower field keeps the same 512 ids and the same tail");
        check(nsel.tail_first == 12288 && nsel.tail_last == pos,
              "call: the trailing partial block is unchanged by the narrower stride");
        bool no_sentinel = true;
        for (int b = 0; b < nsel.n_block; ++b)
            if (nsel.block[b] < 0 || nsel.block[b] >= nc) no_sentinel = false;
        check(no_sentinel, "call: no block past the call's own count is ever selected");

    }

#if defined(HYPER_SOURCE_DIR)
    // Both call sites read the one stride qsa_score_stride() returns.  The old bug was two strides: a narrow
    // score kernel and a room()-wide selector, so every row but the first was read from the wrong place.  A
    // revert to that split fails here.
    {
        // The indexer call moved to model/attend.cpp when model/qwen4.cpp was split; the stride and every
        // blocks_room use live there now.
        std::ifstream in(HYPER_SOURCE_DIR "/src/hyper/arch/qwen4/model/attend.cpp", std::ios::binary);
        const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(!src.empty(), "stride: model/attend.cpp is readable");
        check(src.find("qwen4::qsa_score_stride(recording_,") != std::string::npos,
              "stride: the one block stride comes from qsa_score_stride()");
        check(src.find("room(n) / (int64_t) qwen4::kQsaRatio") == std::string::npos,
              "stride: no second, room()-only stride is computed for the call");
        size_t uses = 0;
        for (size_t at = src.find("blocks_room"); at != std::string::npos; at = src.find("blocks_room", at + 1))
            ++uses;
        // The declaration, the score group's sizing, the host mirror, the score kernel's stride and bound, and
        // the selector's stride: one variable, read everywhere.
        check(uses >= 8, "stride: the score kernel and the selector both read blocks_room");
    }
#endif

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

    // ---------------------------------------------------- the selectable indexer storage (q4_0 default)
    // q4_0 packs a 128-wide key into 64 quant bytes and four half scales: 72 bytes, 3.5x less than f16.
    // q8_0 is 128 codes and the same four scales: 136 bytes.
    {
        check(q4::qsa_key_bytes(128, q4::QsaCacheFmt::kQ4_0) == 72, "fmt: a q4_0 key is 64 + 8 bytes");
        check(q4::qsa_key_bytes(128, q4::QsaCacheFmt::kQ8_0) == 136, "fmt: a q8_0 key is 128 + 8 bytes");
        check(q4::qsa_key_bytes(128, q4::QsaCacheFmt::kF16) == 256, "fmt: an f16 key is 256 bytes");
        check(q4::qsa_key_bytes(100, q4::QsaCacheFmt::kQ4_0) == 0, "fmt: a width that is not 32-aligned is refused");
        check(q4::kQsaCacheDefault == q4::QsaCacheFmt::kQ4_0, "fmt: q4_0 is the indexer's default");

        const q4::QsaCacheLayout q4l = q4::qsa_cache_layout_fmt(131072, 4, q4::QsaCacheFmt::kQ4_0);
        const q4::QsaCacheLayout q8l = q4::qsa_cache_layout_fmt(131072, 4, q4::QsaCacheFmt::kQ8_0);
        const q4::QsaCacheLayout f16l = q4::qsa_cache_layout_fmt(131072, 4, q4::QsaCacheFmt::kF16);
        check(q4l.valid() && q4l.key_bytes == 72 && q4l.n_blocks == 32768, "fmt: q4_0 keeps the same block count");
        check(q4l.raw_bytes == size_t(9437184) && q4l.pooled_bytes == size_t(2359296),
              "fmt: q4_0 is 9 MiB of raw keys and 2.25 MiB pooled");
        check(q4l.total_bytes == size_t(11796480), "fmt: one q4_0 layer is 11.25 MiB against f16's 40");
        check(q8l.total_bytes == size_t(22282240), "fmt: one q8_0 layer is 21.25 MiB");
        check(f16l.total_bytes == size_t(41943040), "fmt: the f16 layout is unchanged");
        check(q4l.raw_ptr_offset(1) == 72 && q4l.pooled_ptr_offset(0) == q4l.raw_bytes &&
                  q4l.pooled_ptr_offset(1) == q4l.raw_bytes + 72,
              "fmt: the packed raw keys come first, then the packed pooled keys, 72 bytes a row");
        check(!q4::qsa_cache_layout_fmt(-1, 4, q4::QsaCacheFmt::kQ4_0).valid(),
              "fmt: a negative context is refused");
    }

    // ------------------------------------------------------- the indexer cache's saved basis
    // The rotation arm changes what a stored raw or pooled key means, so a saved conversation records the basis
    // its run was in and a resume in another basis must not read it.  A file with no field is basis 0, the basis
    // before the arm existed; the session header honours exactly this rule (cache/conversations.hpp).
    {
        check(q4::kQsaBasisPlain == 0 && q4::kQsaBasisRotated == 1,
              "basis: unrotated is 0 and rotated is 1");
        check(q4::qsa_basis_of(false) == q4::kQsaBasisPlain && q4::qsa_basis_of(true) == q4::kQsaBasisRotated,
              "basis: a run writes the basis its arm is in");
        check(std::string(q4::qsa_basis_name(q4::kQsaBasisPlain)) !=
                  std::string(q4::qsa_basis_name(q4::kQsaBasisRotated)),
              "basis: the two bases have distinct names for the refusal line");
    }

    if (g_fail) {
        std::printf("qwen4_qsa_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_qsa_test: %d checks, all passed\n", g_checks);
    return 0;
#endif
}
