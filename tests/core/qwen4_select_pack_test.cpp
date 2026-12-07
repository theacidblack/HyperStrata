// tests/core/qwen4_select_pack_test.cpp - P1's packing: qsa_select_device's QsaSelection is turned into the
// mask's idx_sel_ rows and idx_tail_ exactly as qwen4.cpp does it (two strided copies), with the -1 padding and
// the int64 tails the mask reads.  Needs a card; skips (77) without one.
//
// The second half pins the one-launch form of the same packing, qsa_select_device_rows_packed: a decode step used
// to enqueue a memset and three 2-D copies after the selector, and the selector now writes the mask's bytes
// itself.  Every case compares against the host oracle, so a wrong id, a lost tie-break, a missing -1 or a wrong
// tail fails here.  The packed call's absence is a link error, which is the revert.
#include "attention/qwen4_qsa.hpp"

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

    // P2: the row-batched selector must produce the same selection for every row as one launch a row.  Rows
    // exceed one CTA per SM here, so the kernel's strided row loop is exercised too.
    {
        constexpr int kRows = 64;
        const int stride = kMax;   // the score array's row length, as qwen4.cpp sizes idx_score_
        const int64_t pos0 = 4097;
        const size_t row_bytes = sizeof(float) * (size_t) stride;
        std::vector<float> all((size_t) kRows * (size_t) stride, -1e30f);
        std::vector<int> ncs((size_t) kRows);

        float* d_big = nullptr;
        q4::QsaSelection* d_one = nullptr;
        q4::QsaSelection* d_rowsout = nullptr;
        if (cudaMalloc(&d_big, row_bytes * (size_t) kRows) != cudaSuccess ||
            cudaMalloc(&d_one, sizeof(q4::QsaSelection) * (size_t) kRows) != cudaSuccess ||
            cudaMalloc(&d_rowsout, sizeof(q4::QsaSelection) * (size_t) kRows) != cudaSuccess) {
            std::printf("qwen4_select_pack_test: batch allocation failed\n");
            return 1;
        }
        for (int r = 0; r < kRows; ++r) {
            const int64_t pos = pos0 + r;
            int nc = (int) ((pos + 1) / q4::kQsaRatio);
            if (nc > stride) nc = stride;
            ncs[(size_t) r] = nc;
            const std::vector<float> s = make_scores(nc);
            for (int b = 0; b < nc; ++b) all[(size_t) r * (size_t) stride + (size_t) b] = s[(size_t) b];
        }
        cudaMemcpy(d_big, all.data(), row_bytes * (size_t) kRows, cudaMemcpyHostToDevice);
        for (int r = 0; r < kRows; ++r) {
            q4::qsa_select_device(d_big + (size_t) r * (size_t) stride, ncs[(size_t) r], pos0 + r, d_one + r, &ws,
                                  q4::kQsaRatio, 512);
        }
        const bool rows_ok = q4::qsa_select_device_rows(d_big, stride, kRows, pos0, d_rowsout, &ws, q4::kQsaRatio, 512);
        check(rows_ok, "row-batched selection runs");
        std::vector<q4::QsaSelection> one((size_t) kRows), batched((size_t) kRows);
        cudaMemcpy(one.data(), d_one, sizeof(q4::QsaSelection) * (size_t) kRows, cudaMemcpyDeviceToHost);
        cudaMemcpy(batched.data(), d_rowsout, sizeof(q4::QsaSelection) * (size_t) kRows, cudaMemcpyDeviceToHost);
        bool same = true;
        for (int r = 0; r < kRows; ++r) {
            const q4::QsaSelection& a = one[(size_t) r];
            const q4::QsaSelection& b = batched[(size_t) r];
            if (a.n_block != b.n_block || a.tail_first != b.tail_first || a.tail_last != b.tail_last) same = false;
            for (int i = 0; i < a.n_block && same; ++i) same = a.block[i] == b.block[i];
        }
        check(same, "64 rows: the batched selection equals one launch a row, ids and tails");
        cudaFree(d_big);
        cudaFree(d_one);
        cudaFree(d_rowsout);
    }

    // The packed rows: one launch writes the mask's own layout, for one context length after another and for
    // row counts on both sides of the selector's CTA cap.  Each row's ids, their order, the -1 padding and the
    // two tail bounds are compared with the host oracle.  The recorded (at) arm is covered too, because a
    // decode step replays its selection from the card's position.
    {
        constexpr int kRows = 64;
        constexpr int kTop = 512;
        const int stride = kMax;   // the score array's row length

        int32_t* d_sel_rows = nullptr;
        int32_t* d_tail_rows = nullptr;
        float* d_score_rows = nullptr;
        long long* d_pos = nullptr;
        if (cudaMalloc(&d_sel_rows, sizeof(int32_t) * (size_t) kRows * (size_t) kTop) != cudaSuccess ||
            cudaMalloc(&d_tail_rows, sizeof(int32_t) * 2 * (size_t) kRows) != cudaSuccess ||
            cudaMalloc(&d_score_rows, sizeof(float) * (size_t) kRows * (size_t) stride) != cudaSuccess ||
            cudaMalloc(&d_pos, sizeof(long long)) != cudaSuccess) {
            std::printf("qwen4_select_pack_test: packed allocation failed\n");
            return 1;
        }

        // Three context lengths and three row counts, so the tail-only case, the mid case and a full 512-block
        // selection are all covered.  pos0 = 8191 gives 2048 complete blocks, the workspace's own ceiling.
        const int64_t contexts[] = {11, 4097, 8191};
        const int row_counts[] = {1, 4, 33};
        for (int64_t pos0 : contexts) {
            for (int rows : row_counts) {
                std::vector<float> all((size_t) rows * (size_t) stride, -1e30f);
                std::vector<q4::QsaSelection> want((size_t) rows);
                for (int r = 0; r < rows; ++r) {
                    const int64_t pos = pos0 + r;
                    int nc = (int) ((pos + 1) / q4::kQsaRatio);
                    if (nc > stride) nc = stride;
                    const std::vector<float> s = make_scores(nc);
                    for (int b = 0; b < nc; ++b) all[(size_t) r * (size_t) stride + (size_t) b] = s[(size_t) b];
                    if (!q4::qsa_select(s.data(), nc, pos, &want[(size_t) r], q4::kQsaRatio, kTop)) {
                        std::printf("qwen4_select_pack_test: the host oracle refused pos %lld\n", (long long) pos);
                        return 1;
                    }
                }
                cudaMemcpy(d_score_rows, all.data(), sizeof(float) * (size_t) rows * (size_t) stride,
                           cudaMemcpyHostToDevice);
                // A bit pattern no correct run can leave behind, so a row or a padding slot the kernel never
                // touches is a failure and not a lucky pass.
                cudaMemset(d_sel_rows, 0x5A, sizeof(int32_t) * (size_t) rows * (size_t) kTop);
                cudaMemset(d_tail_rows, 0x5A, sizeof(int32_t) * 2 * (size_t) rows);
                const bool ok = q4::qsa_select_device_rows_packed(d_score_rows, stride, rows, pos0, d_sel_rows, kTop,
                                                                  d_tail_rows, &ws, q4::kQsaRatio, kTop);
                char what[176];
                std::snprintf(what, sizeof what, "packed %d rows at %lld: the call runs", rows, (long long) pos0);
                check(ok, what);
                std::vector<int32_t> ids((size_t) rows * (size_t) kTop), tail(2 * (size_t) rows);
                cudaMemcpy(ids.data(), d_sel_rows, sizeof(int32_t) * (size_t) rows * (size_t) kTop,
                           cudaMemcpyDeviceToHost);
                cudaMemcpy(tail.data(), d_tail_rows, sizeof(int32_t) * 2 * (size_t) rows, cudaMemcpyDeviceToHost);
                bool ids_ok = true, pad_ok = true, tail_ok = true;
                for (int r = 0; r < rows; ++r) {
                    const q4::QsaSelection& h = want[(size_t) r];
                    for (int i = 0; i < h.n_block; ++i)
                        ids_ok = ids_ok && ids[(size_t) r * (size_t) kTop + (size_t) i] == h.block[i];
                    for (int i = h.n_block; i < kTop; ++i)
                        pad_ok = pad_ok && ids[(size_t) r * (size_t) kTop + (size_t) i] == -1;
                    tail_ok = tail_ok && tail[(size_t) r * 2] == (int32_t) h.tail_first &&
                              tail[(size_t) r * 2 + 1] == (int32_t) h.tail_last;
                }
                std::snprintf(what, sizeof what, "packed %d rows at %lld: ids equal the host selection, in order",
                              rows, (long long) pos0);
                check(ids_ok, what);
                std::snprintf(what, sizeof what, "packed %d rows at %lld: every slot past n_block is -1", rows,
                              (long long) pos0);
                check(pad_ok, what);
                std::snprintf(what, sizeof what, "packed %d rows at %lld: the tail bounds equal the host's", rows,
                              (long long) pos0);
                check(tail_ok, what);

                // The recorded arm: the same rows, with the position read from the card when the launch runs.
                if (rows == 4) {
                    cudaMemcpy(d_pos, &pos0, sizeof(long long), cudaMemcpyHostToDevice);
                    cudaMemset(d_sel_rows, 0x5A, sizeof(int32_t) * (size_t) rows * (size_t) kTop);
                    cudaMemset(d_tail_rows, 0x5A, sizeof(int32_t) * 2 * (size_t) rows);
                    const bool at_ok = q4::qsa_select_device_rows_packed(d_score_rows, stride, rows, -1, d_sel_rows,
                                                                        kTop, d_tail_rows, &ws, q4::kQsaRatio, kTop,
                                                                        nullptr, d_pos);
                    check(at_ok, "packed 4 rows with a card position: the call runs");
                    cudaMemcpy(ids.data(), d_sel_rows, sizeof(int32_t) * (size_t) rows * (size_t) kTop,
                               cudaMemcpyDeviceToHost);
                    cudaMemcpy(tail.data(), d_tail_rows, sizeof(int32_t) * 2 * (size_t) rows,
                               cudaMemcpyDeviceToHost);
                    bool at_same = true;
                    for (int r = 0; r < rows; ++r) {
                        const q4::QsaSelection& h = want[(size_t) r];
                        for (int i = 0; i < h.n_block; ++i)
                            at_same = at_same && ids[(size_t) r * (size_t) kTop + (size_t) i] == h.block[i];
                        if (h.n_block < kTop)
                            at_same = at_same && ids[(size_t) r * (size_t) kTop + (size_t) h.n_block] == -1;
                        at_same = at_same && tail[(size_t) r * 2] == (int32_t) h.tail_first &&
                                  tail[(size_t) r * 2 + 1] == (int32_t) h.tail_last;
                    }
                    std::snprintf(what, sizeof what,
                                  "packed 4 rows at %lld with a card position: the selection is the host's",
                                  (long long) pos0);
                    check(at_same, what);
                }
            }
        }
        cudaFree(d_sel_rows);
        cudaFree(d_tail_rows);
        cudaFree(d_score_rows);
        cudaFree(d_pos);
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
