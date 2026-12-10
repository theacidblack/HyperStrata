// tests/engines/qwen4/model/qwen4_qsa_device_window_test.cu - the QSA KV selection window on the card.
//
// The host oracle qsa_select() has carried the window since it was ported (16 sink / 448 top / 48 local).  The
// device selector used to pass 0/0, so the card and the host could pick different blocks and the arm could not
// be turned on.  This test is the law that they cannot differ:
//
//   (a) six shapes - fewer positions than one block, exactly at the window boundary, just past it, a full
//       window, a window at the whole 131072-token context, and an empty selection - each compares the host and
//       the card element for element and by count, plus the tail;
//   (b) the reserved sink blocks and local blocks are always selected and the sparse middle is capped;
//   (c) sink 0 / local 0 is the control: the card's list equals today's full top-k exactly, checked against an
//       independent sort reference as well as the host selector.
//
// The packet and row arms (the cooperative decode launch and the capture-safe two-pass launch) are compared too,
// so reverting any one device entry point fails here.  Needs a card; skips (77) with a printed reason without one.
#include "attention/qwen4_qsa.hpp"
#include "platform/gpu_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace q4 = hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// A fixed array with real ties (1000 score buckets), so the tie-break is exercised, not assumed.
std::vector<float> fixed_scores(int n, uint32_t seed) {
    std::vector<float> s((size_t) n);
    uint32_t x = seed;
    for (int i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        s[(size_t) i] = (float) ((x >> 8) % 1000u) / 1000.f;
    }
    return s;
}

// The selection before the window: top min(n_top, n) by score, higher first, lower block id on a tie, emitted
// ascending.  A full sort, independent of the production nth_element and of the card, so (c) is not circular.
std::vector<int32_t> full_select(const std::vector<float>& score, int n, int n_top) {
    std::vector<int32_t> ids;
    for (int b = 0; b < n; ++b) ids.push_back(b);
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        if (score[(size_t) a] != score[(size_t) b]) return score[(size_t) a] > score[(size_t) b];
        return a < b;
    });
    ids.resize((size_t) std::min(n, n_top));
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<int32_t> picked(const q4::QsaSelection& s) {
    return std::vector<int32_t>(s.block, s.block + s.n_block);
}

bool same_selection(const q4::QsaSelection& a, const q4::QsaSelection& b) {
    if (a.n_block != b.n_block || a.tail_first != b.tail_first || a.tail_last != b.tail_last) return false;
    return std::memcmp(a.block, b.block, sizeof(int32_t) * (size_t) a.n_block) == 0;
}

bool ascending(const std::vector<int32_t>& v) {
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] <= v[i - 1]) return false;
    return true;
}

bool has(const std::vector<int32_t>& v, int32_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

// One shape: the host oracle against qsa_select_gpu, element for element, then the window's three laws.
void compare_shape(int n, int64_t pos, int sink, int local, bool with_score, float* d_score,
                   const q4::QsaSelectWorkspace& ws, const char* name) {
    using namespace hyper::qwen4;
    const int kTop = kQsaTopBlocks;
    std::vector<float> score;
    if (with_score) score = fixed_scores(n, 0x51u + (uint32_t) n);

    QsaSelection host, dev;
    const bool host_ok = qsa_select(with_score ? score.data() : nullptr, n, pos, &host, kQsaRatio, kTop, sink, local);
    const bool dev_ok = qsa_select_gpu(with_score ? d_score : nullptr, n, pos, &dev, &ws, kQsaRatio, kTop, nullptr,
                                       sink, local);
    check(host_ok && dev_ok, std::string("shape ") + name + ": host and card both selected");
    const std::vector<int32_t> ids = picked(dev);
    check(same_selection(host, dev),
          std::string("shape ") + name + ": the card's block list matches the host oracle element for element");
    check(dev.n_block == host.n_block && (int) ids.size() == dev.n_block,
          std::string("shape ") + name + ": the counts agree");

    const QsaWindowSpan span = qsa_window_span(n, kTop, sink, local);
    bool sink_ok = true, local_ok = true;
    for (int b = 0; b < span.sink; ++b) sink_ok = sink_ok && has(ids, b);
    for (int b = span.mid_last; b < n; ++b) local_ok = local_ok && has(ids, b);
    check(sink_ok, std::string("shape ") + name + ": every sink block is selected");
    check(local_ok, std::string("shape ") + name + ": every local block is selected");
    check((int) ids.size() <= kQsaTopBlocks && ascending(ids),
          std::string("shape ") + name + ": the list is capped and ascending");
    if (span.mid > span.sparse) check((int) ids.size() == std::min(kQsaTopBlocks, n) || (int) ids.size() == span.total,
                                      std::string("shape ") + name + ": the sparse middle is capped, not grown");
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (v.empty() || cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return d;
}

}  // namespace

int main() {
    using namespace hyper::qwen4;

    std::printf("qwen4_qsa_device_window_test\n");

    // The lane gate is a name, not a silent fallback: the owner's lane may run the window, an unnamed lane is
    // refused by name.
    check(hyper::core::qsa_window_refusal(86) == nullptr, "gate: lane 86 may run the window");
    check(hyper::core::qsa_window_refusal(-1) != nullptr, "gate: an unnamed lane is refused by name");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("qwen4_qsa_device_window_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);

    constexpr int kMax = 32768;   // 131072 tokens at ratio 4: the shipped context's whole block field
    QsaSelectWorkspace ws;
    if (!qsa_select_workspace_init(&ws, kMax)) {
        std::printf("qwen4_qsa_device_window_test: workspace allocation failed\n");
        return 1;
    }
    float* d_big = nullptr;
    if (cudaMalloc(&d_big, sizeof(float) * (size_t) kMax) != cudaSuccess) {
        std::printf("qwen4_qsa_device_window_test: score allocation failed\n");
        qsa_select_workspace_destroy(&ws);
        return 1;
    }
    const QsaWindow w = qsa_window(kQsaTopBlocks);
    check(w.sink == 16 && w.sparse == 448 && w.local == 48, "arm: the split is 16 sink / 448 top / 48 local");

    // ------------------------------------------------------- (a)+(b) six shapes, host against card
    {
        const int kTop = kQsaTopBlocks;
        struct Shape {
            const char* name;
            int n;
            int64_t pos;
            bool with_score;
        };
        // pos_for_blocks(n) = n * 4 + 1 -> qsa_complete_blocks == n, with a trailing partial block, except the
        // empty case which ends before position 0 so its tail is empty.
        const Shape shapes[] = {
            {"fewer positions than one block", 0, 2, false},
            {"exactly at the window boundary", 64, 64 * 4 + 1, true},
            {"just past the window boundary", 65, 65 * 4 + 1, true},
            {"a full window", kTop, (int64_t) kTop * 4 + 1, true},
            {"the whole 131072-token context", kMax, (int64_t) kMax * 4 + 1, true},
            {"empty selection", 0, -1, false},
        };
        for (const Shape& s : shapes) {
            float* ds = d_big;
            if (s.with_score) {
                const std::vector<float> sc = fixed_scores(s.n, 0x51u + (uint32_t) s.n);
                if (cudaMemcpy(d_big, sc.data(), sizeof(float) * (size_t) s.n, cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    check(false, std::string("shape ") + s.name + ": score upload");
                    continue;
                }
            }
            compare_shape(s.n, s.pos, w.sink, w.local, s.with_score, ds, ws, s.name);
        }
    }

    // ------------------------------------------------------- (c) the control: 0/0 is today's full top-k
    for (int n : {1, 63, 64, 512, 4096}) {
        const int64_t pos = (int64_t) n * 4 + 1;
        const std::vector<float> sc = fixed_scores(n, 99u + (uint32_t) n);
        if (cudaMemcpy(d_big, sc.data(), sizeof(float) * (size_t) n, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, "control: score upload");
            continue;
        }
        QsaSelection host, dev;
        const bool host_ok = qsa_select(sc.data(), n, pos, &host, kQsaRatio, kQsaTopBlocks, 0, 0);
        const bool dev_ok =
            qsa_select_gpu(d_big, n, pos, &dev, &ws, kQsaRatio, kQsaTopBlocks, nullptr, 0, 0);
        const std::vector<int32_t> want = full_select(sc, n, kQsaTopBlocks);
        check(host_ok && dev_ok && picked(host) == want,
              "control: the host 0/0 list is today's full selection at " + std::to_string(n));
        check(same_selection(host, dev),
              "control: the card 0/0 list equals the host 0/0 list exactly at " + std::to_string(n));
    }

    // ------------------------------------------------------- the row and packet arms, at the whole context
    {
        const int n = kMax, rows = 2;
        const int64_t pos0 = (int64_t) n * 4 - 4;   // row r ends at pos0 + r: n-1 and n complete blocks
        const std::vector<float> sc = fixed_scores(rows * n, 0xABCDu);
        if (cudaMemcpy(d_big, sc.data(), sizeof(float) * sc.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, "rows: score upload");
        } else {
            // Host oracle for each row.
            std::vector<QsaSelection> host((size_t) rows);
            bool host_ok = true;
            for (int r = 0; r < rows; ++r) {
                const int64_t row_pos = pos0 + r;
                const int nc = (int) qsa_complete_blocks(row_pos);
                host_ok = host_ok && qsa_select(sc.data() + (size_t) r * (size_t) n, nc, row_pos, &host[(size_t) r],
                                                kQsaRatio, kQsaTopBlocks, w.sink, w.local);
            }
            check(host_ok, "rows: the host oracle selected every row");

            // qsa_select_device_rows (the batched QsaSelection arm).
            QsaSelection* d_sel = nullptr;
            if (cudaMalloc(&d_sel, sizeof(QsaSelection) * (size_t) rows) != cudaSuccess) {
                check(false, "rows: selection allocation");
            } else {
                const bool ok = qsa_select_device_rows(d_big, n, rows, pos0, d_sel, &ws, kQsaRatio, kQsaTopBlocks,
                                                       nullptr, nullptr, w.sink, w.local);
                std::vector<QsaSelection> got((size_t) rows);
                if (ok) cudaMemcpy(got.data(), d_sel, sizeof(QsaSelection) * (size_t) rows, cudaMemcpyDeviceToHost);
                check(ok && same_selection(host[0], got[0]) && same_selection(host[1], got[1]),
                      "rows: the batched card selection matches the host oracle with the window on");
                cudaFree(d_sel);
            }

            // qsa_select_device_rows_packed, eager: the cooperative row launch at a long context.
            const int stride = n;
            int32_t* d_ids = nullptr;
            int32_t* d_tail = nullptr;
            const size_t ids_bytes = sizeof(int32_t) * (size_t) rows * (size_t) kQsaTopBlocks;
            if (cudaMalloc(&d_ids, ids_bytes) != cudaSuccess ||
                cudaMalloc(&d_tail, sizeof(int32_t) * (size_t) rows * 2) != cudaSuccess) {
                check(false, "packed: output allocation");
            } else {
                const bool ok = qsa_select_device_rows_packed(d_big, stride, rows, pos0, d_ids, kQsaTopBlocks,
                                                              d_tail, &ws, kQsaRatio, kQsaTopBlocks, nullptr,
                                                              nullptr, w.sink, w.local);
                std::vector<int32_t> ids((size_t) rows * kQsaTopBlocks);
                std::vector<int32_t> tail((size_t) rows * 2);
                if (ok) {
                    cudaMemcpy(ids.data(), d_ids, ids_bytes, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tail.data(), d_tail, sizeof(int32_t) * (size_t) rows * 2,
                               cudaMemcpyDeviceToHost);
                }
                bool same = ok;
                for (int r = 0; same && r < rows; ++r) {
                    const size_t base = (size_t) r * kQsaTopBlocks;
                    const int nb = host[(size_t) r].n_block;
                    if (nb < kQsaTopBlocks) same = ids[base + (size_t) nb] < 0;   // -1 padded after the list
                    for (int i = 0; same && i < nb; ++i) same = ids[base + (size_t) i] == host[(size_t) r].block[i];
                    same = same && tail[(size_t) r * 2] == (int32_t) host[(size_t) r].tail_first &&
                           tail[(size_t) r * 2 + 1] == (int32_t) host[(size_t) r].tail_last;
                }
                check(same, "packed: the eager cooperative card selection matches the host oracle with the window on");

                // The capture-safe two-pass launch: a recorded call passes `at` and takes pass A + pass B.
                long long h_at = (long long) pos0;
                long long* d_at = upload(std::vector<long long>(1, h_at));
                if (d_at == nullptr) {
                    check(false, "packed: position allocation");
                } else {
                    const bool ok2 = qsa_select_device_rows_packed(d_big, stride, rows, -1, d_ids, kQsaTopBlocks,
                                                                   d_tail, &ws, kQsaRatio, kQsaTopBlocks,
                                                                   nullptr, d_at, w.sink, w.local);
                    if (ok2) {
                        cudaMemcpy(ids.data(), d_ids, ids_bytes, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tail.data(), d_tail, sizeof(int32_t) * (size_t) rows * 2,
                                   cudaMemcpyDeviceToHost);
                    }
                    bool same2 = ok2;
                    for (int r = 0; same2 && r < rows; ++r) {
                        const size_t base = (size_t) r * kQsaTopBlocks;
                        const int nb = host[(size_t) r].n_block;
                        if (nb < kQsaTopBlocks) same2 = ids[base + (size_t) nb] < 0;
                        for (int i = 0; same2 && i < nb; ++i) same2 = ids[base + (size_t) i] == host[(size_t) r].block[i];
                        same2 = same2 && tail[(size_t) r * 2] == (int32_t) host[(size_t) r].tail_first &&
                                tail[(size_t) r * 2 + 1] == (int32_t) host[(size_t) r].tail_last;
                    }
                    check(same2, "packed: the recorded two-pass card selection matches the host oracle with the window");
                    cudaFree(d_at);
                }
                cudaFree(d_ids);
                cudaFree(d_tail);
            }
        }
    }

    cudaFree(d_big);
    qsa_select_workspace_destroy(&ws);
    if (g_fail != 0) {
        std::printf("qwen4_qsa_device_window_test: %d of %d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_qsa_device_window_test: %d checks, all passed\n", g_checks);
    return 0;
}
