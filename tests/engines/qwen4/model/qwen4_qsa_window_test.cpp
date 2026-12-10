// tests/engines/qwen4/model/qwen4_qsa_window_test.cpp - the QSA KV selection window, host only.
//
// The selector used to pick the top 512 complete blocks and no others.  The window arm reserves 16 sink blocks
// and 48 local blocks and spends what is left of the same 512 on the score's top blocks, so a later change can
// size the KV slab by the working set instead of by the context.  Three laws:
//   (a) sink = 0, local = 0 is the control: the selection is byte-identical to the old top-k on a fixed array.
//   (b) with the window on the set is exactly sink union top union local, ascending, deduplicated, inside
//       kQsaTopBlocks, and the trailing incomplete block is still kept.
//   (c) a context shorter than the window still selects every block, and the arm is off by default.
// No card, no sleeps: qsa_select is the host oracle the device selector reproduces.
#include "attention/qwen4_qsa.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-98s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The selector before the window: the top min(n_top, n) blocks by score, higher first and the lower block id on
// a tie, emitted ascending.  A full sort, not the production nth_element, so the reference is independent.
std::vector<int32_t> control_select(const std::vector<float>& score, int n_complete, int n_top) {
    std::vector<int32_t> ids;
    ids.reserve((size_t) n_complete);
    for (int b = 0; b < n_complete; ++b) ids.push_back(b);
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        if (score[(size_t) a] != score[(size_t) b]) return score[(size_t) a] > score[(size_t) b];
        return a < b;
    });
    ids.resize((size_t) std::min(n_complete, n_top));
    std::sort(ids.begin(), ids.end());
    return ids;
}

// The window's set from its definition: the sink head, the tail's local blocks, and the best `sparse` of the
// middle, where sparse is what is left of the budget.  Built by sorting the middle, never by nth_element, so it
// does not share the selector's partition.
std::vector<int32_t> window_expected(const std::vector<float>& score, int n_complete, int n_top, int sink_blocks,
                                     int local_blocks) {
    using hyper::qwen4::kQsaTopBlocks;
    const int budget = std::min(n_top, kQsaTopBlocks);
    const int sink = std::min(std::min(sink_blocks, n_complete), budget);
    const int local = std::min(std::min(local_blocks, n_complete - sink), budget - sink);
    const int mid_first = sink;
    const int mid_last = n_complete - local;
    const int mid = mid_last > mid_first ? mid_last - mid_first : 0;
    const int sparse = std::min(mid, budget - sink - local);

    std::vector<int32_t> out;
    for (int b = 0; b < sink; ++b) out.push_back(b);
    std::vector<int32_t> middle;
    for (int b = mid_first; b < mid_last; ++b) middle.push_back(b);
    std::sort(middle.begin(), middle.end(), [&](int32_t a, int32_t b) {
        if (score[(size_t) a] != score[(size_t) b]) return score[(size_t) a] > score[(size_t) b];
        return a < b;
    });
    middle.resize((size_t) sparse);
    std::sort(middle.begin(), middle.end());
    out.insert(out.end(), middle.begin(), middle.end());
    for (int b = mid_last; b < n_complete; ++b) out.push_back(b);
    return out;
}

std::vector<int32_t> picked(const hyper::qwen4::QsaSelection& sel) {
    return std::vector<int32_t>(sel.block, sel.block + sel.n_block);
}

bool strictly_ascending(const std::vector<int32_t>& v) {
    for (std::size_t i = 1; i < v.size(); ++i)
        if (v[i] <= v[i - 1]) return false;
    return true;
}

// A fixed array with real ties, so the tie-break is exercised: 1000 score buckets.
std::vector<float> fixed_scores(int n, uint32_t seed) {
    std::vector<float> s((size_t) n);
    uint32_t x = seed;
    for (int i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        s[(size_t) i] = (float) ((x >> 8) % 1000u) / 1000.f;
    }
    return s;
}

// A position whose complete-block count is exactly `blocks` at ratio 4, with a trailing partial block.
int64_t pos_for_blocks(int blocks) { return (int64_t) blocks * 4 + 1; }

}  // namespace

int main() {
    using namespace hyper::qwen4;

    std::printf("qwen4_qsa_window_test\n");

    constexpr int kTop = kQsaTopBlocks;
    const std::vector<float> score = fixed_scores(4096, 12345u);

    // ------------------------------------------------------------------------------------- (a) the control
    for (int nc : {1, 16, 128, 512, 513, 4096}) {
        const int64_t pos = pos_for_blocks(nc);
        QsaSelection got;
        const bool ok = qsa_select(score.data(), nc, pos, &got, kQsaRatio, kTop, 0, 0);
        const std::vector<int32_t> want = control_select(score, nc, kTop);
        check(ok && picked(got) == want,
              "a: sink=0 local=0 matches the old top-k at " + std::to_string(nc) + " blocks");
        const int64_t tail_first = qsa_complete_blocks(pos, kQsaRatio) * kQsaRatio;
        check(got.tail_first == tail_first && got.tail_last == pos,
              "a: the trailing incomplete block is unchanged at " + std::to_string(nc) + " blocks");
    }

    // A pinned small case, read by hand: the three best of 1(.9) 3(.7) 2(.5), ascending.
    {
        const std::vector<float> tiny = {0.1f, 0.9f, 0.5f, 0.7f, 0.3f};
        QsaSelection got;
        qsa_select(tiny.data(), 5, pos_for_blocks(5), &got, kQsaRatio, 3, 0, 0);
        check(picked(got) == std::vector<int32_t>({1, 2, 3}), "a: a hand-checked top-3 is {1,2,3}");
    }

    // ------------------------------------------------------------------------------------- (b) the window
    {
        const QsaWindow w = qsa_window(kTop);
        check(w.sink == 16 && w.sparse == 448 && w.local == 48, "b: the split is 16 sink / 448 top / 48 local");
        check(w.sink + w.sparse + w.local == kTop, "b: the split spends exactly the 512-block budget");

        // Arm off by default, and the active partition is the control.
        check(!kQsaWindowArm, "b: the window arm is off by default");
        const QsaWindow off = qsa_window_active(kTop);
        check(off.sink == 0 && off.local == 0 && off.sparse == kTop,
              "b: with the arm off the active partition is the control");

        for (int nc : {65, 512, 4096}) {
            const int64_t pos = pos_for_blocks(nc);
            QsaSelection got;
            const bool ok = qsa_select(score.data(), nc, pos, &got, kQsaRatio, kTop, w.sink, w.local);
            const std::vector<int32_t> want = window_expected(score, nc, kTop, w.sink, w.local);
            const std::vector<int32_t> ids = picked(got);
            const std::string at = std::to_string(nc);
            check(ok && ids == want, "b: the set is exactly sink + top + local at " + at + " blocks");
            check(strictly_ascending(ids), "b: the set is ascending with no duplicates at " + at + " blocks");
            check((int) ids.size() <= kQsaTopBlocks, "b: the set never exceeds kQsaTopBlocks at " + at + " blocks");
            check(std::find(ids.begin(), ids.end(), 0) != ids.end(),
                  "b: the first sink block is always selected at " + at + " blocks");
            check(std::find(ids.begin(), ids.end(), nc - 1) != ids.end(),
                  "b: the last local block is always selected at " + at + " blocks");
            check(got.tail_first == qsa_complete_blocks(pos, kQsaRatio) * kQsaRatio && got.tail_last == pos,
                  "b: the trailing incomplete block is still kept at " + at + " blocks");
            // A full budget: 16 sink, 48 local, and 448 of the middle.
            if (nc == 4096) check((int) ids.size() == kTop, "b: a long context spends the whole 512-block budget");
        }
    }

    // --------------------------------------------------------------------------------- (c) short contexts
    for (int nc : {0, 1, 3, 40, 64}) {
        const int64_t pos = pos_for_blocks(nc);
        QsaSelection got;
        const QsaWindow w = qsa_window(kTop);
        const bool ok = qsa_select(score.data(), nc, pos, &got, kQsaRatio, kTop, w.sink, w.local);
        std::vector<int32_t> every;
        for (int b = 0; b < nc; ++b) every.push_back(b);
        check(ok && picked(got) == every,
              "c: a short context selects every block at " + std::to_string(nc) + " complete blocks");
    }
    // Below 2049 positions the long-context rule does not even run; the selector still returns every block.
    {
        const std::vector<float> short_score = fixed_scores(512, 7u);
        QsaSelection got;
        const QsaWindow w = qsa_window(kTop);
        qsa_select(short_score.data(), 512, pos_for_blocks(512), &got, kQsaRatio, kTop, w.sink, w.local);
        check(got.n_block == 512, "c: 512 blocks with the window on selects all 512, not a split");
    }

    std::printf("qwen4_qsa_window_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
