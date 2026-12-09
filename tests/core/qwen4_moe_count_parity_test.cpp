// tests/core/qwen4_moe_count_parity_test.cpp - Qwen4's MoE expert-id counting: the arithmetic the engine's
// count_routed_ids() (arch/qwen4/runtime/engine/experts/rows.cpp after the 2026-12-09 split) must match.  The
// engine used to count the routed ids in a
// serial loop on the host behind the router fence; the loop is now that helper, so the test pins the answer.
//
// The helper below is a copy of the engine's, kept identical on purpose: it is a pure function with no
// dependencies, so the test does not link the engine (too heavy) and still checks the exact arithmetic the
// engine runs.  If the two bodies drift, this file is the reminder, and the engine's test suite fails first.
// Host only, no GPU, no model.
#include "../lib/check.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// The engine's helper, body for body: counts the routed expert ids of one call into three per-expert counters.
// ids: n*n_used_ expert ids.  count/use/prompt_use are views that start at the layer's first expert.
void count_routed_ids(const int32_t* ids, int rr, int n_expert,
                      int32_t* count, int64_t* use, float* prompt_use) {
    (void) n_expert;
    for (int i = 0; i < rr; ++i) {
        ++count[(size_t) ids[(size_t) i]];
        ++use[(size_t) ids[(size_t) i]];
        if (prompt_use != nullptr) prompt_use[(size_t) ids[(size_t) i]] += 1.f;
    }
}

}  // namespace

int main() {
    using hyper::test::check_eq;
    using hyper::test::check_near;

    // 1: a known routing.  n = 4 tokens, n_used = 2, ids = {0,1, 1,1, 2,0, 1,2}.
    // Expert 0 twice, expert 1 four times, expert 2 twice (rr = 8).
    {
        constexpr int n_expert = 3;
        const int32_t ids[] = {0, 1, 1, 1, 2, 0, 1, 2};
        std::vector<int32_t> count((size_t) n_expert, 0);
        std::vector<int64_t> use((size_t) n_expert, 0);
        std::vector<float> prompt_use((size_t) n_expert, 0.f);
        count_routed_ids(ids, 8, n_expert, count.data(), use.data(), prompt_use.data());
        check_eq(count[0], 2, "known ids: count[0] = 2");
        check_eq(count[1], 4, "known ids: count[1] = 4");
        check_eq(count[2], 2, "known ids: count[2] = 2");
        check_eq(use[0], 2, "known ids: use[0] = 2");
        check_eq(use[1], 4, "known ids: use[1] = 4");
        check_eq(use[2], 2, "known ids: use[2] = 2");
        check_near(prompt_use[0], 2, 0, "known ids: prompt_use[0] = 2");
        check_near(prompt_use[1], 4, 0, "known ids: prompt_use[1] = 4");
        check_near(prompt_use[2], 2, 0, "known ids: prompt_use[2] = 2");
    }

    // 2: a second call accumulates on top of existing values.  The engine re-assigns count_ each call, but the
    // helper itself only adds; this pins that it adds and never resets.
    {
        constexpr int n_expert = 3;
        const int32_t ids[] = {0, 1, 1, 1, 2, 0, 1, 2};
        std::vector<int32_t> count((size_t) n_expert, 7);
        std::vector<int64_t> use((size_t) n_expert, 5);
        std::vector<float> prompt_use((size_t) n_expert, 1.5f);
        count_routed_ids(ids, 8, n_expert, count.data(), use.data(), prompt_use.data());
        check_eq(count[0], 9, "second call adds: count[0] = 7 + 2");
        check_eq(count[1], 11, "second call adds: count[1] = 7 + 4");
        check_eq(count[2], 9, "second call adds: count[2] = 7 + 2");
        check_eq(use[0], 7, "second call adds: use[0] = 5 + 2");
        check_eq(use[1], 9, "second call adds: use[1] = 5 + 4");
        check_eq(use[2], 7, "second call adds: use[2] = 5 + 2");
        check_near(prompt_use[0], 3.5, 0, "second call adds: prompt_use[0] = 1.5 + 2");
        check_near(prompt_use[1], 5.5, 0, "second call adds: prompt_use[1] = 1.5 + 4");
        check_near(prompt_use[2], 3.5, 0, "second call adds: prompt_use[2] = 1.5 + 2");
    }

    // 3: prompt_use == nullptr is safe (no write) and the other two counters are unchanged.
    {
        constexpr int n_expert = 3;
        const int32_t ids[] = {0, 1, 1, 1, 2, 0, 1, 2};
        std::vector<int32_t> count((size_t) n_expert, 0);
        std::vector<int64_t> use((size_t) n_expert, 0);
        count_routed_ids(ids, 8, n_expert, count.data(), use.data(), nullptr);
        check_eq(count[0], 2, "null prompt_use: count[0] = 2");
        check_eq(count[1], 4, "null prompt_use: count[1] = 4");
        check_eq(count[2], 2, "null prompt_use: count[2] = 2");
        check_eq(use[0], 2, "null prompt_use: use[0] = 2");
        check_eq(use[1], 4, "null prompt_use: use[1] = 4");
        check_eq(use[2], 2, "null prompt_use: use[2] = 2");
    }

    // 4: n_used = 8, n = 3, every id the same expert 5 -> count[5] = 24.
    {
        constexpr int n_expert = 256;
        const int32_t ids[] = {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5};
        std::vector<int32_t> count((size_t) n_expert, 0);
        std::vector<int64_t> use((size_t) n_expert, 0);
        std::vector<float> prompt_use((size_t) n_expert, 0.f);
        count_routed_ids(ids, 24, n_expert, count.data(), use.data(), prompt_use.data());
        check_eq(count[5], 24, "one expert 24 times: count[5] = 24");
        check_eq(use[5], 24, "one expert 24 times: use[5] = 24");
        check_near(prompt_use[5], 24, 0, "one expert 24 times: prompt_use[5] = 24");
        int32_t others = 0;
        for (int e = 0; e < n_expert; ++e)
            if (e != 5) others += count[(size_t) e];
        check_eq(others, 0, "one expert 24 times: every other count stays 0");
    }

    // 5: a zero-token call (rr = 0) changes nothing.
    {
        constexpr int n_expert = 3;
        const int32_t ids[] = {0, 1, 1, 1, 2, 0, 1, 2};
        std::vector<int32_t> count((size_t) n_expert, 4);
        std::vector<int64_t> use((size_t) n_expert, 6);
        std::vector<float> prompt_use((size_t) n_expert, 2.5f);
        count_routed_ids(ids, 0, n_expert, count.data(), use.data(), prompt_use.data());
        check_eq(count[0], 4, "zero tokens: count[0] unchanged");
        check_eq(count[1], 4, "zero tokens: count[1] unchanged");
        check_eq(count[2], 4, "zero tokens: count[2] unchanged");
        check_eq(use[0], 6, "zero tokens: use[0] unchanged");
        check_eq(use[1], 6, "zero tokens: use[1] unchanged");
        check_eq(use[2], 6, "zero tokens: use[2] unchanged");
        check_near(prompt_use[0], 2.5, 0, "zero tokens: prompt_use[0] unchanged");
        check_near(prompt_use[1], 2.5, 0, "zero tokens: prompt_use[1] unchanged");
        check_near(prompt_use[2], 2.5, 0, "zero tokens: prompt_use[2] unchanged");
    }

    return hyper::test::report("qwen4_moe_count_parity_test");
}
