// src/core/diff_judge_test.cpp - the judge's comparisons: the first differing row, a deterministic head, and an
// exact periodic tail.  No model, no card.
#include "strata/core/diff_judge.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "diff_judge_test: %s\n", what);
        std::exit(1);
    }
}

void test_divergence() {
    using namespace strata::core;
    const float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[] = {1.0f, 2.0f, 3.0f, 4.0f};
    Divergence d = first_divergence(a, b, 4);
    check(d.at == -1, "identical rows do not diverge");
    check(d.worst == 0.0f, "identical rows have no difference");

    const float c[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float e[] = {1.0f, 2.0f, 3.5f, 4.0f};
    d = first_divergence(c, e, 4);
    check(d.at == 2, "the first differing index is found");
    check(d.worst_at == 2 && d.worst > 0.49f && d.worst < 0.51f, "the worst difference is kept");

    // A difference inside the tolerance is a rounding, not a divergence.
    const float f[] = {1.0f, 1.0001f};
    const float g[] = {1.0f, 1.0f};
    check(first_divergence(f, g, 2, 1e-3f, 0.0f).at == -1, "a value inside atol is not a divergence");
    check(first_divergence(f, g, 2, 0.0f, 0.0f).at == 1, "the same value outside atol is");

    // Relative tolerance is measured against the reference row.
    const float h[] = {1000.0f};
    const float i[] = {1000.5f};
    check(first_divergence(h, i, 1, 0.0f, 1e-3f).at == -1, "a relative difference inside rtol is not a divergence");
    check(first_divergence(h, i, 1, 0.0f, 1e-5f).at == 0, "a relative difference outside rtol is");

    // NaN and infinity on either side are divergences, even against the same value.
    const float nan_row[] = {kNaN};
    const float inf_row[] = {kInf};
    check(first_divergence(nan_row, nan_row, 1).at == 0, "a NaN row diverges");
    check(first_divergence(inf_row, inf_row, 1).at == 0, "an infinite row diverges");
    check(first_divergence(nullptr, g, 2).at == -1 && first_divergence(a, b, -1).at == -1,
          "no rows and a negative length read as no divergence");
}

void test_top_head() {
    using namespace strata::core;
    int32_t ids[3];
    float vals[3];
    const float row[] = {1.0f, 5.0f, 3.0f, 5.0f, 2.0f, -kInf};
    int kept = top_head(row, 6, 3, ids, vals);
    check(kept == 3, "three heads are kept");
    check(ids[0] == 1 && ids[1] == 3 && ids[2] == 2, "ties go to the lower id and -inf is skipped");
    check(vals[0] == 5.0f && vals[2] == 3.0f, "the values follow their ids");

    // A short row fills the rest with -1 rather than reading past it.
    const float two[] = {4.0f, 1.0f};
    kept = top_head(two, 2, 3, ids, vals);
    check(kept == 2 && ids[0] == 0 && ids[1] == 1 && ids[2] == -1, "a short row fills with -1");
    check(top_head(nullptr, 4, 3, ids, vals) == 0 && top_head(row, 6, 0, ids, vals) == 0,
          "no row, or no places, keeps nothing");
}

void test_repeat_tail() {
    using namespace strata::core;
    // "abcabcabcabc": the shortest period is 3, not 6 or 12.
    std::vector<int32_t> ids;
    for (int i = 0; i < 12; ++i) ids.push_back(i % 3);
    RepeatTail r = find_repeat_tail(ids.data(), (long long) ids.size(), 1, 64, 3);
    check(r.period == 3 && r.repeats == 3 && r.start == 3, "the shortest period is named");

    // A single copy is not a loop.
    const int32_t once[] = {0, 1, 2, 3, 4, 5, 6, 7};
    check(find_repeat_tail(once, 8, 1, 64, 2).start == -1, "one copy is not a repeat");

    // Two copies of a period below min_period are not a loop at the bar asked for.
    const int32_t pair[] = {0, 1, 0, 1};
    check(find_repeat_tail(pair, 4, 4, 64, 2).start == -1, "a period below the bar is not a repeat");
    check(find_repeat_tail(pair, 4, 1, 64, 2).period == 1 || find_repeat_tail(pair, 4, 1, 64, 2).period == 2,
          "a small period is found when it is asked for");

    // A long tail with one broken token does not fire.
    std::vector<int32_t> broken;
    for (int i = 0; i < 20; ++i) broken.push_back(i % 5);
    broken[11] = 99;
    check(find_repeat_tail(broken.data(), (long long) broken.size(), 1, 64, 4).start == -1,
          "one wrong token rejects the tail");

    check(find_repeat_tail(nullptr, 10, 1, 64, 2).start == -1, "no row has no repeat");
    check(find_repeat_tail(ids.data(), 12, 8, 4, 2).start == -1, "a bad period window has no repeat");
}

}  // namespace

int main() {
    test_divergence();
    test_top_head();
    test_repeat_tail();
    std::puts("diff_judge_test: passed");
    return 0;
}
