// dev/tests/engines/qwen4/host/expert_predictor_test.cpp - the tiny expert predictor's laws.
//
// The predictor is the owner's "MTP but for experts": an online transition model that names the next layer's
// experts before the router asks.  This test fails when the model is reverted to a guess or removed, because
// each law below holds only if the counts are learned, decayed and scored as promised:
//   1. a repeated transition (L, p) -> (L+1, e) is learned and predicted first;
//   2. a decayed transition loses to a recent one from the same source expert;
//   3. prediction never writes more than out_cap, and the empty ask writes nothing;
//   4. a cold table, an empty pick list, and a layer with no history all return an empty set, not a wrong one;
//   5. accuracy() reports the measured hit rate of the last window, not a perfect or invented score.
// Host only: no card, no model, no file.
#include <cmath>
#include <cstdio>

#include "experts/brain/expert_predictor.hpp"

using hyper::expert_brain::ExpertPredictor;
using hyper::expert_brain::PredictedExpert;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// 1. A transition the router keeps making is learned and comes back first, scored in the caller's band.
void test_learns_repeated_transition() {
    ExpertPredictor p(4, true);
    const int from[1] = {5};
    const int to[1] = {7};
    const float w[1] = {1.f};
    for (int r = 0; r < 20; ++r) {
        p.observe(0, from, w, 1);
        p.observe(1, to, w, 1);
    }
    PredictedExpert out[16];
    const int n = p.predict(0, from, 1, out, 16);
    check(n >= 1, "a learned transition yields a prediction");
    check(out[0].expert == 7, "the repeated transition is predicted first");
    check(out[0].score > 0.f && out[0].score <= 1.f, "the prediction is scored in 0..1");
}

// 2. The same source expert's old target fades while a recent target grows: the recent one wins.
void test_decay_prefers_recent() {
    ExpertPredictor p(4, true);
    const int from[1] = {9};
    const int old_to[1] = {1};
    const int new_to[1] = {3};
    const float w[1] = {1.f};
    for (int r = 0; r < 100; ++r) {
        p.observe(0, from, w, 1);
        p.observe(1, old_to, w, 1);
    }
    // Enough observations for several halvings to touch row 9, then a fresh target with the same source.
    for (int r = 0; r < 3200; ++r) {
        p.observe(0, from, w, 1);
        p.observe(1, new_to, w, 1);
    }
    PredictedExpert out[16];
    const int n = p.predict(0, from, 1, out, 16);
    check(n >= 1, "the decayed row still has a prediction");
    check(out[0].expert == 3, "the recent transition outranks the decayed one");
}

// 3. The caller's cap is honoured exactly, including the empty and zero-cap asks.
void test_respects_out_cap() {
    ExpertPredictor p(4, true);
    const int from[1] = {2};
    const int a[1] = {10};
    const int b[1] = {11};
    const float w[1] = {1.f};
    for (int r = 0; r < 10; ++r) {
        p.observe(0, from, w, 1);
        p.observe(1, a, w, 1);
        p.observe(0, from, w, 1);
        p.observe(1, b, w, 1);
    }
    PredictedExpert out[16];
    check(p.predict(0, from, 1, out, 1) == 1, "a cap of one writes exactly one expert");
    check(p.predict(0, from, 1, out, 2) == 2, "a cap of two writes the two learned targets");
    check(p.predict(0, from, 1, out, 0) == 0, "a cap of zero writes nothing");
    check(p.predict(0, nullptr, 0, out, 8) == 0, "an empty pick list writes nothing");
}

// 4. Graceful cold paths: no table, no history, no picks, all mean an empty set.
void test_cold_and_empty() {
    ExpertPredictor cold(4, true);
    PredictedExpert out[16];
    const int pick[1] = {4};
    check(cold.predict(0, pick, 1, out, 8) == 0, "a cold table predicts nothing");
    check(cold.accuracy() == 0.f, "a cold predictor reports no evidence, not a perfect score");

    ExpertPredictor warm(4, true);
    const int one[1] = {1};
    const int two[1] = {2};
    const float w[1] = {1.f};
    for (int r = 0; r < 8; ++r) {
        warm.observe(0, one, w, 1);
        warm.observe(1, two, w, 1);
    }
    check(warm.predict(2, one, 1, out, 8) == 0, "a layer with no history returns an empty list");
    warm.observe(0, nullptr, nullptr, 0);   // an empty observe is a no-op, never a crash
    check(warm.predict(0, nullptr, 0, out, 8) == 0, "an empty predict is a no-op");
}

// 5. accuracy() is hits over predicted experts across the recent window: one hit then one miss is one half.
void test_accuracy_measures_hits() {
    ExpertPredictor p(4, true);
    const int one[1] = {1};
    const int two[1] = {2};
    const int wrong[1] = {5};
    const float w[1] = {1.f};
    for (int r = 0; r < 12; ++r) {
        p.observe(0, one, w, 1);
        p.observe(1, two, w, 1);
    }
    PredictedExpert out[16];
    check(p.predict(0, one, 1, out, 8) == 1, "one target was learned, so one is predicted");
    p.observe(1, two, w, 1);   // the prediction was right
    check(std::fabs(p.accuracy() - 1.f) < 1e-6f, "a correct prediction reads as a full hit rate");
    check(p.predict(0, one, 1, out, 8) == 1, "the same next layer is predicted again");
    p.observe(1, wrong, w, 1);   // the prediction was wrong
    check(std::fabs(p.accuracy() - 0.5f) < 1e-6f, "one hit and one miss read as one half");
}

}  // namespace

int main() {
    test_learns_repeated_transition();
    test_decay_prefers_recent();
    test_respects_out_cap();
    test_cold_and_empty();
    test_accuracy_measures_hits();
    std::printf("expert_predictor_test: %d checks\n", checks);
    if (failures != 0) {
        std::fprintf(stderr, "expert_predictor_test: %d failures\n", failures);
        return 1;
    }
    return 0;
}
