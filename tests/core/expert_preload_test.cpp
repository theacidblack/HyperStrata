// tests/core/expert_preload_test.cpp - the multi-layer expert preload planner, as pure logic.
//
// The planner is a decision layer over predicted routing: no CUDA, no Engine, no model, no I/O, no allocation.
// This test pins the laws the engine wiring will rely on:
//
//   1. two layers both planned, the nearer (discounted less) one first;
//   2. an expert already resident is never picked;
//   3. a duplicate (layer, expert) across rows appears once, with the summed per-row-capped score;
//   4. the cap is respected exactly;
//   5. at equal score a nearer layer outranks a farther one;
//   6. two calls produce identical Pick arrays, field for field;
//   7. preload_depth is ceil(copy / layer) + 1 clamped to [1, 4];
//   8. retain_stable keeps a prev pick still in the candidates and drops one that is gone.
#include "experts/brain/preload.hpp"

#include "../lib/check.hpp"

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_near;
using hyper::expert_brain::LayerView;
using hyper::expert_brain::Pick;
using hyper::expert_brain::plan_preloads;
using hyper::expert_brain::preload_depth;
using hyper::expert_brain::retain_stable;

LayerView make_view(int layer, int distance, const int* cand, const float* score, int rows, int per_row,
                    const unsigned char* resident, int experts) {
    LayerView v;
    v.layer = layer;
    v.distance = distance;
    v.cand = cand;
    v.score = score;
    v.rows = rows;
    v.per_row = per_row;
    v.resident = resident;
    v.experts = experts;
    return v;
}

// 1. Two layers, each with one expert scoring 0.9 on two rows.  Both are planned, layer 1 first.
void test_two_layers() {
    const int c1[] = {5, 5};
    const float s1[] = {0.9f, 0.9f};
    const int c2[] = {7, 7};
    const float s2[] = {0.9f, 0.9f};
    const LayerView views[] = {make_view(1, 1, c1, s1, 2, 1, nullptr, 8),
                               make_view(2, 2, c2, s2, 2, 1, nullptr, 8)};
    Pick out[4];
    const int n = plan_preloads(views, 2, 4, out);
    check_eq(n, 2, "two layers planned");
    check_eq(out[0].layer, 1, "nearer layer first");
    check_eq(out[0].expert, 5, "nearer layer expert");
    check_near(out[0].value, 1.8, 1e-5, "nearer layer value 2 * 0.9");
    check_eq(out[1].layer, 2, "farther layer second");
    check_eq(out[1].expert, 7, "farther layer expert");
    check_near(out[1].value, 0.9, 1e-5, "farther layer value 1.8 / 2");
}

// 2. A resident expert is never picked.
void test_resident_skipped() {
    const int cand[] = {5};
    const float score[] = {0.9f};
    const unsigned char resident[8] = {0, 0, 0, 0, 0, 1, 0, 0};   // expert 5 is in a slot
    const LayerView views[] = {make_view(1, 1, cand, score, 1, 1, resident, 8)};
    Pick out[4];
    check_eq(plan_preloads(views, 1, 4, out), 0, "resident expert is not planned");
}

// 3. A duplicate across rows is one pick with the summed, per-row-capped score.
void test_dedup_and_cap() {
    // expert 3 on two rows at 0.9 each: value 1.8, one pick.
    const int cand[] = {3, 3};
    const float score[] = {0.9f, 0.9f};
    const LayerView views[] = {make_view(1, 1, cand, score, 2, 1, nullptr, 8)};
    Pick out[4];
    int n = plan_preloads(views, 1, 4, out);
    check_eq(n, 1, "duplicate appears once");
    check_eq(out[0].expert, 3, "duplicate expert id");
    check_near(out[0].value, 1.8, 1e-5, "duplicate value is summed");

    // one row, expert 3 twice at 0.8 and 0.7: the row sum 1.5 is capped at 1.0.
    const int cand2[] = {3, 3};
    const float score2[] = {0.8f, 0.7f};
    const LayerView views2[] = {make_view(1, 1, cand2, score2, 1, 2, nullptr, 8)};
    Pick out2[4];
    n = plan_preloads(views2, 1, 4, out2);
    check_eq(n, 1, "row duplicate appears once");
    check_near(out2[0].value, 1.0, 1e-5, "row summed score capped at 1.0");
}

// 4. The cap is respected exactly.
void test_cap_respected() {
    const int cand[] = {1, 2, 3};
    const float score[] = {0.9f, 0.8f, 0.7f};
    const LayerView views[] = {make_view(1, 1, cand, score, 1, 3, nullptr, 8)};
    Pick out[4];
    check_eq(plan_preloads(views, 1, 2, out), 2, "cap 2 writes two");
    check_eq(plan_preloads(views, 1, 1, out), 1, "cap 1 writes one");
    check_eq(plan_preloads(views, 1, 0, out), 0, "cap 0 writes none");
}

// 5. At equal score a nearer layer outranks a farther one.
void test_distance_discount() {
    const int c1[] = {2};
    const float s1[] = {0.6f};
    const int c3[] = {4};
    const float s3[] = {0.6f};
    const LayerView views[] = {make_view(1, 1, c1, s1, 1, 1, nullptr, 8),
                               make_view(3, 3, c3, s3, 1, 1, nullptr, 8)};
    Pick out[4];
    const int n = plan_preloads(views, 2, 4, out);
    check_eq(n, 2, "both distance candidates planned");
    check_eq(out[0].layer, 1, "nearer layer outranks farther at equal score");
    check_near(out[0].value, 0.6, 1e-5, "nearer value undiscounted");
    check_near(out[1].value, 0.2, 1e-5, "farther value divided by 3");
}

// 6. Two calls give identical Pick arrays.
void test_determinism() {
    const int c1[] = {5, 6};
    const float s1[] = {0.5f, 0.5f};
    const int c2[] = {6, 7};
    const float s2[] = {0.5f, 0.5f};
    const LayerView views[] = {make_view(2, 2, c1, s1, 1, 2, nullptr, 8),
                               make_view(1, 1, c2, s2, 1, 2, nullptr, 8)};
    Pick a[4];
    Pick b[4];
    const int na = plan_preloads(views, 2, 4, a);
    const int nb = plan_preloads(views, 2, 4, b);
    check_eq(na, nb, "same count on two calls");
    for (int i = 0; i < na; ++i) {
        check_eq(a[i].layer, b[i].layer, "identical layer");
        check_eq(a[i].expert, b[i].expert, "identical expert");
        check_eq(a[i].distance, b[i].distance, "identical distance");
        check(a[i].value == b[i].value, "identical value");
    }
}

// 7. depth = ceil(copy / layer) + 1, clamped to [1, 4].
void test_depth() {
    check_eq(preload_depth(1.0, 0.25), 4, "1.0 / 0.25 -> 5 clamped to 4");
    check_eq(preload_depth(0.1, 0.25), 2, "0.1 / 0.25 -> 1 then +1");
    check_eq(preload_depth(0.0, 0.25), 1, "zero copy time -> 1");
    check_eq(preload_depth(0.25, 0.25), 2, "exact one layer -> 2");
    check_eq(preload_depth(0.01, 0.25), 2, "tiny copy: ceil(0.04)+1 = 2");
}

// 8. retain_stable keeps a wanted prev pick and drops one no longer predicted.
void test_retain_stable() {
    const int cand[] = {5, 9};
    const float score[] = {0.9f, 0.4f};
    const LayerView views[] = {make_view(1, 1, cand, score, 1, 2, nullptr, 16)};

    Pick prev[4];
    prev[0].layer = 1;
    prev[0].expert = 5;   // still a candidate
    prev[0].value = 0.9f;
    prev[0].distance = 1;
    prev[1].layer = 1;
    prev[1].expert = 3;   // no longer a candidate
    prev[1].value = 0.5f;
    prev[1].distance = 1;
    prev[2].layer = 2;
    prev[2].expert = 5;   // right expert, wrong layer
    prev[2].value = 0.5f;
    prev[2].distance = 2;

    const int kept = retain_stable(prev, 3, views, 1);
    check_eq(kept, 1, "only the still-wanted pick survives");
    check_eq(prev[0].layer, 1, "survivor layer");
    check_eq(prev[0].expert, 5, "survivor expert");
}

}  // namespace

int main() {
    test_two_layers();
    test_resident_skipped();
    test_dedup_and_cap();
    test_cap_respected();
    test_distance_discount();
    test_determinism();
    test_depth();
    test_retain_stable();
    return hyper::test::report("expert_preload_test");
}
