// tests/core/expert_brain_wiring_test.cpp - the contract the engine's conductor wiring depends on.
//
// The engine builds a Conductor once and calls step() at one decision point per routed layer.  This test pins the
// facts that wiring relies on, without linking engine.cpp:
//
//   1. two views at copy 0.146 / layer 0.250 give depth 2 (ceil(0.146/0.250) + 1);
//   2. four views at a 1.0 ms copy clamp the depth to 4, and it never exceeds the views given;
//   3. a tick with no evictable residents yields only Preload actions, and every action's layer is in [0, n_layer);
//   4. the same tick stream and the same seed give identical Action arrays, field for field.
#include "experts/brain/conductor.hpp"

#include "experts/brain/preload.hpp"
#include "experts/brain/tiers.hpp"

#include "../lib/check.hpp"

namespace {

using hyper::expert_brain::Action;
using hyper::expert_brain::ActKind;
using hyper::expert_brain::Conductor;
using hyper::expert_brain::LayerView;
using hyper::expert_brain::Tick;

using hyper::test::check;
using hyper::test::check_eq;

LayerView view(int layer, int distance, const int* cand, const float* score, int rows, int per_row,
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

// 1. Two views, the measured timing constants: depth is ceil(0.146 / 0.250) + 1 = 2.
void test_depth_two_views() {
    const int c1[] = {4};
    const float s1[] = {0.9f};
    const int c2[] = {7};
    const float s2[] = {0.9f};
    const LayerView views[] = {view(1, 1, c1, s1, 1, 1, nullptr, 16),
                               view(2, 2, c2, s2, 1, 1, nullptr, 16)};
    const int ids[] = {1};

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.views = views;
    t.n_views = 2;
    t.copy_ms = 0.146;   // the measured one-expert H2D estimate the engine passes
    t.layer_ms = 0.250;  // one layer's compute estimate
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[8];
    c.step(t, out, 8);
    check_eq(c.last_depth(), 2, "copy 0.146 / layer 0.250 gives depth 2");
    check(c.last_depth() <= t.n_views, "depth never exceeds the views given");
}

// 2. Four views and a 1.0 ms copy: depth clamps to 4 and never exceeds n_views.
void test_depth_clamp() {
    const int ea[] = {1};
    const float sa[] = {0.5f};
    const int eb[] = {2};
    const float sb[] = {0.5f};
    const int ec[] = {3};
    const float sc[] = {0.5f};
    const int ed[] = {4};
    const float sd[] = {0.5f};
    const LayerView views[] = {view(1, 1, ea, sa, 1, 1, nullptr, 16),
                               view(2, 2, eb, sb, 1, 1, nullptr, 16),
                               view(3, 3, ec, sc, 1, 1, nullptr, 16),
                               view(4, 4, ed, sd, 1, 1, nullptr, 16)};
    const int ids[] = {0};

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.views = views;
    t.copy_ms = 1.0;
    t.layer_ms = 0.25;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[8];
    t.n_views = 4;
    c.step(t, out, 8);
    check_eq(c.last_depth(), 4, "a 1.0 ms copy clamps to depth 4");
    check(c.last_depth() <= t.n_views, "depth never exceeds the four views given");

    t.n_views = 2;
    c.step(t, out, 8);
    check_eq(c.last_depth(), 2, "depth clamps down to the two views given");
    check(c.last_depth() <= t.n_views, "depth never exceeds the two views given");
}

// 3. No evictions: only Preload actions, and every layer named is within n_layer.
void test_only_preloads_in_range() {
    const int c1[] = {2, 3};
    const float s1[] = {0.9f, 0.6f};
    const int c2[] = {5};
    const float s2[] = {0.8f};
    const LayerView views[] = {view(1, 1, c1, s1, 1, 2, nullptr, 16),
                               view(2, 2, c2, s2, 1, 1, nullptr, 16)};
    const int ids[] = {1};

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.views = views;
    t.n_views = 2;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[16];
    const int n = c.step(t, out, 16);
    check(n > 0, "a tick with candidates plans something");
    check_eq(c.last_evicts(), 0, "no evictions at this point");
    for (int i = 0; i < n; ++i) {
        check(out[i].kind == ActKind::Preload, "every action is a preload");
        check(out[i].layer >= 0 && out[i].layer < t.n_layer, "every action's layer is within n_layer");
    }
}

// 4. Same tick stream and same seed: identical Action arrays, field for field.
void test_determinism() {
    const int c1[] = {6};
    const float s1[] = {0.9f};
    const LayerView v1[] = {view(1, 1, c1, s1, 1, 1, nullptr, 16)};
    const int id1[] = {2};

    const int c2[] = {6, 7};
    const float s2[] = {0.8f, 0.7f};
    const LayerView v2[] = {view(1, 1, c2, s2, 1, 2, nullptr, 16)};
    // rows (300) * per_row (1) ids, as a real tick carries; one element here would read out of bounds.
    int id2[300];
    for (int i = 0; i < 300; ++i) id2[i] = (i % 5 == 0) ? 3 : (i % 7);

    Tick t1;
    t1.layer = 0;
    t1.rows = 1;
    t1.ids = id1;
    t1.per_row = 1;
    t1.views = v1;
    t1.n_views = 1;
    t1.n_expert = 16;
    t1.n_layer = 8;

    Tick t2 = t1;
    t2.rows = 300;
    t2.ids = id2;
    t2.views = v2;

    const Tick* stream[] = {&t1, &t2};

    // A fresh pair per tick: same tick, same seed, no state carried from an earlier step. Compare only the valid
    // prefix of both arrays, and require the counts to match first; a count or order difference is a finding, not
    // a comparison artifact, so both arrays are printed when one differs.
    for (int s = 0; s < 2; ++s) {
        Conductor a(8, 16);
        Conductor b(8, 16);
        a.set_seed(12345ull);
        b.set_seed(12345ull);
        Action oa[16];
        Action ob[16];
        const int na = a.step(*stream[s], oa, 16);
        const int nb = b.step(*stream[s], ob, 16);
        check_eq(na, nb, "same action count");
        if (na != nb) {
            std::fprintf(stderr, "  FINDING: tick %d gave %d actions in a and %d in b\n", s, na, nb);
            for (int i = 0; i < na; ++i)
                std::fprintf(stderr, "    a[%d] kind=%d layer=%d expert=%d value=%.9g dist=%d guessed=%d\n", i,
                             (int) oa[i].kind, oa[i].layer, oa[i].expert, oa[i].value, oa[i].distance,
                             (int) oa[i].guessed);
            for (int i = 0; i < nb; ++i)
                std::fprintf(stderr, "    b[%d] kind=%d layer=%d expert=%d value=%.9g dist=%d guessed=%d\n", i,
                             (int) ob[i].kind, ob[i].layer, ob[i].expert, ob[i].value, ob[i].distance,
                             (int) ob[i].guessed);
        }
        const int n = na < nb ? na : nb;
        for (int i = 0; i < n; ++i) {
            check(oa[i].kind == ob[i].kind, "identical kind");
            check_eq(oa[i].layer, ob[i].layer, "identical layer");
            check_eq(oa[i].expert, ob[i].expert, "identical expert");
            check(oa[i].value == ob[i].value, "identical value");
            check_eq(oa[i].distance, ob[i].distance, "identical distance");
            check(oa[i].guessed == ob[i].guessed, "identical guessed");
        }
    }
}

}  // namespace

int main() {
    test_depth_two_views();
    test_depth_clamp();
    test_only_preloads_in_range();
    test_determinism();
    return hyper::test::report("expert_brain_wiring_test");
}
