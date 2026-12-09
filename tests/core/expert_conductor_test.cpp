// tests/core/expert_conductor_test.cpp - the conductor that makes the expert brain drive the net-load system.
//
// The conductor owns no policy: it calls Brain::observe, preload_depth, plan_preloads and Brain::adapt at one
// point per routed layer, then fixes the order the engine will run.  This test pins the laws the engine wiring
// will rely on:
//
//   1. two next-layer views and no residents: preloads come back, value descending, depth <= n_views;
//   2. an expert already resident is not preloaded;
//   3. brain().tier_of reflects the observe (an expert routed repeatedly leaves Out);
//   4. two conductors fed the same tick stream with the same seed emit identical Action arrays;
//   5. every preload precedes every evict in the output;
//   6. no (layer, expert) appears as both kinds; the conflicting preload wins;
//   7. cap is respected: preloads + evicts <= cap;
//   8. a huge copy_ms clamps the depth to 4 and to n_views;
//   9. the per-step probability EWMA moves by alpha a hit and (1-alpha) a miss, and touches only routed experts;
//  10. the precision window decays before it adds;
//  11. the lead time bounds the live depth and precision cuts/raises it with hysteresis;
//  12. the per-step update allocates nothing and touches exactly n_used experts;
//  13. the budget never falls when mass, reader threads or lead time rise.
#include "experts/brain/conductor.hpp"

#include "experts/brain/preload.hpp"
#include "experts/brain/tiers.hpp"

#include "../lib/check.hpp"

#include <cstddef>
#include <cstdlib>
#include <new>

// Allocation accounting for the hot-path test: the per-step correction must allocate nothing.
namespace {
std::size_t g_allocations = 0;
}

void* operator new(std::size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using hyper::expert_brain::Action;
using hyper::expert_brain::ActKind;
using hyper::expert_brain::Conductor;
using hyper::expert_brain::LayerView;
using hyper::expert_brain::Sub;
using hyper::expert_brain::Tick;

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_near;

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

bool is_preload(const Action& a) { return a.kind == ActKind::Preload; }

bool is_evict(const Action& a) { return a.kind == ActKind::Evict; }

// 1. Two views, no residents: both preloaded, higher value first, depth never past the views given.
void test_two_views() {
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
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[8];
    const int n = c.step(t, out, 8);
    check_eq(n, 2, "two views planned");
    check(is_preload(out[0]) && is_preload(out[1]), "both actions are preloads");
    check(out[0].value > out[1].value, "value descending");
    check_eq(out[0].layer, 1, "nearer layer first at equal score");
    check_eq(out[0].expert, 4, "nearer layer expert");
    check_near(out[0].value, 0.9, 1e-5, "nearer value undiscounted");
    check_near(out[1].value, 0.45, 1e-5, "farther value halved by distance 2");
    check_eq(c.last_depth(), 2, "depth is the two views given");
    check(c.last_depth() <= t.n_views, "depth never exceeds the views given");
    check_eq(c.last_preloads(), 2, "two preloads counted");
    check_eq(c.last_evicts(), 0, "no evicts");
}

// 2. A resident expert is never preloaded.
void test_resident_skipped() {
    const int cand[] = {5};
    const float score[] = {0.9f};
    const LayerView views[] = {view(1, 1, cand, score, 1, 1, nullptr, 16)};

    unsigned char resident[8 * 16] = {0};
    resident[1 * 16 + 5] = 1;   // expert 5 of layer 1 is in a slot

    const int ids[] = {1};
    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.views = views;
    t.n_views = 1;
    t.resident = resident;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[8];
    check_eq(c.step(t, out, 8), 0, "resident expert is not planned");
    check_eq(c.last_preloads(), 0, "no preload for a resident expert");
}

// 3. The tier machine sees the observe: a repeatedly routed expert leaves Out.
void test_tier_reflects_observe() {
    const int ids[] = {5};
    Tick t;
    t.layer = 3;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[4];
    c.step(t, out, 4);
    check(c.brain().tier_of(3, 5) != Sub::Out, "repeated expert leaves Out");
    check_eq((long long) c.brain().tier_of(3, 5), (long long) Sub::Buffer, "first call lands in Buffer");
    c.step(t, out, 4);
    check_eq((long long) c.brain().tier_of(3, 5), (long long) Sub::Working, "second call lifts to Working");
}

// 4. Two conductors, same tick stream, same seed: identical Action arrays, field for field.
void test_determinism() {
    const int c1[] = {6};
    const float s1[] = {0.9f};
    const LayerView v1[] = {view(1, 1, c1, s1, 1, 1, nullptr, 16)};
    const int id1[] = {2};

    const int c2[] = {6, 7};
    const float s2[] = {0.8f, 0.7f};
    const LayerView v2[] = {view(1, 1, c2, s2, 1, 2, nullptr, 16)};
    const int id2[] = {3};

    const int c3[] = {8};
    const float s3[] = {0.9f};
    const int c4[] = {9};
    const float s4[] = {0.5f};
    const LayerView v3[] = {view(1, 1, c3, s3, 1, 1, nullptr, 16),
                            view(2, 2, c4, s4, 1, 1, nullptr, 16)};
    const int id3[] = {4};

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

    Tick t3 = t1;
    t3.ids = id3;
    t3.views = v3;
    t3.n_views = 2;

    const Tick* stream[] = {&t1, &t2, &t3};

    Conductor a(8, 16);
    Conductor b(8, 16);
    a.set_seed(12345ull);
    b.set_seed(12345ull);

    for (int s = 0; s < 3; ++s) {
        Action oa[16];
        Action ob[16];
        const int na = a.step(*stream[s], oa, 16);
        const int nb = b.step(*stream[s], ob, 16);
        check_eq(na, nb, "same action count");
        for (int i = 0; i < na; ++i) {
            check(oa[i].kind == ob[i].kind, "identical kind");
            check_eq(oa[i].layer, ob[i].layer, "identical layer");
            check_eq(oa[i].expert, ob[i].expert, "identical expert");
            check(oa[i].value == ob[i].value, "identical value");
            check_eq(oa[i].distance, ob[i].distance, "identical distance");
            check(oa[i].guessed == ob[i].guessed, "identical guessed");
        }
    }
}

// Put expert 2 of layer 0 into Buffer, so the next big tick can evict it.
void warm_expert(Conductor& c) {
    const int ids[] = {2};
    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.n_expert = 16;
    t.n_layer = 8;
    Action out[8];
    c.step(t, out, 8);
}

// 5. Every preload precedes every evict in the output.
void test_preloads_before_evicts() {
    Conductor c(8, 16);
    warm_expert(c);

    const int cand[] = {6};
    const float score[] = {0.9f};
    const LayerView views[] = {view(1, 1, cand, score, 1, 1, nullptr, 16)};
    const int ids[] = {1};

    Tick t;
    t.layer = 0;
    t.rows = 300;   // past the brain's window: expert 2 of layer 0 falls stale
    t.ids = ids;
    t.per_row = 1;
    t.views = views;
    t.n_views = 1;
    t.n_expert = 16;
    t.n_layer = 8;

    Action out[16];
    const int n = c.step(t, out, 16);
    check(n >= 2, "a preload and an evict in one tick");
    check_eq(c.last_preloads(), 1, "one preload");
    check_eq(c.last_evicts(), 1, "one evict");
    check(is_preload(out[0]), "preload first");

    bool seen_evict = false;
    for (int i = 0; i < n; ++i) {
        if (is_evict(out[i])) {
            seen_evict = true;
            check_eq(out[i].layer, 0, "the evict is layer 0");
            check_eq(out[i].expert, 2, "the evict is the stale expert 2");
        } else {
            check(!seen_evict, "no preload after an evict");
        }
    }
    check(seen_evict, "the evict is present");
}

// 6. No (layer, expert) appears as both kinds; the preload wins the conflict.
void test_no_conflict() {
    Conductor c(8, 16);
    warm_expert(c);

    // The next-layer view predicts the very expert the brain is about to evict.
    const int cand[] = {2};
    const float score[] = {0.9f};
    const LayerView views[] = {view(0, 1, cand, score, 1, 1, nullptr, 16)};
    const int ids[] = {1};

    Tick t;
    t.layer = 0;
    t.rows = 300;
    t.ids = ids;
    t.per_row = 1;
    t.views = views;
    t.n_views = 1;
    t.n_expert = 16;
    t.n_layer = 8;

    Action out[16];
    const int n = c.step(t, out, 16);
    check(c.last_preloads() >= 1, "the conflicting preload is kept");
    check_eq(c.last_evicts(), 0, "the conflicting evict is dropped");

    bool survived = false;
    for (int i = 0; i < n; ++i) {
        if (out[i].layer == 0 && out[i].expert == 2 && is_preload(out[i])) survived = true;
        for (int j = 0; j < i; ++j) {
            const bool same = out[i].layer == out[j].layer && out[i].expert == out[j].expert;
            check(!(same && out[i].kind != out[j].kind), "a key is never both kinds in one tick");
        }
    }
    check(survived, "the (0,2) preload survives");
}

// 7. The cap is respected: preloads + evicts <= cap.
void test_cap_respected() {
    const int cand[] = {6, 7, 8, 9};
    const float score[] = {0.9f, 0.8f, 0.7f, 0.6f};
    const int ids[] = {1};

    const int caps[] = {1, 2, 8};
    // The preloads are the four candidates; the evictions are however many the brain's adapt()
    // raises for the residents that fell below the floor, bounded by the cap. The total is not a
    // fixed number (it depends on the ladder), so the test pins the invariants: the cap holds, every
    // candidate that fits is preloaded, and the counters agree with the returned total.
    for (int k = 0; k < 3; ++k) {
        Conductor c(8, 16);
        warm_expert(c);

        const LayerView views[] = {view(1, 1, cand, score, 1, 4, nullptr, 16)};
        Tick t;
        t.layer = 0;
        t.rows = 300;
        t.ids = ids;
        t.per_row = 1;
        t.views = views;
        t.n_views = 1;
        t.n_expert = 16;
        t.n_layer = 8;

        Action out[16];
        const int n = c.step(t, out, caps[k]);
        check(n <= caps[k], "never more than the cap");
        check_eq(c.last_preloads(), caps[k] < 4 ? caps[k] : 4, "every candidate that fits is preloaded");
        check_eq(c.last_preloads() + c.last_evicts(), n, "counters match the returned total");
    }
}

// 8. A huge copy_ms clamps the depth to 4, and to the views given.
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
    t.copy_ms = 10.0;
    t.layer_ms = 0.25;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[8];

    t.n_views = 2;
    c.step(t, out, 8);
    check_eq(c.last_depth(), 2, "huge copy clamps to 4, then to the two views");

    t.n_views = 4;
    c.step(t, out, 8);
    check_eq(c.last_depth(), 4, "huge copy clamps to 4");
    check(c.last_depth() <= 4, "never past the hard cap");

    t.copy_ms = 0.0;
    c.step(t, out, 8);
    check_eq(c.last_depth(), 1, "no copy time is depth 1");
}

// 9. The per-step EWMA: two updates of a known value, and only the routed experts move.
void test_prob_ewma() {
    const int ids[] = {5};
    unsigned char resident[8 * 16] = {0};
    resident[0 * 16 + 5] = 1;   // expert 5 of layer 0 is resident

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.resident = resident;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[4];
    c.step(t, out, 4);
    check_near(c.brain().prob_of(0, 5), 1.0 / 64.0, 1e-6, "a hit moves the EWMA by alpha");

    resident[5] = 0;
    c.step(t, out, 4);
    check_near(c.brain().prob_of(0, 5), (63.0 / 64.0) * (1.0 / 64.0), 1e-6,
               "a miss pulls it down by (1 - alpha)");
    check_near(c.brain().prob_of(0, 6), 0.0, 1e-6, "an unrouted expert is untouched");
}

// 10. The precision window decays: one hit then one miss is 15/16 over (15/16 + 1).
void test_precision_window() {
    const int ids[] = {5};
    unsigned char resident[8 * 16] = {0};
    resident[5] = 1;

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 1;
    t.resident = resident;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[4];
    c.step(t, out, 4);
    check_near(c.brain().precision(), 1.0, 1e-6, "one hit of one prediction is precision 1");

    resident[5] = 0;
    c.step(t, out, 4);
    const double hit = 15.0 / 16.0;
    const double pred = 15.0 / 16.0 + 1.0;
    check_near(c.brain().precision(), hit / pred, 1e-6, "the window decays a layer before it adds");
}

// 11. The depth controller: the lead time bounds it, precision cuts and raises with hysteresis.
void test_depth_controller() {
    const int ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
    unsigned char resident[8 * 16] = {0};

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 8;
    t.resident = resident;
    t.n_expert = 16;
    t.n_layer = 8;
    t.layer_ms = 0.6;   // floor(0.6 / 0.25) = 2

    Conductor c(8, 16);
    Action out[16];
    c.step(t, out, 16);
    check_eq(c.live_depth(), 2, "the lead time bounds depth at 2");

    c.step(t, out, 16);
    check_eq(c.live_depth(), 1, "low precision cuts depth by one");

    for (int e = 0; e < 8; ++e) resident[e] = 1;
    for (int i = 0; i < 2; ++i) c.step(t, out, 16);
    const float mid = c.brain().precision();
    check(mid > 0.5f && mid < 0.8f, "mid precision lands in the hysteresis band");
    check_eq(c.live_depth(), 1, "hysteresis holds depth between the bands");

    for (int i = 0; i < 64; ++i) c.step(t, out, 16);
    check(c.brain().precision() > 0.8f, "precision rises with hits");
    check_eq(c.live_depth(), 2, "high precision raises depth to the lead bound");

    for (int i = 0; i < 64; ++i) c.step(t, out, 16);
    check_eq(c.live_depth(), 2, "depth never passes the lead bound");
}

// 12. The per-step update allocates nothing and touches exactly the routed experts.
void test_touches_only_routed() {
    const int ids[] = {0, 1, 2, 3, 4, 5, 6, 7};

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 8;
    t.n_expert = 16;
    t.n_layer = 8;

    Conductor c(8, 16);
    Action out[16];
    c.step(t, out, 16);   // settle any lazy state

    const std::size_t before = g_allocations;
    c.step(t, out, 16);
    const std::size_t after = g_allocations;

    check_eq((long long) (after - before), 0, "the per-step update allocates nothing");
    check_eq(c.brain().last_touched(), 8, "exactly the routed experts are touched");
    check_near(c.brain().prob_of(0, 9), 0.0, 1e-6, "an unrouted expert is untouched");
}

// 13. The budget never falls when mass, threads or lead time rise.
void test_budget_monotonic() {
    const int ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
    unsigned char resident[8 * 16];
    for (int i = 0; i < 8 * 16; ++i) resident[i] = 1;

    Tick t;
    t.layer = 0;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 8;
    t.resident = resident;
    t.n_expert = 16;
    t.n_layer = 8;
    t.layer_ms = 1.0;

    Conductor c(8, 16);
    Action out[16];
    c.set_reader_threads(16);
    c.step(t, out, 16);
    const int b0 = c.budget();
    check(b0 >= 0, "budget is never negative");

    for (int i = 0; i < 32; ++i) c.step(t, out, 16);
    const int b1 = c.budget();
    check(b1 >= b0, "more predicted mass never lowers the budget");

    const int b_many_threads = c.budget();
    c.set_reader_threads(1);
    const int b_one_thread = c.budget();
    check(b_many_threads >= b_one_thread, "more reader threads never lowers the budget");

    t.layer_ms = 0.25;
    c.step(t, out, 16);
    const int b_short_lead = c.budget();
    t.layer_ms = 1.0;
    c.step(t, out, 16);
    const int b_long_lead = c.budget();
    check(b_long_lead >= b_short_lead, "more lead time never lowers the budget");
}

}  // namespace

int main() {
    test_two_views();
    test_resident_skipped();
    test_tier_reflects_observe();
    test_determinism();
    test_preloads_before_evicts();
    test_no_conflict();
    test_cap_respected();
    test_depth_clamp();
    test_prob_ewma();
    test_precision_window();
    test_depth_controller();
    test_touches_only_routed();
    test_budget_monotonic();
    return hyper::test::report("expert_conductor_test");
}
