// dev/tests/engines/qwen4/host/cache_decay_test.cpp - the expert cache's generation-time decay arm.
//
// HYPER_QWEN4_CACHE_DECAY adds a 32-token decayed usage score to the expert brain and a re-rank cadence to the
// conductor.  This test pins the three promises that fail when the arm is reverted:
//   1. the score is monotone and forgets: a seeded expert untouched for a half-life falls below a fresh one;
//   2. a decay swap never evicts an expert the near layers are about to read;
//   3. with the arm off the old path is unchanged: no decay score, no swap action.
// Host only: no card, no model.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "experts/brain/conductor.hpp"
#include "experts/brain/tiers.hpp"

using hyper::expert_brain::Action;
using hyper::expert_brain::ActKind;
using hyper::expert_brain::Brain;
using hyper::expert_brain::Conductor;
using hyper::expert_brain::LayerView;
using hyper::expert_brain::Tick;

namespace {

// The constructor reads HYPER_QWEN4_CACHE_DECAY once; these drive that read in a test, then leave it unset.
void set_env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value != nullptr ? value : "");
#else
    if (value != nullptr)
        setenv(key, value, 1);
    else
        unsetenv(key);
#endif
}

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// 1. A seeded score decays monotonically, and a fresh use overtakes the forgotten one after a half-life.
void test_decay_forgets() {
    Brain b(1, 4);
    b.set_decay(true);
    check(b.decay_on(), "the arm reads as on once set");
    check(b.decay_half_life() == 32.f, "the half-life is the 32-token constant");

    const int one[1] = {1};
    b.observe_layer(0, one, 1, 1);
    const float seeded = b.decay_use(0, 1);
    check(seeded == 1.f, "one routed id seeds a score of 1");

    // advance(0) must not move it: the arm decays on written tokens only.
    b.advance(0);
    check(b.decay_use(0, 1) == seeded, "zero written tokens leave the score untouched");

    // One half-life later the seeded expert keeps half, and the decay is monotone.
    b.advance(32);
    const float half = b.decay_use(0, 1);
    check(half > 0.f && half < seeded, "a half-life lowers the score without dropping it");
    check(std::fabs(half - 0.5f * seeded) < 1e-4f, "32 tokens halve the score");
    b.advance(32);
    check(b.decay_use(0, 1) < half, "the decay is monotone across half-lives");

    // A fresh use on another expert is hotter than the forgotten one: the score remembers a window, not the run.
    const int two[1] = {2};
    b.observe_layer(0, two, 1, 1);
    check(b.decay_use(0, 2) > b.decay_use(0, 1), "a fresh use beats a forgotten one");
}

// A conductor armed at the 32-token cadence, one layer, four experts, expert 1 absent from the cache.
Conductor armed_conductor(Tick& t, LayerView& view, int* ids, int* cand, float* score, unsigned char* resident) {
    Conductor c(1, 4);
    c.set_cache_decay(true, 32);
    ids[0] = 0;                 // the current layer routed expert 0
    for (int i = 0; i < 16; ++i) cand[i] = 3;   // the next layer is about to read expert 3
    for (int i = 0; i < 16; ++i) score[i] = 1.f;
    resident[0] = 1;
    resident[1] = 0;            // expert 1 is outside: the preload candidate
    resident[2] = 1;
    resident[3] = 1;            // and it is the coldest resident, but it is about to be read
    view.layer = 0;
    view.distance = 1;
    view.cand = cand;
    view.score = score;
    view.rows = 16;
    view.per_row = 1;
    view.experts = 4;
    t = Tick{};
    t.layer = 0;
    t.per_row = 1;
    t.ids = ids;
    t.views = &view;
    t.n_views = 1;
    t.resident = resident;
    t.copy_ms = 0.146;
    t.layer_ms = 0.250;
    t.n_expert = 4;
    t.n_layer = 1;
    return c;
}

// 2. At the cadence the coldest resident is swapped for the hottest absent expert, unless it is about to be
//    read; expert 3 is the coldest resident and the view's candidate, so it must never be the victim.
void test_guard_protects_upcoming_read() {
    Tick t;
    LayerView view;
    int ids[16] = {};
    int cand[16] = {};
    float score[16] = {};
    unsigned char resident[4] = {};
    Conductor c = armed_conductor(t, view, ids, cand, score, resident);

    // Half a cadence: nothing swaps yet.
    t.rows = 16;
    Action out[8];
    int n = c.step(t, out, 8);
    for (int i = 0; i < n; ++i) check(out[i].kind != ActKind::Evict, "no swap before the cadence");

    // Seed expert 1 hotter than anything resident.  rows = 0 leaves the conductor clock where it is.
    int hot_ids[64];
    for (int i = 0; i < 64; ++i) hot_ids[i] = 1;
    c.brain().observe_layer(0, hot_ids, 64, 0);

    // The other half of the cadence: the round runs.
    t.rows = 16;
    n = c.step(t, out, 8);
    bool preloaded = false, evicted = false, evicted_read = false;
    for (int i = 0; i < n; ++i) {
        if (out[i].kind == ActKind::Preload && out[i].expert == 1) preloaded = true;
        if (out[i].kind == ActKind::Evict) {
            evicted = true;
            if (out[i].expert == 3) evicted_read = true;
        }
    }
    check(preloaded, "the hottest absent expert is preloaded at the cadence");
    check(evicted && !evicted_read, "a swap never evicts an expert the near layer is about to read");
}

// 3. The control arm: no decay score, and no swap action at the same cadence.
void test_off_is_todays_behaviour() {
    Brain b(1, 4);
    const int one[1] = {1};
    b.observe_layer(0, one, 1, 1);
    b.advance(32);
    check(!b.decay_on(), "a default-constructed Brain keeps no score");
    check(b.decay_use(0, 1) == 0.f, "no score is kept while the brain's decay is off");

    Tick t;
    LayerView view;
    int ids[16] = {};
    int cand[16] = {};
    float score[16] = {};
    unsigned char resident[4] = {};
    Conductor c = armed_conductor(t, view, ids, cand, score, resident);
    c.set_cache_decay(false, 32);   // the control arm on the same geometry
    t.rows = 32;
    Action out[8];
    const int n = c.step(t, out, 8);
    for (int i = 0; i < n; ++i) check(out[i].kind != ActKind::Evict, "the control arm makes no swap");
}

// 4. The environment rule the constructor owns: the decay is on unless the value is an explicit off word.
void test_env_default() {
    set_env("HYPER_QWEN4_CACHE_DECAY", nullptr);
    {
        Conductor c(1, 4);
        check(c.cache_decay_on(), "unset HYPER_QWEN4_CACHE_DECAY -> the decay is on (default)");
    }
    set_env("HYPER_QWEN4_CACHE_DECAY", "");
    {
        Conductor c(1, 4);
        check(c.cache_decay_on(), "empty HYPER_QWEN4_CACHE_DECAY -> the decay is on (default)");
    }
    set_env("HYPER_QWEN4_CACHE_DECAY", "0");
    {
        Conductor c(1, 4);
        check(!c.cache_decay_on(), "HYPER_QWEN4_CACHE_DECAY=0 -> the control arm");
    }
    set_env("HYPER_QWEN4_CACHE_DECAY", "off");
    {
        Conductor c(1, 4);
        check(!c.cache_decay_on(), "HYPER_QWEN4_CACHE_DECAY=off -> the control arm");
    }
    set_env("HYPER_QWEN4_CACHE_DECAY", "1");
    {
        Conductor c(1, 4);
        check(c.cache_decay_on(), "HYPER_QWEN4_CACHE_DECAY=1 -> the decay");
    }
    set_env("HYPER_QWEN4_CACHE_DECAY", nullptr);
}

}  // namespace

int main() {
    test_decay_forgets();
    test_guard_protects_upcoming_read();
    test_off_is_todays_behaviour();
    test_env_default();
    if (failures == 0) {
        std::fprintf(stderr, "cache_decay_test: ok\n");
        return 0;
    }
    std::fprintf(stderr, "cache_decay_test: %d failure(s)\n", failures);
    return 1;
}
