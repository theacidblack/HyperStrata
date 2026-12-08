// tests/core/expert_tiers_test.cpp - the expert C/W/B/P residency state machine, as pure logic.
//
// The expert brain is a state machine over the routing stream: no CUDA, no Engine, no model, no I/O, no
// allocation on the hot path.  This test pins the eight laws a replay depends on:
//
//   1. a fresh brain reports every expert Out and a zero clock;
//   2. repeated hits promote an expert out of Out (Buffer, then Working);
//   3. predict() installs a probation set, a hit lifts it to Buffer, and no hit after probation returns the set
//      to Out as a whole;
//   4. a Corpus expert with no hits demotes exactly one level per window;
//   5. a low-score resident with no hit this pass carries an eviction intent;
//   6. explore_share 0.10 over 100 candidates yields exactly 10 exploration decisions;
//   7. two brains fed the same stream and seed produce identical Decision arrays, field for field;
//   8. the same, with the default seed and no set_seed call.
#include "experts/brain/tiers.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_text;
using hyper::expert_brain::Brain;
using hyper::expert_brain::Decision;
using hyper::expert_brain::Sub;
using hyper::expert_brain::Weights;

// Run one adaptation pass and collect every decision it wrote, in order.
std::vector<Decision> adapt_all(Brain& b) {
    Decision buf[512];
    const int n = b.adapt(buf, 512);
    return std::vector<Decision>(buf, buf + n);
}

const Decision* find_dec(const std::vector<Decision>& v, int layer, int expert) {
    for (const Decision& d : v)
        if (d.layer == layer && d.expert == expert) return &d;
    return nullptr;
}

int explore_count(const std::vector<Decision>& v) {
    int n = 0;
    for (const Decision& d : v)
        if (d.explore) ++n;
    return n;
}

// Drive one expert to Corpus through the documented promotion ladder, then stop.  Returns after the expert
// reads Corpus from tier_of(), or after a bounded number of passes so a broken ladder cannot spin forever.
void drive_to_corpus(Brain& b, int id) {
    for (int i = 0; i < 12 && b.tier_of(0, id) != Sub::Corpus; ++i) {
        b.observe(0, &id, 1, 1);
        adapt_all(b);
    }
}

// A fixed observe/predict/adapt stream, replayed to compare two brains bit for bit.
std::vector<Decision> run_stream(unsigned long long seed, bool set) {
    Brain b(3, 16);
    if (set) b.set_seed(seed);
    std::vector<Decision> all;
    const int a[4] = {1, 2, 5, 9};
    const int c[3] = {3, 7, 12};
    b.predict(0, a, 4);
    b.observe(0, a, 4, 2);
    b.observe(1, c, 3, 2);
    b.observe(2, a, 4, 2);
    for (Decision& d : adapt_all(b)) all.push_back(d);
    b.observe(0, a, 4, 1);
    b.observe(1, c, 3, 1);
    b.observe(2, c, 3, 1);
    for (Decision& d : adapt_all(b)) all.push_back(d);
    const int d2[2] = {4, 6};
    b.predict(1, d2, 2);
    b.observe(0, a, 4, 3);
    b.observe(1, d2, 2, 3);
    b.observe(2, a, 4, 3);
    for (Decision& d : adapt_all(b)) all.push_back(d);
    return all;
}

bool same_decisions(const std::vector<Decision>& x, const std::vector<Decision>& y) {
    if (x.size() != y.size()) return false;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const Decision& a = x[i];
        const Decision& b = y[i];
        if (a.layer != b.layer) return false;
        if (a.expert != b.expert) return false;
        if (a.tier != b.tier) return false;
        if (a.score != b.score) return false;
        if (a.load != b.load) return false;
        if (a.evict != b.evict) return false;
        if (a.explore != b.explore) return false;
    }
    return true;
}

// 1. a fresh brain is empty of residents, has a zero clock and names itself.
void test_fresh() {
    Brain b(4, 16);
    check_eq((long long) b.clock(), 0, "fresh clock is zero");
    bool all_out = true;
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 16; ++e)
            if (b.tier_of(l, e) != Sub::Out) all_out = false;
    check(all_out, "every expert starts Out");
    check_text(std::string(b.name()), "brain", "name is brain");
}

// 2. three hits promote the expert out of Out: Buffer first, then Working.
void test_promote() {
    Brain b(1, 8);
    const int id = 3;
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Buffer, "first hit promotes Out -> Buffer");
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Working, "second hit promotes Buffer -> Working");
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Working, "third hit keeps the Working expert");
}

// 3. predict() installs a probation set; a hit lifts it to Buffer, a stale set returns to Out as a whole.
void test_predict() {
    Weights w;
    w.probation = 10;
    Brain b(2, 8, w);
    const int set[2] = {1, 2};
    b.predict(0, set, 2);
    check(b.tier_of(0, 1) == Sub::Predict, "predict puts id 1 in Predict");
    check(b.tier_of(0, 2) == Sub::Predict, "predict puts id 2 in Predict");
    const int hit = 1;
    b.observe(0, &hit, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, 1) == Sub::Buffer, "a hit lifts the predicted expert to Buffer");
    check(b.tier_of(0, 2) == Sub::Predict, "an unused prediction stays on probation before its window");

    Brain b2(2, 8, w);
    b2.predict(0, set, 2);
    b2.observe(0, nullptr, 0, 11);   // advance past the probation with no hit
    adapt_all(b2);
    check(b2.tier_of(0, 1) == Sub::Out, "stale prediction 1 returns to Out");
    check(b2.tier_of(0, 2) == Sub::Out, "stale prediction 2 returns to Out as a whole");
}

// 4. a Corpus expert with no hits demotes one level only: Corpus -> Working, never Corpus -> Out.
void test_corpus_demote() {
    Brain b(1, 8);
    const int id = 5;
    drive_to_corpus(b, id);
    check(b.tier_of(0, id) == Sub::Corpus, "the ladder reaches Corpus");
    b.observe(0, nullptr, 0, 300);   // a full window with no hit
    const std::vector<Decision> d = adapt_all(b);
    check(b.tier_of(0, id) == Sub::Working, "Corpus demotes to Working, not Out");
    const Decision* rec = find_dec(d, 0, id);
    check(rec != nullptr && rec->tier == Sub::Working, "the demotion is reported at Working");
}

// 5. a low-score resident with no hit this pass carries an eviction intent.
void test_evict() {
    Brain b(1, 8);
    const int resident = 0;
    b.observe(0, &resident, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, resident) == Sub::Buffer, "the resident starts in Buffer");
    const int other = 1;
    for (int i = 0; i < 12; ++i) b.observe(0, &other, 1, 1);  // raise the layer's visits, leave the resident cold
    const std::vector<Decision> d = adapt_all(b);
    const Decision* rec = find_dec(d, 0, resident);
    check(rec != nullptr && rec->evict, "the cold resident carries an eviction intent");
    check(rec != nullptr && !rec->load, "a cold resident is not marked to load");
}

// 6. explore_share 0.10 over 100 candidates yields exactly 10 exploration decisions.
void test_explore() {
    Weights w;
    w.probation = 8;
    w.explore_share = 0.10f;
    Brain b(1, 100, w);
    for (int e = 0; e < 100; ++e) b.observe(0, &e, 1, 1);
    adapt_all(b);                                  // all 100 land in Buffer
    b.observe(0, nullptr, 0, 1000);                // a full window with no hits
    adapt_all(b);                                  // all 100 drop to Out, dirty this pass
    const std::vector<Decision> d = adapt_all(b);  // now 100 clean Out candidates for exploration
    check_eq((long long) explore_count(d), 10, "10 percent of 100 candidates is 10 explores");
    int predict = 0;
    for (const Decision& x : d)
        if (x.explore && x.tier == Sub::Predict) ++predict;
    check_eq((long long) predict, 10, "every exploration decision is placed in Predict");
}

// 7 and 8. replay: same stream and seed give identical decisions.
void test_replay() {
    const std::vector<Decision> a = run_stream(0x1234567ull, true);
    const std::vector<Decision> b = run_stream(0x1234567ull, true);
    check(!a.empty(), "the replay stream produces decisions");
    check(same_decisions(a, b), "same stream and seed => identical decisions");

    const std::vector<Decision> c = run_stream(0ull, false);
    const std::vector<Decision> d = run_stream(0ull, false);
    check(!c.empty(), "the default-seed stream produces decisions");
    check(same_decisions(c, d), "same stream and default seed => identical decisions");
}

}  // namespace

int main() {
    test_fresh();
    test_promote();
    test_predict();
    test_corpus_demote();
    test_evict();
    test_explore();
    test_replay();
    return hyper::test::report("expert_tiers_test");
}
