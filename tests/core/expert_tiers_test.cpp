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
using hyper::expert_brain::ObservedRow;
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

// 9. The C/W/B/P ladder (T103-T105): a hit promotes exactly one level, a miss demotes one level, floored at B.
void test_tiered_ladder() {
    Weights w;
    w.probation = 10;
    Brain b(1, 8, w);
    b.set_enabled(true);
    const int id = 3;
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Buffer, "hit promotes Out -> B");
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Working, "hit promotes B -> W");
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Corpus, "hit promotes W -> C");

    b.observe(0, nullptr, 0, 11);   // a full window with no hit
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Working, "miss demotes C -> W, not C -> B");
    b.observe(0, nullptr, 0, 11);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Buffer, "miss demotes W -> B");
    b.observe(0, nullptr, 0, 11);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Buffer, "miss is floored at B, never Out");
}

// 10. A missed prediction set is replaced as a whole (T106): under half its expected hits drops every member,
// while a set that reaches half keeps the hit members and expires the rest.
void test_prediction_set_whole() {
    Weights w;
    w.probation = 10;

    Brain miss(1, 8, w);
    miss.set_enabled(true);
    const int set[4] = {1, 2, 3, 4};
    miss.predict(0, set, 4);
    const int one_hit = 1;
    miss.observe(0, &one_hit, 1, 1);      // 1 hit of 4, under half
    miss.observe(0, nullptr, 0, 11);      // past the promise window
    adapt_all(miss);
    for (int k = 0; k < 4; ++k)
        check(miss.tier_of(0, set[k]) == Sub::Out, "under half drops the whole set, even the hit member");

    Brain keep(1, 8, w);
    keep.set_enabled(true);
    const int half[2] = {1, 2};
    keep.predict(0, set, 4);
    keep.observe(0, half, 2, 1);          // 2 hits of 4, at half
    keep.observe(0, nullptr, 0, 11);
    adapt_all(keep);
    check(keep.tier_of(0, 1) == Sub::Buffer, "a set at half keeps its hit members");
    check(keep.tier_of(0, 2) == Sub::Buffer, "a set at half keeps every hit member");
    check(keep.tier_of(0, 3) == Sub::Out, "an unhit member of a kept set expires alone");
    check(keep.tier_of(0, 4) == Sub::Out, "the second unhit member expires alone");
}

// 11. The UCB share is 5 percent by default and the choice is deterministic from the stored seed (T107).
void test_explore_default() {
    Weights w;
    w.probation = 8;
    Brain a(1, 100, w);
    Brain b(1, 100, w);
    a.set_enabled(true);
    b.set_enabled(true);
    a.set_seed(424242ull);
    b.set_seed(424242ull);
    check_near(a.explore_share(), 0.05, 1e-6, "the default exploration share is 5 percent");
    check_eq((long long) a.seed(), (long long) b.seed(), "same seed before the stream");

    int set[100];
    for (int e = 0; e < 100; ++e) set[e] = e;
    a.predict(0, set, 100);
    b.predict(0, set, 100);
    a.observe(0, nullptr, 0, 9);          // expire the zero-hit set as a whole
    b.observe(0, nullptr, 0, 9);
    const std::vector<Decision> da = adapt_all(a);
    const std::vector<Decision> db = adapt_all(b);
    check_eq((long long) explore_count(da), 5, "5 percent of 100 candidates is 5 explores");
    check_eq((long long) explore_count(db), 5, "the second brain explores the same count");
    check_eq((long long) a.seed(), (long long) b.seed(), "the same stream advances the seed identically");
    bool same = true;
    for (std::size_t i = 0; i < da.size(); ++i) {
        if (da[i].explore != db[i].explore) same = false;
        if (da[i].layer != db[i].layer || da[i].expert != db[i].expert) same = false;
    }
    check(same, "the exploration choice is deterministic from the stored seed");
}

// 12. An in-flight prefetch ranks above C and is never demoted or evicted (T108).
void test_in_flight() {
    Weights w;
    w.probation = 10;
    Brain b(1, 8, w);
    b.set_enabled(true);
    const int id = 2;
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    b.observe(0, &id, 1, 1);
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Corpus, "the expert reaches C");
    check_eq((long long) b.priority_of(0, id), 4, "C ranks 4");
    check(!b.in_flight(0, id, b.clock()), "nothing is in flight yet");

    const long long until = b.clock() + 100000;
    b.mark_in_flight(0, id, until);
    check(b.in_flight(0, id, b.clock()), "the prefetch is in flight");
    check_eq((long long) b.priority_of(0, id), 5, "an in-flight prefetch outranks C");
    check_eq((long long) b.priority_of(0, 7), 0, "an unseen expert still ranks Out");

    b.observe(0, nullptr, 0, 1000);       // a long window with no hit
    adapt_all(b);
    check(b.tier_of(0, id) == Sub::Corpus, "an in-flight prefetch is not demoted");
    check(!b.in_flight(0, id, until), "the mark expires at its epoch");
}

// 13. The layer bias is monotone, positive early and negative late (T109); zero while the arm is off.
void test_layer_bias() {
    Brain off(8, 16);
    check_near(off.layer_bias(0), 0.0, 1e-6, "the arm off leaves the bias at its default");
    check_eq((long long) off.priority_of(0, 0), 0, "the arm off leaves priority at its default");

    Brain b(8, 16);
    b.set_enabled(true);
    check(b.layer_bias(0) > 0.f, "an early layer keeps resident");
    check(b.layer_bias(7) < 0.f, "a late layer prefers prefetch");
    bool monotone = true;
    for (int l = 0; l + 1 < 8; ++l)
        if (!(b.layer_bias(l) >= b.layer_bias(l + 1))) monotone = false;
    check(monotone, "the bias is monotone in the layer index");
}

std::vector<ObservedRow> make_replay_stream() {
    std::vector<ObservedRow> rows;
    ObservedRow r;
    r.layer = 0;
    r.rows = 2;
    r.predict = {1, 3, 5};
    r.ids = {1, 3};
    r.adapt = true;
    rows.push_back(r);

    ObservedRow a;
    a.layer = 1;
    a.rows = 2;
    a.ids = {2, 4, 6};
    a.adapt = true;
    rows.push_back(a);

    ObservedRow c;
    c.layer = 2;
    c.rows = 2;
    c.ids = {7};
    c.adapt = true;
    rows.push_back(c);

    ObservedRow e;
    e.layer = 0;
    e.rows = 6;   // past the probation window
    e.ids = {3};
    e.adapt = true;
    rows.push_back(e);

    ObservedRow f;
    f.layer = 1;
    f.rows = 6;
    f.adapt = true;
    rows.push_back(f);
    return rows;
}

// 14. Replay (T110) applies the same stream to the same state; arm off is a no-op (T112).
void test_tiered_replay() {
    Weights w;
    w.probation = 4;
    const std::vector<ObservedRow> stream = make_replay_stream();

    Brain a(3, 16, w);
    Brain b(3, 16, w);
    a.set_enabled(true);
    b.set_enabled(true);
    a.set_seed(0xABCDEFull);
    b.set_seed(0xABCDEFull);
    check_eq((long long) a.replay(stream), (long long) stream.size(), "replay applies every row");
    check_eq((long long) b.replay(stream), (long long) stream.size(), "the second replay applies every row");
    check_eq(a.clock(), b.clock(), "same stream => same clock");

    bool same = true;
    for (int l = 0; l < 3; ++l)
        for (int e = 0; e < 16; ++e)
            if (a.tier_of(l, e) != b.tier_of(l, e)) same = false;
    check(same, "same stream and seed => identical tier state");

    Brain off(3, 16, w);
    check_eq((long long) off.replay(stream), 0, "arm off: replay applies nothing");
    bool all_out = true;
    for (int l = 0; l < 3; ++l)
        for (int e = 0; e < 16; ++e)
            if (off.tier_of(l, e) != Sub::Out) all_out = false;
    check(all_out, "arm off: every expert stays at its default Out");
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
    test_tiered_ladder();
    test_prediction_set_whole();
    test_explore_default();
    test_in_flight();
    test_layer_bias();
    test_tiered_replay();
    return hyper::test::report("expert_tiers_test");
}
