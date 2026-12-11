// tests/engines/inkling2/host/loop_slot_test.cpp - host pins for the loop layout arithmetic
// (slot_of / next_layer / visits, inkling2.hpp:115-119, model/inkling2.cpp:1626-1638) and for the
// pure host rules the treatment added (experts/cpu_share.hpp, experts/session_heat.hpp).
//
// The loop numbers come from the GGUF (loop.start/end/count), so this test pins the formulas
// structurally with a transcription of the two sites: slot_of must be a bijection onto
// [0, visits) over every (layer, pass) the walk reaches, and the next_layer walk must visit each
// slot exactly once per call.  If slot_of, next_layer or visits change shape, this test fails.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

#include "experts/cpu_share.hpp"
#include "experts/session_heat.hpp"

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

// Transcription of inkling2.hpp:115-119 and model/inkling2.cpp:1626-1638.
struct Loop {
    int n_layer, core_start, core_end, n_pass;
    mutable int pass = 0;
    int slot_of(int il, int p) const {
        return p == 0 ? il : n_layer + (p - 1) * (core_end - core_start) + (il - core_start);
    }
    int pass_of(int il) const { return il >= core_start && il < core_end ? pass : 0; }
    int visits() const { return n_layer + (n_pass - 1) * (core_end - core_start); }
    int next_layer(int il) const {
        if (il == core_end - 1) {
            if (pass + 1 < n_pass) {
                ++pass;
                return core_start;
            }
            pass = 0;
        }
        return il + 1;
    }
};

static void pin_loop(int n_layer, int cs, int ce, int np) {
    const Loop L{n_layer, cs, ce, np};
    const int v = L.visits();
    std::set<int> seen;
    // Every (layer, pass) slot_of maps into [0, visits) and no two collide.
    for (int il = 0; il < n_layer; ++il) {
        const int passes = (il >= cs && il < ce) ? np : 1;
        for (int p = 0; p < passes; ++p) {
            const int s = L.slot_of(il, p);
            CHECK(s >= 0 && s < v);
            CHECK(seen.insert(s).second);
        }
    }
    CHECK((int) seen.size() == v);
    // The walk: start at 0, next_layer visits() times, each slot exactly once, pass ends at 0.
    Loop walk{n_layer, cs, ce, np};
    std::set<int> walked;
    int il = 0;
    for (int k = 0; k < v; ++k) {
        CHECK(walked.insert(walk.slot_of(il, walk.pass_of(il))).second);
        il = walk.next_layer(il);
    }
    CHECK(il == n_layer);
    CHECK(walk.pass == 0);
    CHECK(walked == seen);
}

int main() {
    // Shapes across the family's legal range (core of one block, 2..4 passes).
    pin_loop(48, 8, 16, 2);
    pin_loop(48, 8, 16, 4);
    pin_loop(24, 4, 8, 3);
    pin_loop(12, 2, 4, 8);
    pin_loop(6, 1, 2, 2);

    // cpu_share: the cap never lets a picked share or an update above the ceiling.
    using namespace hyper::cpu_share;
    CHECK(clamp_share(0.9, 0.10) == 0.10);
    CHECK(clamp_share(0.05, 0.10) == 0.05);
    CHECK(clamp_share(-1.0, 0.10) == 0.0);
    CHECK(partition(0.9, 10, 0.10) == 1);
    CHECK(partition(0.9, 10, 0.95) == 9);
    CHECK(partition(0.5, 0, 0.95) == 0);
    const double up = update(0.5, 5, 10, 10.0, 10.0);
    CHECK(up >= 0.05 && up <= 0.95);
    const double capped = update(0.5, 5, 10, 10.0, 10.0, 0.10);
    CHECK(capped <= 0.10);
    CHECK(update(0.5, 0, 10, 10.0, 10.0) == 0.5);    // nothing to trade: kept
    CHECK(update(0.5, 5, 10, 0.0, 10.0) == 0.5);     // no wall: kept
    // parse_cap: explicit in-range wins; junk/negative/above-1/NaN read the router-dependent default.
    CHECK(parse_cap("0.25", false) == 0.25);
    CHECK(parse_cap("junk", true) == kCapRouterOn);
    CHECK(parse_cap("-1", false) == kCapRouterOff);
    CHECK(parse_cap("2", false) == kCapRouterOff);
    CHECK(parse_cap("nan", false) == kCapRouterOff);
    CHECK(parse_cap(nullptr, true) == kCapRouterOn);

    // session_heat: coldest-first victim order (count asc, then oldest last-fire).
    hyper::SessionHeat h;
    h.reset(4);
    h.note_pick(0, 10);
    h.note_pick(0, 11);
    h.note_pick(1, 12);
    CHECK(h.use(0) == 2 && h.use(1) == 1 && h.use(2) == 0);
    const size_t cand[] = {0, 1, 2, 3};
    CHECK(h.coldest(cand, 4) == 2);   // never used (oldest stamp) beats used-once
    h.note_pick(2, 13);
    h.note_pick(3, 14);
    CHECK(h.coldest(cand, 4) == 1);   // now 1 is the only single-use

    std::printf(failures ? "loop_slot_test: %d FAILURES\n" : "loop_slot_test: all checks pass\n", failures);
    return failures ? 1 : 0;
}
