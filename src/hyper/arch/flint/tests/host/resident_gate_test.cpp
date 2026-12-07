// src/hyper/arch/flint/tests/host/resident_gate_test.cpp
// The full-VRAM gate: on a card that holds every expert the per-token cache work (settle_swaps() + follow())
// has nothing to do, and card_moe() need not compare its slot table after the call that copied it.  These two
// predicates are what engine.cpp gates on, so the matrix below is the decision itself.  Host only: no card,
// no CUDA, no model.
//
// A wrong answer here reintroduces the two O(layers x experts) sweeps and the 12,032 pointer compares on a
// fully resident card (TODO.md W14), so every case names the cost it protects.
//
// Exit 0 prints "resident_gate_test: PASS".
#include "../../runtime/resident_gate.hpp"

#include <cstdio>

namespace {

using hyper::cache_work_needed;
using hyper::slot_compare_needed;

int g_fails = 0;

void expect(bool got, bool want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "resident_gate_test: %s: got %s, want %s\n", what, got ? "true" : "false",
                 want ? "true" : "false");
    ++g_fails;
}

}  // namespace

int main() {
    // 1. Full VRAM, nothing on its way: the per-token cache work is skipped from the first token on.  The
    //    staging buffer, the swap slots and the follower thread are unused (engine.cpp start_swaps()).
    expect(cache_work_needed(true, false), false, "resident, nothing coming: cache work");
    //    and the table the first call copied is still the card's, so no pointer is compared again.
    expect(slot_compare_needed(true, false), false, "resident, table copied: slot compare");

    // 2. Full VRAM, first call: card_moe() has no table on the card yet, so the table is copied once.  The
    //    predicate asks for the check that the copy stands in for.
    expect(slot_compare_needed(true, true), true, "resident, first call: slot compare");
    expect(cache_work_needed(true, false), false, "resident, first call: cache work");

    // 3. Full VRAM but an expert is on its way in: follow() has an arrival to claim, so nothing is skipped.
    expect(cache_work_needed(true, true), true, "resident, one coming: cache work");
    //    It is not a settled cache until it lands, so the slot compare stays armed.
    expect(slot_compare_needed(false, false), true, "resident for now, one coming: slot compare");

    // 4. Partial resident: every step does the cache work and re-checks every slot, as before the gate.
    expect(cache_work_needed(false, false), true, "partial: cache work");
    expect(cache_work_needed(false, true), true, "partial, one coming: cache work");
    expect(slot_compare_needed(false, false), true, "partial: slot compare");
    expect(slot_compare_needed(false, true), true, "partial, first call: slot compare");

    // 5. The two decisions together: only "resident and nothing coming" turns anything off, and a partial cache
    //    never stops re-checking its slots whatever the call number.
    for (int coming = 0; coming <= 1; ++coming) {
        if (cache_work_needed(true, coming != 0) != (coming != 0)) {
            std::fprintf(stderr, "resident_gate_test: resident cache, coming=%d: wrong cache-work answer\n", coming);
            ++g_fails;
        }
        if (!cache_work_needed(false, coming != 0)) {
            std::fprintf(stderr, "resident_gate_test: partial cache, coming=%d: cache work skipped\n", coming);
            ++g_fails;
        }
        for (int first = 0; first <= 1; ++first) {
            if (!slot_compare_needed(false, first != 0)) {
                std::fprintf(stderr, "resident_gate_test: partial cache stops re-checking its slots\n");
                ++g_fails;
            }
        }
    }

    if (g_fails != 0) {
        std::fprintf(stderr, "resident_gate_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("resident_gate_test: PASS\n");
    return 0;
}
