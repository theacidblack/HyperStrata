// dev/tests/engines/qwen4/host/policy_v3_test.cpp - the v3 residency policy.
//
// POLICY V3 (HYPER_QWEN4_POLICY_V3) replaces the flat expert-cache ranking with four promises.  Each one below
// fails if the code that makes it is reverted:
//   1. the slot budget is split in proportion to the picks each layer receives;
//   2. the last missing slot of a near-complete layer outranks a partial layer's marginal expert, and the bonus
//      is bounded, so a genuinely hot partial layer still wins;
//   3. a live sequence keeps its share of the budget under a second sequence's pressure, and an idle sequence
//      gives its share back;
//   4. the old eight-slot re-rank ceiling is gone: v3 runs every written token inside a fixed cost budget.
// Host only: no card, no model, no engine.  Builds with the four policy translation units and their header.
#include <cmath>
#include <cstdio>

#include "experts/policy/value.hpp"

using hyper::core::ExpertPolicy;
using hyper::core::kPolicyV3ReRankSlots;
using hyper::core::kPolicyV3SeqBonus;
using hyper::core::policy_rerank_cap;
using hyper::core::policy_rerank_due;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// Two layers of four experts: indices 0..3 are layer 0, 4..7 are layer 1.
ExpertPolicy two_layers() {
    ExpertPolicy p;
    p.resize(8, 4);
    p.set_policy_v3(true);   // the compiled default, set explicitly so an environment arm cannot change a run
    return p;
}

// 1. A layer picked twice as often gets twice the slots.
void test_budget_is_proportional() {
    ExpertPolicy p = two_layers();
    p.observe(0, 2);   // layer 0: two picks
    p.observe(4, 1);   // layer 1: one pick
    p.set_slot_budget(30);
    p.refresh();
    check(p.quota_known(), "a budget with routing mass is known");
    check(p.layer_mass(0) == 2.f && p.layer_mass(1) == 1.f, "the mass is the picks each layer received");
    check(p.layer_quota(0) == 20 && p.layer_quota(1) == 10, "30 slots split 2:1 are 20 and 10");
    check(p.layer_quota(0) == 2 * p.layer_quota(1), "a layer picked twice as often gets twice the slots");
}

// 2a. The last missing slot of a near-complete layer outranks a partial layer's marginal expert.
void test_completion_wins_last_slot() {
    ExpertPolicy p = two_layers();
    p.observe(0, 1);
    p.observe(4, 1);
    // Layer 0 holds three of its four experts: it is one slot from complete.  Layer 1 holds none.
    p.set_resident(0, true);
    p.set_resident(1, true);
    p.set_resident(2, true);
    p.refresh();
    check(p.layer_residents(0) == 3 && p.layer_slots() == 4, "layer 0 is one slot short");
    const float last = p.value(3);
    const float marginal = p.value(5);   // layer 1, no evidence, no completion bonus
    check(last > marginal, "the last missing slot outranks a partial layer's marginal expert");
    check(std::fabs(last - hyper::core::kPolicyV3CompletionBonus) < 1e-5f,
          "the bonus is the named constant, not an unbounded lift");
}

// 2b. The bonus is bounded: a genuinely hot partial layer still wins over it.
void test_completion_bonus_is_bounded() {
    ExpertPolicy p = two_layers();
    p.observe(0, 1);
    p.observe(4, 100);   // layer 1's expert 4 is hot and layer 1 stays partial
    p.set_resident(0, true);
    p.set_resident(1, true);
    p.set_resident(2, true);
    p.refresh();
    check(p.value(4) > p.value(3), "a hot partial layer's expert still outranks the completion bonus");
}

// 3. Each live sequence keeps a share under a second sequence's pressure; an idle one gives it back.
void test_sequence_share() {
    ExpertPolicy p = two_layers();
    p.set_slot_budget(30);
    p.observe(0, 1);
    p.observe(4, 1);
    p.note_sequence_expert(1, 6);   // sequence 1's last pass used expert 6
    p.note_sequence_expert(2, 7);   // sequence 2's last pass used expert 7
    p.refresh();
    check(p.active_sequences() == 2, "two live sequences");
    check(p.sequence_share(1) == 7 && p.sequence_share(2) == 7, "half the budget split across two: 7 each");
    // Neither sequence's expert can be erased by the other: both carry the same protected lift.
    check(p.value(6) > 0.f && p.value(6) == p.value(7), "each sequence keeps its own expert");
    check(p.value(6) > p.value(5), "a protected expert outranks an equal, unprotected one");
    // Sequence 2 stops routing; its expert decays out of the live set.  Sequence 1 re-routes and keeps its share.
    p.advance(300);
    p.note_sequence_expert(1, 6);
    p.refresh();
    check(p.active_sequences() == 1, "an idle sequence is not active");
    check(p.sequence_share(1) == 15, "the idle share goes back to the live sequence");
    check(p.value(6) >= kPolicyV3SeqBonus - 1e-5f, "the live sequence keeps its expert");
    check(p.value(7) < 1e-5f, "the idle sequence's expert loses the lift");
}

// 4. The eight-slot ceiling is gone and the re-rank runs every step inside a fixed cost budget.
void test_rerank_has_no_ceiling() {
    check(policy_rerank_cap(true, 64, 8) == kPolicyV3ReRankSlots, "v3 caps by the cost budget, not the old 8");
    check(policy_rerank_cap(true, 64, 8) != 8, "the old ceiling is not the v3 cap");
    check(policy_rerank_cap(true, 2, 8) == 2, "a call with two free slots moves two");
    check(policy_rerank_due(true, 1, 0, 64), "v3 re-ranks on the first written token");
    check(policy_rerank_due(false, 1, 63, 64) == false, "the old arm still waits for its cadence");
    check(policy_rerank_due(false, 1, 64, 64), "the old arm fires at the cadence");
}

// 5. The control arm restores the old value function exactly: no completion lift, no sequence lift.
void test_control_arm_is_old_policy() {
    ExpertPolicy p = two_layers();
    p.set_policy_v3(false);
    p.observe(0, 1);
    p.observe(4, 1);
    p.set_resident(0, true);
    p.set_resident(1, true);
    p.set_resident(2, true);
    p.note_sequence_expert(1, 6);
    p.refresh();
    check(p.value(3) < 1e-6f, "with v3 off the last missing slot carries no bonus");
    check(p.value(6) < 1e-6f, "with v3 off no sequence lift is applied");
    check(p.active_sequences() == 0 && !p.quota_known(), "with v3 off the new accounting is inert");
}

}  // namespace

int main() {
    int checks = 0;
    test_budget_is_proportional();
    checks += 4;
    test_completion_wins_last_slot();
    checks += 3;
    test_completion_bonus_is_bounded();
    checks += 1;
    test_sequence_share();
    checks += 8;
    test_rerank_has_no_ceiling();
    checks += 6;
    test_control_arm_is_old_policy();
    checks += 3;
    if (failures != 0) {
        std::fprintf(stderr, "policy_v3_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("policy_v3_test: %d checks\n", checks);
    return 0;
}
