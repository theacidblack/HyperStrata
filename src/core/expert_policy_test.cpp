// src/core/expert_policy_test.cpp - the adaptive expert-cache policy, pinned with no GPU and no model.
//
// Every check here fails when the mechanism it names is reverted:
//   * one decayed count instead of three tracks fails the fast/medium/slow checks;
//   * a flat margin or a bucketed tier fails the gradient, continuity and staged checks;
//   * a swap that ignores payback, the pass in flight or staging fails the swap checks;
//   * a cost model that rescales a score instead of only vetoing a copy fails the veto check;
//   * a fixed or doubling half-life fails the adaptation checks;
//   * a swap with no thrash damper fails the thrash check;
//   * a table that takes shares across the whole table instead of inside one layer fails the
//     per-layer share and warmth checks;
//   * a stage budget that ignores cumulative staged bytes fails the budget check.
#include "strata/core/expert_policy.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "expert_policy_test: %s\n", what);
        ++failures;
    }
}

bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

}  // namespace

int main() {
    using namespace strata::core;

    // ---- 1. the fast track is the last handful of tokens, and it fades fast -----------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(0, 20);   // a burst
        const float fast_before = p.fast_frequency(0);
        const float mid_before = p.frequency(0);
        const float slow_before = p.slow_frequency(0);
        check(near(fast_before, 20.f), "a burst lands on the fast track");
        p.advance(64);
        check(near(p.fast_frequency(0), fast_before * std::exp2(-64.f / kPolicyFastHalf), 1e-3f),
              "64 idle tokens decay the fast track by its own 16-token half-life");
        check(p.fast_frequency(0) < 0.1f * fast_before,
              "64 idle tokens fade the fast track to near zero");
        check(near(p.frequency(0), mid_before * std::exp2(-64.f / p.half_life()), 1e-3f),
              "the medium track decays only by the session half-life");
        check(p.frequency(0) > 0.5f * mid_before,
              "the medium track barely moves in 64 tokens");
        check(p.slow_frequency(0) > 0.95f * slow_before,
              "the slow track is nearly untouched by 64 tokens");
    }

    // ---- 2. the medium track outlives the fast track ----------------------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(0, 20);   // the burst, now old
        p.observe(1, 1);
        p.set_clock(48);
        p.observe(1, 1);    // a recent use feeds the fast track of expert 1
        p.advance(16);      // clock 64
        const float fast_sum = p.fast_frequency(0) + p.fast_frequency(1);
        const float mid_sum = p.frequency(0) + p.frequency(1);
        const float fast_share0 = fast_sum > 0.f ? p.fast_frequency(0) / fast_sum : 0.f;
        const float mid_share0 = mid_sum > 0.f ? p.frequency(0) / mid_sum : 0.f;
        check(mid_share0 > fast_share0,
              "after the burst and 64 idle tokens the medium share still beats the fast share");
    }

    // ---- 3. the slow track survives a workload shift while the rhythm forgets ---------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.seed(0, 16.f);    // slow demand from the profile
        p.observe(0);
        p.set_clock(200);
        p.observe(0);
        const float slow_before = p.slow_frequency(0);
        check(near(p.reuse_gap(0), 200.f), "the pre-shift rhythm is 200 tokens");
        check(slow_before > 10.f, "slow demand is seeded");
        p.note_workload_shift();
        check(near(p.reuse_gap(0), 100.f), "a workload shift halves the stored rhythm");
        check(near(p.slow_frequency(0), slow_before, 1e-4f),
              "the slow track is barely touched by a workload shift");
    }

    // ---- 4. value orders hot over warm over cold within one layer ---------------------------------------
    {
        ExpertPolicy p;
        p.resize(3);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(2, 1);        // cold: one use long ago
        p.set_clock(150);
        p.observe(1, 4);        // warm: recurring, but older
        p.set_clock(200);
        p.observe(0, 10);       // hot: used right now
        p.refresh();
        check(p.value(0) > p.value(1), "the hot expert outvalues the warm one");
        check(p.value(1) > p.value(2), "the warm expert outvalues the cold one");
    }

    // ---- 5. warmth and the eviction multiplier are a monotone gradient ----------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_lifetime(0, 1.0f);   // the layer best, value 0.05
        const float best = p.value(0);
        check(best > 0.f, "the layer best is positive");
        p.set_lifetime(1, 0.05f);
        check(near(p.warmth(1, best), 0.f, 1e-6f), "below the warm line there is no warmth");
        bool strict = true;
        bool monotone = true;
        bool bounded = true;
        float prev_warmth = -1.f;
        float prev_mult = -1.f;
        for (int k = 0; k <= 100; ++k) {
            p.set_lifetime(1, (float) k / 100.f);
            const float w = p.warmth(1, best);
            const float m = p.evict_multiplier(1, best);
            if (k >= 21 && k <= 65 && !(w > prev_warmth)) strict = false;
            if (k > 0 && m < prev_mult - 1e-6f) monotone = false;
            if (m < kPolicyColdGrace - 1e-6f || m > kPolicyHotGuard + 1e-6f) bounded = false;
            prev_warmth = w;
            prev_mult = m;
        }
        check(strict, "warmth strictly increases as value rises");
        check(monotone, "the eviction multiplier never steps backwards");
        check(bounded, "the eviction multiplier stays between the cold grace and the hot guard");
        check(near(p.evict_multiplier(1, best), kPolicyHotGuard, 1e-5f),
              "value equal to the layer best reaches the hot guard");
        p.set_lifetime(1, 0.f);
        check(near(p.evict_multiplier(1, best), kPolicyColdGrace, 1e-5f),
              "zero value reaches the cold grace");
    }

    // ---- 6. the gradient is continuous: no cliff on a tiny value move -----------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_lifetime(0, 1.0f);
        const float best = p.value(0);
        p.set_lifetime(1, 0.42f);
        const float value_lo = p.value(1);
        const float mult_lo = p.evict_multiplier(1, best);
        p.set_lifetime(1, 0.43f);   // a 1% move of the layer best
        const float value_hi = p.value(1);
        const float mult_hi = p.evict_multiplier(1, best);
        check(near(value_hi - value_lo, 0.01f * best, 1e-6f),
              "the value moved by one percent of the layer best");
        check(std::fabs(mult_hi - mult_lo) < 0.02f,
              "a one-percent value move cannot jump the eviction multiplier (no cliff)");
    }

    // ---- 7. Least-Stale: the pass in flight protects its experts ----------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(0);
        p.observe(1);
        for (int k = 0; k < 8; ++k) {
            p.advance(16);
            p.observe(0);
        }
        p.refresh();
        const float best = std::max(p.value(0), p.value(1));
        check(p.value(0) > p.value(1), "the newcomer is far hotter than the resident");
        check(p.worth_swap(0), "the newcomer recurs inside the half-life");
        p.begin_pass();
        p.mark_pass(1);
        check(!p.swap_wins(0, 100.f, 1, 100.f, best),
              "a resident used by the pass in flight is never a victim, however hot the newcomer");
        p.begin_pass();   // a new token: the old mark is stale
        check(p.swap_wins(0, 100.f, 1, 100.f, best),
              "once the pass is over the same swap can go through");
    }

    // ---- 8. Least-Stale: a resident from the previous pass can be evicted -------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(0);
        p.observe(1);
        for (int k = 0; k < 8; ++k) {
            p.advance(16);
            p.observe(0);
        }
        p.refresh();
        const float best = std::max(p.value(0), p.value(1));
        p.begin_pass();
        p.mark_pass(1);
        p.begin_pass();
        p.mark_pass(0);
        check(p.is_protected(0), "the current pass protects what it routed");
        check(!p.is_protected(1), "the previous pass no longer protects anything");
        check(p.swap_wins(0, 100.f, 1, 100.f, best),
              "a resident from the previous pass can be evicted");
        check(!p.swap_wins(0, 100.f, 0, 100.f, best),
              "the expert the current pass routed cannot evict itself");
    }

    // ---- 8b. imminent reuse: a resident due now is not a victim ----------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(256.f);
        p.observe(1);
        p.advance(8);
        p.observe(1);   // its own rhythm is one use every 8 tokens
        p.advance(4);   // and it is due again in 4
        for (int k = 0; k < 40; ++k) p.observe(0);   // a far hotter newcomer, no clock move
        p.refresh();
        const float best = std::max(p.value(0), p.value(1));
        check(near(p.reuse_gap(1), 8.f, 1e-4f), "the resident's measured rhythm is 8 tokens");
        check(near(p.next_use_gap(1), 4.f, 1e-4f), "its next use is half a gap away");
        check(p.imminent(1), "a resident due inside half its own gap is imminent");
        check(p.value(0) > p.value(1), "the newcomer is far hotter than the resident");
        check(p.worth_swap(0), "the newcomer recurs inside the half-life");
        check(!p.swap_wins(0, 100.f, 1, 100.f, best),
              "an imminent resident is not evicted, however hot the newcomer");
        p.advance(20);   // its due time passes
        check(!p.imminent(1), "once the due time has passed the resident is no longer imminent");
        check(p.next_use_gap(1) < 0.f, "an overdue expert has a negative time to its next use");
        check(p.swap_wins(0, 100.f, 1, 100.f, best), "an overdue resident can be evicted again");
    }

    // ---- 9. staging: a prediction on probation, confirmed or dropped ------------------------------------
    {
        ExpertPolicy p;
        p.resize(3);
        p.set_stage_budget(1000.f);
        p.set_prediction(0, 0.5f);
        check(p.stage_candidate(0, 100.f),
              "a confident prediction inside the byte budget is a stage candidate");
        p.note_staged(0, 100.f);
        check(p.staged(0), "a staged expert is on probation");
        check(!p.stage_candidate(0, 100.f), "an already-staged expert is not a candidate again");
        p.set_prediction(1, 0.5f);
        p.note_staged(1, 100.f);
        p.note_stage_dropped(1);   // create headroom so the next hit is observable
        const float after_drop = p.stage_precision();
        const float conf_after_drop = p.stage_conf();
        check(near(after_drop, 0.f, 1e-6f), "a dropped prediction is a miss");
        p.note_stage_used(0);
        check(!p.staged(0), "a use confirms the prediction and leaves probation");
        check(p.stage_precision() > after_drop, "a confirmed prediction raises precision");
        check(p.stage_conf() > conf_after_drop, "a confirmed prediction raises confidence");
        p.set_prediction(2, 0.5f);
        p.note_staged(2, 100.f);
        p.note_stage_dropped(2);
        check(p.stage_precision() < 0.5f, "a second miss lowers precision");
    }

    // ---- 10. staging: an unused prediction expires past its window --------------------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.set_clock(0);
        p.note_staged(0, 100.f);
        const float misses_before = p.stage_misses();
        p.advance((std::int64_t) kPolicyStageWindow + 1);
        p.expire_staged();
        check(!p.staged(0), "a staged expert past its window is dropped");
        check(p.stage_misses() == misses_before + 1.f, "the expiry is counted as a miss");
    }

    // ---- 11. staging: a staged resident is the first to go ----------------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_lifetime(0, 0.5f);
        p.set_lifetime(1, 0.5f);
        p.refresh();
        const float best = std::max(p.value(0), p.value(1));
        check(near(p.value(0), p.value(1), 1e-6f), "the two residents have identical value");
        p.note_staged(1, 100.f);
        check(p.evict_multiplier(1, best) < p.evict_multiplier(0, best),
              "a staged resident is evicted before an evidenced one");
        check(near(p.evict_multiplier(1, best), kPolicyStageGrace, 1e-5f),
              "the staged multiplier is the stage grace");
    }

    // ---- 12. the cost model is neutral until a sample exists --------------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(0);
        p.observe(1);
        for (int k = 0; k < 8; ++k) {
            p.advance(16);
            p.observe(0);
        }
        p.refresh();
        const float best = std::max(p.value(0), p.value(1));
        check(!p.cost_known(), "no sample means the neutral cost");
        check(near(p.residency_score(0, 100.f), p.value(0) / 100.f, 1e-7f),
              "the neutral score is value per byte");
        check(near(p.residency_score(1, 100.f), p.value(1) / 100.f, 1e-7f),
              "and it holds for every expert");
        const bool expected = policy_swap_wins(p.density(0, 100.f), p.density(1, 100.f),
                                              p.evict_multiplier(1, best), p.damper());
        check(p.worth_swap(0), "the newcomer is worth a copy");
        check(p.swap_wins(0, 100.f, 1, 100.f, best) == expected,
              "with no cost the swap rule is the plain density rule");
    }

    // ---- 13. the cost sample only vetoes a copy; it never rescales a score ------------------------------
    {
        // A newcomer (expert 0) far hotter than the resident (expert 1), so the plain density rule admits
        // the swap before any cost is known.
        auto build = [](ExpertPolicy& p) {
            p.resize(2);
            p.set_half_life(128.f);
            p.set_clock(0);
            p.observe(0);
            p.observe(1);
            for (int k = 0; k < 8; ++k) {
                p.advance(16);
                p.observe(0);
            }
            p.refresh();
        };

        ExpertPolicy cheap_cpu;
        build(cheap_cpu);
        const float best = std::max(cheap_cpu.value(0), cheap_cpu.value(1));
        check(cheap_cpu.worth_swap(0), "the hot newcomer recurs inside the half-life");
        check(cheap_cpu.swap_wins(0, 100.f, 1, 100.f, best),
              "with no cost sample the plain density rule admits the newcomer");
        check(!cheap_cpu.cost_known(), "no sample means the cost is unknown");
        cheap_cpu.note_cost(0.2f, 0.5f);
        check(cheap_cpu.cost_known(), "one sample makes the cost known");
        check(cheap_cpu.serve_on_cpu(0), "a 0.2 ms CPU miss is cheaper than a 0.5 ms copy");
        check(!cheap_cpu.swap_wins(0, 100.f, 1, 100.f, best),
              "a cheaper CPU miss vetoes the copy the density rule would allow");

        ExpertPolicy dear_cpu;
        build(dear_cpu);
        const float dear_best = std::max(dear_cpu.value(0), dear_cpu.value(1));
        dear_cpu.note_cost(2.0f, 0.1f);
        check(!dear_cpu.serve_on_cpu(0), "a 2 ms CPU miss loses to a 0.1 ms copy");
        const bool expected = policy_swap_wins(dear_cpu.residency_score(0, 100.f),
                                              dear_cpu.residency_score(1, 100.f),
                                              dear_cpu.evict_multiplier(1, dear_best), dear_cpu.damper());
        check(expected, "the hot newcomer wins the plain density rule");
        check(dear_cpu.swap_wins(0, 100.f, 1, 100.f, dear_best) == expected,
              "an expensive CPU miss does not veto the copy");
        check(dear_cpu.miss_penalty() < 1.f && dear_cpu.miss_penalty() > 0.1f,
              "the penalty moves toward the measured minimum, not to it at once");
    }

    // ---- 14. serve_on_cpu reads the measured cost and the upload queue ----------------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.note_cost(0.2f, 0.5f);
        check(p.cost_known(), "one sample makes the cost known");
        bool all = true;
        for (std::size_t i = 0; i < 4u; ++i)
            if (!p.serve_on_cpu(i)) all = false;
        check(all, "a 0.2 ms CPU miss beats a 0.5 ms copy for every expert");
    }
    {
        ExpertPolicy p;
        p.resize(4);
        p.note_cost(2.0f, 0.1f);
        check(!p.serve_on_cpu(0), "a 2 ms CPU miss loses to a 0.1 ms copy");
    }
    {
        ExpertPolicy p;
        p.resize(4);
        p.note_cost(1.0f, 0.5f);
        check(!p.serve_on_cpu(0), "a 1 ms CPU miss loses to a 0.5 ms copy");
        check(p.serve_on_cpu(0, 20),
              "a saturated upload queue makes the CPU the cheaper path");
    }

    // ---- 15. the half-life follows the session, one quarter at a time, clamped --------------------------
    {
        ExpertPolicy p;
        p.resize(40);
        p.set_half_life(128.f);
        p.set_clock(0);
        for (std::size_t i = 0; i < p.size(); ++i) p.observe(i);
        p.set_clock(64);
        for (std::size_t i = 0; i < p.size(); ++i) p.observe(i);   // every expert recurs every 64 tokens
        check(near(p.target_half_life(), 256.f), "four reuse gaps is the target");
        float prev = p.half_life();
        p.adapt_half_life();
        check(p.half_life() <= prev * (1.f + kPolicyHalfStep) + 1e-4f,
              "no single call moves the half-life more than a quarter");
        check(near(p.half_life(), 160.f), "the first step is a quarter of the way");
        bool steps_bounded = true;
        for (int k = 0; k < 200; ++k) {
            prev = p.half_life();
            p.adapt_half_life();
            if (std::fabs(p.half_life() - prev) > 0.25f * prev + 1e-3f) steps_bounded = false;
        }
        check(steps_bounded, "every call stays inside the quarter step");
        check(near(p.half_life(), 256.f, 1.f), "it converges on the session's own rhythm");
    }
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(256.f);
        p.set_clock(0);
        p.observe(0);
        p.set_clock(1);
        p.observe(0);   // a one-token rhythm
        p.adapt_half_life();
        for (int k = 0; k < 300; ++k) p.adapt_half_life();
        check(near(p.half_life(), kPolicyHalfMin), "a very fast rhythm stops at the short half-life");
    }
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_half_life(256.f);
        p.set_clock(0);
        p.observe(0);
        p.set_clock(100000);
        p.observe(0);   // a huge rhythm
        p.adapt_half_life();
        for (int k = 0; k < 400; ++k) p.adapt_half_life();
        check(near(p.half_life(), kPolicyHalfMax), "a very slow rhythm stops at the long half-life");
    }

    // ---- 16. thrash raises the margin, and a request boundary halves it ---------------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.set_half_life(128.f);
        p.set_clock(0);
        p.observe(0);
        p.set_clock(32);
        p.observe(0);
        check(near(p.damper(), 1.f), "a quiet cache has no damper");
        for (int k = 0; k < 8; ++k) {
            p.note_evicted(0);
            p.advance(1);
            p.note_admitted(0);   // back well inside its own 32-token rhythm
        }
        check(p.thrash() >= 8.f, "returns inside the expert's own rhythm are thrash");
        check(p.damper() > 1.f, "thrash raises the admission margin");
        const float before = p.thrash();
        p.end_request();
        check(near(p.thrash(), before * 0.5f), "a request boundary halves the thrash count");
        check(p.damper() < 1.f + kPolicyThrashMax, "and the damper with it");
    }

    // ---- 17. shares are taken inside one layer, not across the whole table ------------------------------
    {
        ExpertPolicy p;
        p.resize(16, 8);   // two layers of eight: 0..7 and 8..15
        check(p.layer_size() == 8u, "resize(16, 8) is two layers of eight");

        const int quiet[8] = {8, 4, 2, 1, 1, 1, 1, 1};
        for (std::size_t j = 0; j < 8u; ++j) p.observe(8u + j, quiet[j]);
        p.refresh();
        const float quiet_value = p.value(8);
        check(quiet_value > 0.f, "the quiet layer's top expert has a value");

        // The busy layer repeats the same relative pattern ten times over.  If the totals were global the
        // quiet layer's shares would collapse and its value with them.
        const int heavy[8] = {80, 40, 20, 10, 10, 10, 10, 10};
        for (std::size_t j = 0; j < 8u; ++j) p.observe(j, heavy[j]);
        p.refresh();

        check(near(p.value(8), quiet_value, 1e-5f),
              "the busy layer neither raises nor dilutes the quiet layer's value");
        check(near(p.value(0), p.value(8), 1e-4f),
              "an expert with the same within-layer share scores the same in either layer");
        check(p.value(0) > p.value(1) && p.value(1) > p.value(7),
              "inside the busy layer the pattern still orders the experts");
    }

    // ---- 18. warmth is a per-layer tier: a second layer cannot move it ----------------------------------
    {
        ExpertPolicy p;
        p.resize(16, 8);
        p.observe(0, 50);   // layer 0's one hot expert, far above the rest
        p.refresh();
        const float best0 = p.value(0);
        const float hot_warmth = p.warmth(0, best0);
        const float cold_warmth = p.warmth(1, best0);
        check(best0 > 0.f, "the layer's best expert has a value");
        check(hot_warmth > 0.99f, "the layer's best expert sits at full warmth");
        check(cold_warmth < 1e-6f, "a quiet expert in the same layer has no warmth");
        check(near(p.value(1), 0.f, 1e-7f), "the quiet expert carries no value");

        for (std::size_t j = 0; j < 8u; ++j) p.observe(8u + j, 40);
        p.refresh();
        check(near(p.value(0), best0, 1e-6f), "layer 1 traffic cannot move layer 0's hot expert");
        check(near(p.warmth(0, best0), hot_warmth, 1e-6f), "and its warmth is unchanged");
        check(near(p.warmth(1, best0), cold_warmth, 1e-6f), "nor the quiet expert's");
    }

    // ---- 19. the stage budget binds on cumulative staged bytes ------------------------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_stage_budget(2400.f);   // confidence starts at 0.5, so the room starts at half
        for (std::size_t i = 0; i < 4u; ++i) p.set_prediction(i, 0.5f);
        check(near(p.stage_room(), 1200.f, 1e-3f), "the room is the budget scaled by confidence");
        check(p.stage_candidate(0, 400.f), "the first 400 bytes fit the room");
        p.note_staged(0, 400.f);
        check(p.stage_candidate(1, 400.f), "the second 400 bytes still fit");
        p.note_staged(1, 400.f);
        check(p.stage_candidate(2, 400.f), "the third 400 bytes still fit");
        p.note_staged(2, 400.f);
        check(near(p.stage_room(), 0.f, 1e-3f), "three staged experts fill the room");
        check(!p.stage_candidate(3, 400.f), "no room means no fourth candidate");
        const float filled = p.staged_bytes();
        p.note_stage_used(0);
        check(p.staged_bytes() < filled, "a confirmed prediction frees its staged bytes");
        check(p.stage_room() > 0.f, "and the room returns");
        check(p.stage_candidate(3, 400.f), "the freed room admits the next expert");
    }

    // ---- 20. a seeded profile is a cold start, not a blank one ------------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.seed(0, 10.f);
        p.refresh();
        check(p.value(0) > 0.f, "a seeded expert carries the profile's order before any observe");
        check(p.frequency(0) > 0.f, "and the medium track carries the seed");
        check(p.value(1) == 0.f, "an unseeded expert stays zero");
    }

    // ---- 21. an empty policy is safe --------------------------------------------------------------------
    {
        ExpertPolicy p;
        p.resize(0);
        check(p.empty(), "a resized-to-zero policy is empty");
        check(p.size() == 0u, "and has no experts");
        p.refresh();
        p.observe(0);
        p.mark_pass(0);
        p.note_staged(0, 100.f);
        p.expire_staged();
        p.adapt_half_life();
        check(p.value(0) == 0.f, "value of a missing expert is zero");
        check(p.frequency(0) == 0.f && p.fast_frequency(0) == 0.f && p.slow_frequency(0) == 0.f,
              "every frequency of a missing expert is zero");
        check(p.reuse_gap(0) == 0.f && p.density(0, 100.f) == 0.f && p.residency_score(0, 100.f) == 0.f,
              "gap and scores of a missing expert are zero");
        check(p.warmth(0, 0.f) == 0.f && p.warmth(0, 1.f) == 0.f,
              "warmth of a missing expert is zero");
        check(!p.staged(0) && !p.is_protected(0), "a missing expert is neither staged nor protected");
        check(!p.stage_candidate(0, 100.f), "a missing expert is not a stage candidate");
        check(!p.swap_wins(0, 100.f, 1, 100.f, 0.f), "no swap touches a missing expert");
        check(!p.serve_on_cpu(0), "a missing expert is never served from the CPU");
        check(p.half_life() >= kPolicyHalfMin && p.half_life() <= kPolicyHalfMax,
              "the half-life stays bounded on an empty table");
    }

    if (failures == 0) std::printf("expert_policy_test: ok\n");
    return failures == 0 ? 0 : 1;
}
