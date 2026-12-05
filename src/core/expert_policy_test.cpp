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
//   * a stage budget that ignores cumulative staged bytes fails the budget check;
//   * a v2 request counter that does not reset, a swap counted away from the copy site, or an
//     eviction that keeps a staged expert's bytes fails the v2 counter checks.
//   * a guessed-row channel that adds to the partner share, does not fade, or confirms one guess
//     twice fails the guess-channel checks.
//   * a cross-layer, token-window or partner prediction that adds instead of taking the max, does not
//     decay, survives a workload shift or lets a hash collision serve a wrong set fails the predictor
//     checks.
//   * an in-flight pool that reissues a copy already on its way, frees an entry twice, leaks one on an
//     exit path, or lets an eviction drop a copy before it lands fails the prefetch-book checks.
//   * a v2 admission that ignores the measured copy cost, the expected uses, the bytes, the prediction
//     credit, the measured hit rate or the frozen (no swap slot) cache fails the admission checks.
#include "strata/core/expert_policy.hpp"
#include "strata/core/expert_prefetch.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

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

    // note_cost() smooths one sample into an EWMA, so a synthetic measurement is driven to its fixed point
    // before a check reads it.  This is the test's own setup, not a change to the engine's smoothing.
    const auto settle_cost = [](ExpertPolicy& p, float cpu, float copy) {
        for (int k = 0; k < 200; ++k) p.note_cost(cpu, copy);
    };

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

    // ---- 22. v2 request counters: hits and misses, and the request reset --------------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.note_hit();
        p.note_hit();
        p.note_miss();
        check(p.hits() == 2 && p.misses() == 1, "v2 counts routed hits and misses");
        check(near(p.hit_percent(), 200.f / 3.f, 1e-3f), "hit percent is hits over hits plus misses");
        p.reset_request_counters();
        check(p.hits() == 0 && p.misses() == 0, "a request boundary clears the hit and miss counters");
        check(near(p.hit_percent(), 0.f, 1e-6f), "an empty request reports no hit percent");
    }

    // ---- 23. v2 copy counters: swaps at the copy site, bytes, and measured time ---------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_copy_rate(0.0001f);
        p.note_copy_in(3, 3000.0);
        check(p.swaps_in() == 3, "v2 counts the copies that replaced a resident");
        check(near((float) p.copied_bytes(), 3000.f, 1e-2f), "v2 adds the bytes a copy moved");
        check(near(p.copy_rate(), 0.0001f, 1e-9f), "the measured copy rate is kept");
        check(near(p.copy_ms_total(), 0.3f, 1e-5f), "copy time is bytes times the measured rate");
        p.reset_request_counters();
        check(p.swaps_in() == 0 && p.copied_bytes() == 0.0, "a request boundary clears the copy counters");
        check(p.copy_rate() > 0.f, "and keeps the rate, which is not a request counter");
    }

    // ---- 24. v2: an evicted staged expert frees its budget and is a counted miss -------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_stage_budget(1000.f);
        p.set_prediction(0, 0.5f);
        p.note_staged(0, 400.f);
        check(p.stage_admissions() == 1, "a staged admission is counted");
        check(p.staged_bytes() > 0.f, "the staged expert holds its bytes against the budget");
        p.note_evicted(0);
        check(!p.staged(0), "an eviction ends the probation");
        check(near(p.staged_bytes(), 0.f, 1e-6f), "an eviction frees the staged bytes, so no exit path leaks");
        check(p.evictions_out() == 1, "an eviction is counted once");
        check(p.stage_misses() >= 1.f, "an evicted staged expert is a wrong prediction");
        check(p.stage_precision() < 1.f, "and it lowers the staged precision");
    }

    // ---- 25. v2 host-serve counters --------------------------------------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.note_host_serve(10, 2.5f);
        check(p.host_serves() == 10, "v2 counts host-served expert tokens");
        check(near(p.host_ms(), 2.5f, 1e-6f), "and adds the measured CPU time");
        check(near(p.host_ms_per_serve(), 0.25f, 1e-6f), "host ms per serve is time over serves");
        p.reset_request_counters();
        check(p.host_serves() == 0 && p.host_ms() == 0.f, "a request boundary clears the host counters");
        check(near(p.host_ms_per_serve(), 0.f, 1e-6f), "no serves reports no time per serve");
    }

    // ---- 26. v2 per-layer hot fraction: min, median and max --------------------------------------------
    {
        const HotFraction odd = policy_hot_fraction({0.75f, 0.25f, 1.0f});
        check(near(odd.min, 0.25f, 1e-6f), "the hot fraction minimum is the coldest layer");
        check(near(odd.median, 0.75f, 1e-6f), "the odd-count median is the middle layer");
        check(near(odd.max, 1.0f, 1e-6f), "the hot fraction maximum is the hottest layer");
        const HotFraction even = policy_hot_fraction({0.2f, 0.8f});
        check(near(even.median, 0.5f, 1e-6f), "an even count's median is the middle of the two");
        const HotFraction none = policy_hot_fraction({});
        check(near(none.min, 0.f) && near(none.median, 0.f) && near(none.max, 0.f),
              "no layers report zero everywhere");
    }

    // ---- 27. the guessed-row channel: an exact id raises value once, never on top of the partner share ---------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_stage_budget(1000.f);
        p.refresh();
        check(near(p.value(0), 0.f, 1e-7f), "an expert nothing predicts has no value");
        check(!p.stage_candidate(0, 100.f), "nor is it a stage candidate");
        p.note_prediction(0, kPolicyGuessShare);
        p.refresh();
        check(near(p.predicted(0), kPolicyGuessShare, 1e-6f), "a guessed expert carries its guessed share");
        check(p.value(0) > 0.f, "a guessed expert carries a value before any use");
        check(p.stage_candidate(0, 100.f), "a guessed expert inside the budget is a stage candidate");
        check(!p.stage_candidate(0, 2000.f), "a guessed expert too large for the room is not");
        // the partner table predicts the same expert: the two shares must not add
        p.set_prediction(0, kPolicyGuessShare);
        p.refresh();
        check(near(p.value(0), kPolicyPredictWeight * kPolicyGuessShare, 1e-5f),
              "the guess and the partner share do not add: value takes the larger");
    }

    // ---- 28. the guessed-row channel fades by its own half-life, and only that channel fades -------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.note_prediction(0, kPolicyGuessShare);
        p.set_prediction(1, 0.4f);   // the partner table's share, which the guess fade must not touch
        p.fade_prediction((std::int64_t) kPolicyGuessHalf);
        check(near(p.predicted(0), 0.5f * kPolicyGuessShare, 1e-6f),
              "one half-life of tokens halves a guessed share");
        p.fade_prediction((std::int64_t) kPolicyGuessHalf);
        check(near(p.predicted(0), 0.25f * kPolicyGuessShare, 1e-6f),
              "a second half-life halves it again");
        for (int k = 0; k < 8; ++k) p.fade_prediction((std::int64_t) kPolicyGuessHalf);
        check(p.predicted(0) < 0.01f, "a stale guess fades to nothing");
        p.refresh();
        check(near(p.value(1), kPolicyPredictWeight * 0.4f, 1e-5f),
              "the partner table's share is not faded by the guess channel");
    }

    // ---- 29. a guess is confirmed once, and a second observe does not count it again --------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.note_prediction(0, kPolicyGuessShare);
        p.note_prediction(0, kPolicyGuessShare);   // the same guess twice is one note
        check(p.guess_notes() == 1, "a repeated guess at one expert is counted once");
        check(p.guess_hits() == 0, "an unconfirmed guess is not a hit");
        p.observe(0);
        check(p.guess_hits() == 1, "the pass routing the guessed expert confirms it once");
        check(near(p.predicted(0), 0.f, 1e-7f), "a confirmed guess is consumed");
        p.observe(0);
        check(p.guess_hits() == 1, "a second observe does not confirm the same guess twice");
        check(near(p.guess_recall(), 1.f, 1e-6f), "recall is confirmed over guessed");
    }

    // ---- 30. a staged guess is confirmed through the staged path, and the byte budget still binds --------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_stage_budget(2000.f);   // confidence starts at 0.5, so the room starts at 1000
        p.note_prediction(0, kPolicyGuessShare);
        check(p.stage_candidate(0, 900.f), "a guessed expert inside the room is a candidate");
        p.note_staged(0, 900.f);
        check(near(p.staged_bytes(), 900.f, 1e-3f), "the staged guess holds its bytes");
        check(!p.stage_candidate(1, 900.f), "no room means no second candidate");
        p.observe(0);   // the pass routes it: the staged-usage path confirms it
        check(!p.staged(0), "a routed staged guess leaves probation");
        check(p.stage_hits() == 1.f, "the confirmation ran through the staged-usage path");
        check(near(p.staged_bytes(), 0.f, 1e-3f), "and freed its bytes");
        check(p.guess_hits() == 1, "and it is one confirmed guess");
        p.note_prediction(1, kPolicyGuessShare);
        check(p.stage_candidate(1, 900.f), "the freed room admits the next guess");
        check(!p.stage_candidate(1, 2000.f), "the budget still binds on a larger expert");
    }

    // ---- 31. a request boundary clears the guess counters ----------------------------------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.note_prediction(0, kPolicyGuessShare);
        p.observe(0);
        check(p.guess_notes() == 1 && p.guess_hits() == 1, "the request counted its guess and its hit");
        p.reset_request_counters();
        check(p.guess_notes() == 0 && p.guess_hits() == 0, "a request boundary clears both");
        check(near(p.guess_recall(), 0.f, 1e-6f), "an empty request reports no recall");
    }

    // ---- 32. the cross-layer predictor: layer L's experts propose layer L+1's for the same token ---------------
    {
        ExpertPolicy p;
        p.resize(4, 2);   // two layers of two experts: 0,1 then 2,3
        p.enable_predictors(true, false, false);
        p.set_stage_budget(1000.f);
        const int zero[] = {0};
        const int two[] = {0};   // layer-local: expert 0 of layer 1 is global 2
        for (int t = 0; t < 2; ++t) {   // two tokens: layer 0 used {0}, layer 1 used {0} (global 2)
            p.layer_learn_row(0, 0, zero, 1, false);
            p.layer_learn_row(1, 0, two, 1, true);
        }
        check(p.layer_count(0, 0, 0) == 2, "the transition table counts a pair once per token");
        p.layer_learn_row(0, 0, zero, 1, false);
        p.layer_predict(1);
        check(p.predicted(2) > 0.f, "layer 0's expert proposes the next-layer expert it led to");
        check(near(p.predicted(3), 0.f, 1e-7f), "an expert the next layer never used is not proposed");
        check(p.stage_candidate(2, 100.f), "a cross-layer prediction feeds the one prediction channel");
        check(!p.stage_candidate(3, 100.f), "and nothing else is a candidate");

        ExpertPolicy q;   // an unrelated pattern predicts nothing
        q.resize(4, 2);
        q.enable_predictors(true, false, false);
        const int one[] = {1};
        q.layer_learn_row(0, 0, one, 1, false);
        q.layer_predict(1);
        check(near(q.predicted(2), 0.f, 1e-7f) && near(q.predicted(3), 0.f, 1e-7f),
              "a pattern the table never saw predicts nothing");

        p.fade_prediction(32 * 40);   // clear the channel, keep the table
        check(near(p.predicted(2), 0.f, 1e-6f), "forty half-lives clear the channel");
        p.advance((std::int64_t) (3 * kPolicyLayerHalf));   // 2 -> 1, and a count of one never halves to zero
        p.layer_learn_row(0, 0, zero, 1, false);
        p.layer_predict(1);
        const float faded = p.predicted(2);
        check(faded > 0.f && faded < 0.35f * 2.f / 6.f, "a pair the workload left behind carries less");

        // slot behaviour: a new target takes a slot without corrupting another pair's count
        ExpertPolicy c;
        c.resize(16, 8);
        c.enable_predictors(true, false, false);
        const int a[] = {2};
        const int b[] = {3};
        for (int t = 0; t < 2; ++t) {
            c.layer_learn_row(0, 0, a, 1, false);
            c.layer_learn_row(1, 0, b, 1, true);
        }
        const int d[] = {4};
        c.layer_learn_row(0, 0, a, 1, false);
        c.layer_learn_row(1, 0, d, 1, true);
        check(c.layer_count(0, 2, 3) == 2, "a new target does not corrupt a pair already counted");
        check(c.layer_count(0, 2, 4) == 1, "a fourth slot takes the new target at count one");
    }

    // ---- 33. the context-path predictor: a repeated token window proposes what it routed last time --------------
    {
        ExpertPolicy p;
        p.resize(4, 2);
        p.enable_predictors(false, true, false);
        const std::uint32_t win[8] = {11, 12, 13, 14, 15, 16, 17, 18};
        const std::uint32_t other[8] = {11, 12, 13, 14, 15, 16, 17, 99};
        const int ids[] = {0, 1};
        p.context_learn_window(win, 0, ids, 2);
        p.context_predict_window(win);
        check(p.predicted(0) > 0.f && p.predicted(1) > 0.f,
              "a window the session repeated proposes the experts it routed then");
        check(near(p.predicted(2), 0.f, 1e-7f) && near(p.predicted(3), 0.f, 1e-7f),
              "an unrelated window proposes nothing");
        p.context_predict_window(other);
        check(near(p.predicted(2), 0.f, 1e-7f), "an unrelated window still proposes nothing");

        // the same through the token stream the engine feeds: seven accepted ids, then the eighth as the next token
        ExpertPolicy s;
        s.resize(4, 2);
        s.enable_predictors(false, true, false);
        const std::int32_t hist[7] = {21, 22, 23, 24, 25, 26, 27};
        s.context_begin(hist, 7);
        s.context_accept(hist, 7);
        const std::int32_t next[1] = {28};
        s.context_begin(next, 1);
        s.context_learn_row(0, 0, ids, 2);
        s.fade_prediction(0);
        s.context_predict();
        check(s.predicted(0) > 0.f && s.predicted(1) > 0.f,
              "the token stream builds the same window the learned entry is keyed on");

        p.fade_prediction(32 * 40);
        p.note_workload_shift();
        p.context_predict_window(win);
        check(near(p.predicted(0), 0.f, 1e-7f) && near(p.predicted(1), 0.f, 1e-7f),
              "a workload shift forgets every window");

        // a window last used more than half a lifetime ago is a miss
        p.context_learn_window(win, 0, ids, 2);
        p.advance((std::int64_t) kPolicyContextHalf + 1);
        p.fade_prediction(32 * 40);
        p.context_predict_window(win);
        check(near(p.predicted(0), 0.f, 1e-7f), "an old window is a miss, not a hit");

        // a hash collision can never serve another window's set: the stored window is compared
        int ka = -1, kb = -1;
        std::uint32_t ua[8] = {}, ub[8] = {};
        for (int k = 0; k < 400 && ka < 0; ++k) {
            for (int i = 0; i < 8; ++i) ua[i] = (std::uint32_t) (1000 + k * 10 + i);
            for (int j = k + 1; j < 400 && ka < 0; ++j) {
                for (int i = 0; i < 8; ++i) ub[i] = (std::uint32_t) (1000 + j * 10 + i);
                if (ExpertPolicy::context_slot(p.context_key(ua, 0)) ==
                    ExpertPolicy::context_slot(p.context_key(ub, 0))) {
                    ka = k;
                    kb = j;
                }
            }
        }
        check(ka >= 0, "two windows that map to one slot exist inside 400 candidates");
        if (ka >= 0) {
            for (int i = 0; i < 8; ++i) {
                ua[i] = (std::uint32_t) (1000 + ka * 10 + i);
                ub[i] = (std::uint32_t) (1000 + kb * 10 + i);
            }
            const int ia[] = {0};
            const int ib[] = {1};
            p.context_clear();
            p.context_learn_window(ua, 0, ia, 1);
            p.context_learn_window(ub, 0, ib, 1);   // the same slot: replaces the entry, key included
            p.fade_prediction(32 * 40);
            p.context_predict_window(ua);
            check(near(p.predicted(0), 0.f, 1e-7f), "a colliding window is not served the other's set");
            p.fade_prediction(32 * 40);
            p.context_predict_window(ub);
            check(p.predicted(1) > 0.f, "and the window that replaced it is served its own");
        }
    }

    // ---- 34. the prediction term: max of the sources, an adaptive gain, and value stays in 0..1 -----------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.set_prediction(0, 0.8f);
        p.refresh();
        check(near(p.value(0), kPolicyPredictWeight * 0.8f, 1e-5f),
              "with no predictor enabled the prediction term is the flat weight (v1 is unchanged)");
        check(near(p.predict_gain(), 1.f, 1e-6f), "and its gain is one");

        p.enable_predictors(false, false, true);
        check(near(p.predict_gain(), kPolicyPredictGainStart, 1e-6f), "v2 starts the gain below one");
        p.refresh();
        const float g0 = p.predict_gain();
        check(near(p.value(0), kPolicyPredictWeight * 0.8f * g0, 1e-5f),
              "the gain scales the prediction term");
        p.note_prediction(0, 0.55f);   // a second source on the same expert: the larger share wins
        p.refresh();
        check(near(p.value(0), kPolicyPredictWeight * 0.8f * g0, 1e-5f),
              "the sources take the max, never a sum");
        p.observe(0);   // the pass routed it: the prediction is confirmed
        check(p.predict_gain() > g0, "a confirmed prediction raises the gain");
        const float hi = p.predict_gain();
        p.set_stage_budget(1000.f);
        p.note_prediction(1, 0.55f);
        p.note_staged(1, 100.f);
        p.note_stage_dropped(1);
        check(p.predict_gain() < hi, "a dropped prediction lowers it");
        check(p.predict_gain() >= kPolicyPredictGainMin - 1e-6f, "and it never falls below its floor");
        p.set_prediction(0, 1.f);
        p.note_prediction(0, 1.f);
        p.refresh();
        check(p.value(0) <= 1.f, "value stays inside 0..1 with every source at full share");
    }

    // ---- 35. each predictor is independently switchable inside v2 ---------------------------------------------
    {
        ExpertPolicy p;
        p.resize(4, 2);
        p.enable_predictors(false, false, false);
        check(!p.layer_predictor() && !p.context_predictor() && !p.partner_predictor(),
              "the switches are off when all three are off");
        const int zero[] = {0};
        const int two[] = {0};
        p.layer_learn_row(0, 0, zero, 1, false);
        p.layer_learn_row(1, 0, two, 1, true);
        p.layer_learn_row(0, 0, zero, 1, false);
        p.layer_predict(1);
        check(near(p.predicted(2), 0.f, 1e-7f), "a layer predictor that is off proposes nothing");
        const std::uint32_t win[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        p.context_learn_window(win, 0, zero, 1);
        p.context_predict_window(win);
        check(near(p.predicted(0), 0.f, 1e-7f), "a context predictor that is off proposes nothing");
        check(near(p.predict_gain(), 1.f, 1e-6f), "and the prediction term is unscaled");

        ExpertPolicy c;
        c.resize(4, 2);
        c.enable_predictors(false, true, false);
        check(!c.layer_predictor() && c.context_predictor(),
              "the switches turn on one predictor alone");
        c.layer_learn_row(0, 0, zero, 1, false);
        c.layer_learn_row(1, 0, two, 1, true);
        c.layer_learn_row(0, 0, zero, 1, false);
        c.layer_predict(1);
        check(near(c.predicted(2), 0.f, 1e-7f), "the layer predictor stays off when only context is on");
        c.context_learn_window(win, 0, zero, 1);
        c.context_predict_window(win);
        check(c.predicted(0) > 0.f, "and the context predictor works alone");
    }

    // ---- 36. synthetic recall of the context predictor, off the GPU (a periodic 8-token sequence) ---------------
    {
        ExpertPolicy p;
        p.resize(4, 4);   // one layer of four experts: the window decides the set
        p.enable_predictors(false, true, false);
        int hits = 0;
        const int tokens = 64;
        for (int i = 0; i < tokens; ++i) {
            std::uint32_t win[kPolicyContextIds];
            for (int k = 0; k < kPolicyContextIds; ++k) win[k] = (std::uint32_t) (((i - 7 + k) % 8 + 8) % 8);
            const int ids[] = {i % 2, 2 + i % 2};
            p.fade_prediction(32 * 40);   // a fresh channel each token: recall, not accumulation
            p.context_predict_window(win);
            if (p.predicted((std::size_t) ids[0]) > 0.01f && p.predicted((std::size_t) ids[1]) > 0.01f) ++hits;
            p.context_learn_window(win, 0, ids, 2);
        }
        // The eight windows repeat every eight tokens: 8 warm-up tokens miss, the other 56 hit (56/64 = 87.5%).
        check(hits == 56, "the synthetic periodic sequence recalls 56 of 64 tokens (8-token warm-up)");
    }

    // ---- 37. the in-flight pool: distinct entries, an exact dedupe, and a byte bound ---------------------------
    {
        PrefetchBook b;
        b.resize(4, 1024);
        check(b.capacity() == 4, "a four-entry pool holds four copies");
        check(b.pool_bytes() == 4096, "the pool is bounded by entries times one expert's bytes");
        const int a = b.acquire(0, 3);
        check(a >= 0, "the first copy gets an entry");
        check(b.acquire(0, 3) == kPrefetchDup, "a key already in flight is deduped, not copied again");
        check(b.deduped() == 1, "the dedupe is counted");
        int more = 0;
        for (int i = 0; i < 3; ++i)
            if (b.acquire(1, i) >= 0) ++more;
        check(more == 3, "the other keys fill the rest of the pool");
        check(b.in_flight() == 4, "four entries are in flight");
        check(b.in_flight_peak() == 4, "the in-flight peak is the four held at once");
        check(b.acquire(2, 0) == kPrefetchNone, "a full pool refuses a fifth copy");
        check(b.valid(), "every held entry names a key and no key is held twice");
    }

    // ---- 38. ready, release, and a second free that changes nothing ---------------------------------------------
    {
        PrefetchBook b;
        b.resize(2, 512);
        const int a = b.acquire(0, 1);
        b.mark_ready(a);
        check(b.is_ready(a), "a landed copy is ready");
        check(b.in_flight() == 1, "a ready copy is still in flight until it is released");
        b.release(a);
        check(!b.holds(a), "the claim releases the entry");
        check(b.in_flight() == 0, "nothing is left in flight");
        b.release(a);
        check(b.double_releases() == 1, "a second release is counted, never applied");
        check(b.in_flight() == 0 && b.valid(), "a double release cannot corrupt the pool");
        check(b.acquire(0, 1) >= 0, "a released key can be acquired again");
    }

    // ---- 39. every exit path releases exactly one entry, once ---------------------------------------------------
    {
        PrefetchBook b;
        b.resize(4, 100);
        const int a = b.acquire(0, 0);   // copy done, slot claimed
        b.mark_ready(a);
        b.release(a);
        const int c = b.acquire(0, 1);   // copy failed while loading
        b.release(c);
        const int d = b.acquire(0, 2);   // released by key from a path that knows the expert
        b.mark_ready(d);
        b.release_key(0, 2);
        // a dropped prediction that was never acquired has nothing to release
        check(b.in_flight() == 0, "all three paths leave the pool empty");
        check(b.issued_ahead() == 3, "three copies were issued");
        check(b.released_count() == 3, "and each was released exactly once");
        check(b.double_releases() == 0, "no path freed twice");
        b.acquire(1, 1);
        b.acquire(1, 2);
        b.release_all();   // shrink or reset, after settle_swaps()
        check(b.in_flight() == 0 && b.valid(), "a reset releases everything it holds");
        check(b.released_count() == 5, "and counts each release once");
        check(b.double_releases() == 0, "a reset does not double free");
    }

    // ---- 40. eviction while in flight keeps the entry until the copy lands --------------------------------------
    {
        PrefetchBook b;
        b.resize(2, 100);
        const int a = b.acquire(3, 7);
        b.mark_ready(a);
        // The engine keeps the destination slot (coming_) and does not release the entry on an eviction: the
        // copy must land and be claimed first.  There is no API that evicts an in-flight entry.
        check(b.holds(a) && b.find(3, 7) == a, "an eviction does not drop a copy that has not been claimed");
        b.release(a);
        check(!b.holds(a) && b.find(3, 7) == kPrefetchNone, "the claim releases it once it has landed");
        b.release(a);
        check(b.double_releases() == 1 && b.valid(), "a later path cannot free the same entry again");
        check(b.acquire(3, 7) >= 0, "the slot can be copied again afterwards");
    }

    // ---- 41. the pool is clamped and its byte bound follows the entry size -------------------------------------
    {
        PrefetchBook b;
        b.resize(99, 1000);
        check(b.capacity() == kPrefetchMaxEntries, "more entries than the cap are clamped to it");
        check(b.pool_bytes() == (std::size_t) kPrefetchMaxEntries * 1000, "the bound is cap times entry bytes");
        b.resize(0, 10);
        check(b.capacity() == 1, "zero entries is at least one");
        b.resize(3, 0);
        check(b.pool_bytes() == 0, "an unknown expert size bounds the pool at zero bytes");
    }

    // ---- 42. per-request counters reset, the in-flight state does not -------------------------------------------
    {
        PrefetchBook b;
        b.resize(2, 10);
        const int a = b.acquire(0, 0);
        b.add_stall_ms(1.5);
        b.add_stall_ms(-2.0);   // a non-positive sample is ignored
        check(near((float) b.stall_ms(), 1.5f, 1e-4f), "the stall adds only positive measured samples");
        b.reset_request();
        check(b.issued_ahead() == 0 && b.deduped() == 0 && b.stall_ms() == 0.0,
              "the request boundary clears the per-request counters");
        check(b.holds(a) && b.find(0, 0) == a, "and keeps a copy that is still in flight");
        b.reset();
        check(b.in_flight() == 0 && b.valid(), "an engine reset frees every entry");
    }

    // ---- 43. v2 admission: a swap the old rule takes and the new rule refuses (bad by the numbers) -------------
    {
        // in: two uses 128 tokens apart, so its payback is exactly 2 and v1 admits it.  out: a staged resident
        // with one use, so v1's CPU-vs-copy veto is skipped and the density margin admits.  The measured copy
        // (0.5 ms per 100 bytes) buys less than the two CPU serves it saves (2 x 0.2 ms), so v2 refuses.
        auto build = [&](ExpertPolicy& p) {
            p.resize(4);
            p.set_half_life(256.f);
            p.set_clock(0);
            p.observe(0, 2);
            p.set_clock(128);
            p.observe(0, 2);
            p.observe(1, 1);
            p.refresh();
            settle_cost(p, 0.2f, 0.5f);
            p.set_copy_rate(0.005f);
        };
        ExpertPolicy old_rule;
        build(old_rule);
        old_rule.note_staged(1, 100.f);
        ExpertPolicy new_rule;
        build(new_rule);
        new_rule.set_admission(true);
        new_rule.note_staged(1, 100.f);
        const float best = std::max(new_rule.value(0), new_rule.value(1));
        check(new_rule.admit_ready(), "the value rule has its measured cost samples");
        check(near(new_rule.admit_value_per_byte(0, 100.f), 2.f * 0.2f / 100.f - 0.005f, 1e-6f),
              "the incoming value per byte is expected uses times host ms per serve, less the copy per byte");
        check(old_rule.worth_swap(0), "the old rule finds the newcomer worth a copy");
        check(old_rule.swap_wins(0, 100.f, 1, 100.f, best),
              "the old rule takes the swap the density margin and the staged grace allow");
        check(!new_rule.swap_wins(0, 100.f, 1, 100.f, best),
              "the new rule refuses: two CPU serves do not pay for the measured copy of 100 bytes");
    }

    // ---- 44. v2 admission: a swap the old rule refuses and the new rule takes (a copy that pays back) ----------
    {
        // The CPU serves one expert in 0.2 ms and a copy costs 0.5 ms, so v1's cost veto refuses every copy.
        // The newcomer recurs once per 50 tokens, so five uses inside the half-life pay the copy back; v2 admits.
        ExpertPolicy old_rule;
        old_rule.resize(4);
        old_rule.set_half_life(256.f);
        old_rule.observe(1, 1);          // the resident, one use at clock 0
        old_rule.set_clock(200);
        old_rule.observe(0, 1);
        old_rule.set_clock(250);
        old_rule.observe(0, 1);          // a 50-token rhythm
        old_rule.refresh();
        settle_cost(old_rule, 0.2f, 0.5f);
        old_rule.set_copy_rate(0.005f);
        const float best = std::max(old_rule.value(0), old_rule.value(1));
        check(old_rule.worth_swap(0), "the newcomer recurs inside the half-life");
        check(old_rule.serve_on_cpu(0), "one CPU serve is cheaper than one measured copy");
        check(!old_rule.swap_wins(0, 100.f, 1, 100.f, best),
              "the old rule refuses, because its veto compares one serve with one copy");

        ExpertPolicy new_rule;
        new_rule.resize(4);
        new_rule.set_half_life(256.f);
        new_rule.observe(1, 1);
        new_rule.set_clock(200);
        new_rule.observe(0, 1);
        new_rule.set_clock(250);
        new_rule.observe(0, 1);
        new_rule.refresh();
        settle_cost(new_rule, 0.2f, 0.5f);
        new_rule.set_copy_rate(0.005f);
        new_rule.set_admission(true);
        check(near(new_rule.expected_uses(0), 256.f / 50.f, 1e-3f),
              "five uses are expected inside one half-life");
        check(new_rule.swap_wins(0, 100.f, 1, 100.f, best),
              "the new rule takes it: five serves save more than the copy costs");
    }

    // ---- 45. v2 admission: before the cost samples exist it is exactly v1 --------------------------------
    {
        auto build = [](ExpertPolicy& p) {
            p.resize(4);
            p.set_half_life(256.f);
            p.set_clock(0);
            p.observe(0, 2);
            p.set_clock(128);
            p.observe(0, 2);
            p.observe(1, 1);
            p.set_clock(140);
            p.observe(2, 4);
            p.refresh();
        };
        ExpertPolicy v1;
        build(v1);
        ExpertPolicy v2;
        build(v2);
        v2.set_admission(true);
        check(!v2.admit_ready(), "with no cost sample the value rule is not ready");
        check(v2.swap_wins(0, 100.f, 1, 100.f, 0.5f) == v1.swap_wins(0, 100.f, 1, 100.f, 0.5f),
              "the cold-start fallback answers exactly as v1 for one pair");
        check(v2.swap_wins(2, 100.f, 1, 100.f, 0.5f) == v1.swap_wins(2, 100.f, 1, 100.f, 0.5f),
              "and for a second pair");
        check(v2.swap_wins(2, 300.f, 0, 100.f, 0.5f) == v1.swap_wins(2, 300.f, 0, 100.f, 0.5f),
              "and when the expert sizes differ");
    }

    // ---- 46. v2 admission: a bigger expert must clear a higher bar (value per byte, not per expert) -----------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_half_life(256.f);
        p.observe(1, 1);          // the resident
        p.set_clock(200);
        p.observe(0, 1);
        p.observe(2, 1);          // experts 0 and 2 have identical history
        p.set_clock(250);
        p.observe(0, 1);
        p.observe(2, 1);
        p.refresh();
        settle_cost(p, 0.2f, 0.5f);
        p.set_copy_rate(0.005f);
        p.set_admission(true);
        const float best = std::max(std::max(p.value(0), p.value(1)), p.value(2));
        const float small = p.admit_value_per_byte(0, 100.f);
        const float big = p.admit_value_per_byte(2, 300.f);
        check(small > 0.f, "the 100-byte expert is worth more than its copy");
        check(big < 0.f, "the identical 300-byte expert is not: the same saved ms spread over more bytes");
        check(small > big, "the bigger expert has the lower value per byte");
        check(p.swap_wins(0, 100.f, 1, 100.f, best), "the small expert is admitted");
        check(!p.swap_wins(2, 300.f, 1, 100.f, best), "the big one, with the same history, is refused");
    }

    // ---- 47. v2 admission: a predictor that has been wrong lately stops buying admissions -------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_admission(true);
        settle_cost(p, 2.0f, 0.1f);       // an expensive CPU serve, a cheap 100-byte copy
        p.set_copy_rate(0.001f);
        p.observe(1, 1);                  // the resident, one use
        p.note_staged(1, 300.f);          // and it holds its slot on a prediction: the stage grace applies
        p.note_prediction(0, 0.5f);       // the newcomer is named by the prediction channel, never routed
        const float best = std::max(p.value(0), p.value(1));
        check(p.swap_wins(0, 100.f, 1, 300.f, best),
              "a fresh predictor's credit buys the admission");
        // One confirmed and four dropped predictions on a scratch expert: measured precision is 1/5.
        p.note_staged(3, 10.f);
        p.note_stage_used(3);
        for (int k = 0; k < 4; ++k) {
            p.note_staged(3, 10.f);
            p.note_stage_dropped(3);
        }
        check(near(p.stage_precision(), 0.2f, 1e-6f), "the staged precision is the measured 1 of 5");
        check(near(p.prediction_credit(0), 0.5f * 0.2f, 1e-6f),
              "a wrong predictor's share is discounted to its measured precision");
        check(p.admit_value_per_byte(0, 100.f) > 0.f,
              "the copy is still cheap enough to be worth some value");
        check(!p.swap_wins(0, 100.f, 1, 300.f, best),
              "but the discounted prediction no longer clears the resident's keep value");
    }

    // ---- 48. v2 admission: the margin shrinks as the measured hit rate rises ------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        check(near(p.admit_margin(), kPolicyAdmitMarginMax, 1e-6f),
              "with no measured hits the margin is the widest, today's 1.25");
        p.note_hit();
        p.note_hit();
        p.note_hit();
        p.note_miss();
        const float three_of_four = p.admit_margin();
        check(three_of_four < kPolicyAdmitMarginMax && three_of_four > kPolicyAdmitMarginMin,
              "a measured 75% hit rate puts the margin between the bounds");
        for (int k = 0; k < 100; ++k) p.note_hit();
        check(p.admit_margin() < three_of_four, "a higher measured hit rate shrinks it further");
        check(p.admit_margin() >= kPolicyAdmitMarginMin - 1e-6f, "and it never falls below a bare tie");
    }

    // ---- 49. v2 admission: a frozen cache (--expert-swaps 0) admits nothing ----------------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_half_life(256.f);
        p.observe(1, 1);
        p.set_clock(200);
        p.observe(0, 1);
        p.set_clock(250);
        p.observe(0, 1);
        p.refresh();
        settle_cost(p, 0.2f, 0.5f);
        p.set_copy_rate(0.005f);
        p.set_admission(true);
        const float best = std::max(p.value(0), p.value(1));
        check(p.swap_wins(0, 100.f, 1, 100.f, best, 4),
              "with a swap slot the same swap is admitted");
        check(!p.swap_wins(0, 100.f, 1, 100.f, best, 0),
              "with no swap slot the cache is frozen and nothing is admitted");
    }

    // ---- 50. resize() is a fresh table: no state from the previous geometry survives ---------------------------
    {
        ExpertPolicy p;
        p.resize(4);
        p.set_half_life(1024.f);
        p.set_stage_budget(1000.f);
        p.observe(0, 8);
        p.advance(100);
        p.note_cost(2.f, 0.5f);
        p.note_staged(0, 100.f);
        p.note_hit();
        p.note_miss();
        p.note_copy_in(1, 10.0);
        p.note_host_serve(1, 2.f);
        p.note_prediction(1, 0.5f);
        check(p.clock() == 100 && near(p.half_life(), 1024.f), "the first table took the setup");
        p.resize(4);   // a new geometry, as a new model or a test would pass
        check(p.clock() == 0, "a resize resets the clock");
        check(near(p.half_life(), 256.f), "a resize resets the half-life to its neutral start");
        check(!p.cost_known() && p.cpu_ms() == 0.f && p.copy_ms() == 0.f, "a resize forgets the cost sample");
        check(near(p.staged_bytes(), 0.f, 1e-6f) && !p.staged(0), "a resize forgets a staged expert's bytes");
        check(near(p.stage_conf(), 0.5f, 1e-6f), "a resize resets the stage confidence");
        check(p.hits() == 0 && p.misses() == 0, "a resize clears the request counters");
        check(p.swaps_in() == 0 && near((float) p.copied_bytes(), 0.f), "a resize clears the copy counters");
        check(p.host_serves() == 0 && p.host_ms() == 0.f, "a resize clears the host counters");
        check(p.guess_notes() == 0 && p.guess_hits() == 0, "a resize clears the guess counters");
        check(p.frequency(0) == 0.f && p.fast_frequency(0) == 0.f && p.slow_frequency(0) == 0.f,
              "a resize clears the tracks");
    }

    // ---- 51. a guess below the staging floor is no longer an active note ----------------------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.note_prediction(0, kPolicyGuessShare);
        check(p.guess_notes() == 1, "the first guess is a note");
        // Six half-lives take a 0.50 share to 0.0078, below the 0.05 staging floor.
        p.fade_prediction((std::int64_t) (kPolicyGuessHalf * 6.f));
        check(near(p.predicted(0), 0.f, 1e-7f),
              "a guess below the staging floor is dropped, not left as a residue");
        p.note_prediction(0, kPolicyGuessShare);
        check(p.guess_notes() == 2, "a fresh guess after the old one faded is counted as a new note");
        p.observe(0);
        check(p.guess_hits() == 1, "the pass confirms it once");
        check(p.guess_recall() <= 1.f, "the measured recall never exceeds one");
    }

    // ---- 52. a non-finite cost sample is ignored, not averaged into the veto ------------------------------------
    {
        ExpertPolicy p;
        p.resize(2);
        p.note_cost(std::numeric_limits<float>::infinity(), 1.f);
        check(!p.cost_known(), "an infinite CPU cost sample is ignored");
        p.note_cost(1.f, std::numeric_limits<float>::quiet_NaN());
        check(!p.cost_known(), "a NaN copy cost sample is ignored");
        p.note_cost(1.f, 1.f);
        check(p.cost_known(), "a finite sample is still taken");
    }

    // ---- 53. the half-life adapts inside one long answer, on a 256-token cadence --------------------------------
    {
        ExpertPolicy p;
        p.resize(1);
        p.set_half_life(128.f);
        p.observe(0);
        p.advance(64);
        p.observe(0);   // every 64 tokens: the target is 4 * 64 = 256
        const float h0 = p.half_life();
        check(near(h0, 128.f), "the half-life starts where it was set");
        p.advance(128);   // 128 written tokens: below the cadence
        check(near(p.half_life(), h0, 1e-5f),
              "a 128-token advance alone does not reach the adaptive cadence");
        p.advance(256);   // 384 accumulated: one cadence step, with no explicit adapt_half_life()
        const float h1 = p.half_life();
        check(h1 > h0,
              "256 written tokens adapt the half-life toward the measured rhythm with no explicit call");
        check(near(h1, h0 * (1.f + kPolicyHalfStep), 1e-3f),
              "the inner step is the same bounded quarter step, toward 4 * 64 = 256");
        check(h1 <= h0 * (1.f + kPolicyHalfStep) + 1e-3f,
              "the inner cadence never exceeds one bounded step");
        const float h2 = p.half_life();
        p.advance(100000);   // a prefill-sized jump: one step, never 390 median passes
        check(p.half_life() <= h2 * (1.f + kPolicyHalfStep) + 1e-3f,
              "a huge clock jump takes at most one bounded half-life step");
    }

    // ---- 54. batched decay is value-exact: one jump equals the same tokens in 128-token steps -------------------
    {
        auto build = [](ExpertPolicy& p) {
            p.resize(4, 2);
            p.enable_predictors(true, false, false);
            p.set_half_life(256.f);
            const int zero[] = {0};
            const int two[] = {0};
            for (int t = 0; t < 20; ++t) {   // a stable pair at count 20
                p.layer_learn_row(0, 0, zero, 1, false);
                p.layer_learn_row(1, 0, two, 1, true);
            }
            const int a[] = {1};
            const int b[] = {1};
            p.layer_learn_row(0, 0, a, 1, false);
            p.layer_learn_row(1, 0, b, 1, true);   // a second pair, count one
            p.observe(0, 40);
            p.observe(2, 3);
        };
        const std::int64_t jumps[2] = {256, 512};
        for (std::int64_t jump : jumps) {
            ExpertPolicy one;
            build(one);
            one.advance(jump);
            ExpertPolicy split;
            build(split);
            for (std::int64_t done = 0; done < jump; done += 128) split.advance(128);
            check(near(one.frequency(0), split.frequency(0), 1e-5f),
                  "one jump and 128-token steps give the same medium count");
            check(near(one.fast_frequency(0), split.fast_frequency(0), 1e-5f),
                  "one jump and 128-token steps give the same fast count");
            check(near(one.slow_frequency(0), split.slow_frequency(0), 1e-5f),
                  "one jump and 128-token steps give the same slow count");
            check(one.layer_count(0, 0, 0) == split.layer_count(0, 0, 0),
                  "one jump and 128-token steps give the same transition count");
            check(one.layer_count(0, 1, 1) == split.layer_count(0, 1, 1),
                  "the count of one pair survives either split");
        }
    }

    // ---- 55. the transition decay is the closed form, value-exact over a multi-half-life jump -------------------
    {
        ExpertPolicy p;
        p.resize(4, 2);
        p.enable_predictors(true, false, false);
        const int zero[] = {0};
        const int two[] = {0};
        for (int t = 0; t < 20; ++t) {
            p.layer_learn_row(0, 0, zero, 1, false);
            p.layer_learn_row(1, 0, two, 1, true);
        }
        const int a[] = {1};
        const int b[] = {1};
        p.layer_learn_row(0, 0, a, 1, false);
        p.layer_learn_row(1, 0, b, 1, true);
        check(p.layer_count(0, 0, 0) == 20, "a stable pair reached count 20");
        check(p.layer_count(0, 1, 1) == 1, "the one-off pair sits at count one");
        p.advance((std::int64_t) (3 * kPolicyLayerHalf));
        check(p.layer_count(0, 0, 0) == 3,
              "three half-lives take count 20 to ceil(20 / 8) = 3, the closed form");
        check(p.layer_count(0, 1, 1) == 1, "three half-lives leave a count of one at one");
    }

    // ---- 56. v2 admission at the measured 8 GB rates: v1 freezes the set, v2 keeps a hot expert moving ----------
    {
        const float expert_bytes = 1.64f * 1024.f * 1024.f;   // one Qwen4 expert, Q4_K gate/up + Q5_K down
        auto build = [&](ExpertPolicy& p) {
            p.resize(4);
            p.set_half_life(610.f);   // the session's own half-life from the run's log
            p.observe(1, 1);          // the resident
            p.set_clock(572);
            p.observe(0, 1);
            p.set_clock(580);
            p.observe(0, 1);          // the newcomer recurs every 8 tokens
            p.refresh();
            settle_cost(p, 0.05f, 0.10f);   // measured: CPU serve 0.05 ms, a copy 0.10 ms
            p.set_copy_rate(0.10f / expert_bytes);
        };
        ExpertPolicy v1;
        build(v1);
        const float best = std::max(v1.value(0), v1.value(1));
        check(v1.serve_on_cpu(0), "at the run's rates one CPU serve is cheaper than one copy");
        check(!v1.swap_wins(0, expert_bytes, 1, expert_bytes, best),
              "v1 refuses, so the set freezes even for an expert used every 8 tokens");
        ExpertPolicy v2;
        build(v2);
        v2.set_admission(true);
        check(v2.admit_ready(), "the measured copy rate and serve cost make v2 ready");
        check(v2.swap_wins(0, expert_bytes, 1, expert_bytes, best),
              "v2 admits: 76 uses inside the half-life pay the copy back many times");
    }

    // ---- 57. the tunables: defaults are the shipped constants, and each knob moves only its own rule --------
    {
        ExpertPolicy p;
        p.resize(8);
        check(near(p.half_min(), kPolicyHalfMin) && near(p.half_max(), kPolicyHalfMax) &&
                  near(p.half_step(), kPolicyHalfStep) && p.adapt_every() == kPolicyAdaptEvery &&
                  p.admit_margin_setting() == 0.f && near(p.margin_setting(), kPolicyMargin) &&
                  near(p.stage_min_share(), kPolicyStageConfMin),
              "an untouched policy carries every shipped constant, so no arch moves by default");
        // A floor of 16 and a ceiling of 1024 bound a nudge in both directions.
        p.set_half_life(256.f);
        p.set_half_bounds(16.f, 1024.f);
        p.nudge_half_life(100.f);
        check(near(p.half_life(), 1024.f), "a nudge stops at the tuned ceiling");
        p.nudge_half_life(0.f);
        check(near(p.half_life(), 1024.f), "a zero factor is not a nudge");
        p.nudge_half_life(0.000001f);
        check(near(p.half_life(), 16.f), "a shrinking nudge stops at the tuned floor");
        // The step and the bounds steer adapt_half_life itself.
        ExpertPolicy q;
        q.resize(40);
        q.set_half_bounds(16.f, 1024.f);
        q.set_half_step(0.5f);
        q.set_half_life(128.f);
        q.set_clock(0);
        for (std::size_t i = 0; i < q.size(); ++i) q.observe(i);
        q.set_clock(64);
        for (std::size_t i = 0; i < q.size(); ++i) q.observe(i);
        q.adapt_half_life();
        check(near(q.half_life(), 192.f), "a half-step moves half of the way to a 256-token target");
    }
    {
        // The inner cadence: a 32-token rhythm adapts within one short answer when the cadence is 32.
        ExpertPolicy p;
        p.resize(8);
        p.set_half_bounds(16.f, 4096.f);
        p.set_adapt_every(32);
        p.set_half_life(32.f);
        p.set_clock(0);
        for (std::size_t i = 0; i < p.size(); ++i) p.observe(i);
        p.advance(15);
        for (std::size_t i = 0; i < p.size(); ++i) p.observe(i);   // a 15-token rhythm: target 60
        p.advance(16);
        check(near(p.half_life(), 32.f), "under the cadence no inner step runs");
        p.advance(1);
        check(near(p.half_life(), 40.f), "at the tuned cadence the first step is a quarter of the way");
    }
    {
        // A fixed admission margin overrides the hit-rate one; the eviction margin overrides v1's constant.
        ExpertPolicy p;
        p.resize(4);
        p.set_admission(true);
        p.set_admit_margin(2.5f);
        check(near(p.admit_margin(), 2.5f), "a fixed admission margin is what the rule uses");
        p.note_hit();
        for (int k = 0; k < 100; ++k) p.note_miss();   // a low hit rate would raise the automatic margin
        check(near(p.admit_margin(), 2.5f), "the fixed margin ignores the hit rate");
        p.set_admit_margin(0.f);
        check(p.admit_margin() > 1.2f, "back to automatic, a low hit rate widens the bar");
        p.set_margin(2.f);
        check(near(p.margin_setting(), 2.f), "the v1 margin takes its tuned value");
        p.set_margin(0.5f);
        check(near(p.margin_setting(), kPolicyMargin), "a margin under 1 is refused, not applied");
    }
    {
        // The stage floor keeps part of a budget usable when the predictions have gone badly.
        ExpertPolicy p;
        p.resize(4);
        p.set_stage_budget(1024.f);
        p.set_stage_min_share(0.5f);
        check(near(p.stage_room(), 512.f), "a confirmed-poor predictor still gets the tuned floor");
        check(near(p.stage_min_share(), 0.5f), "the floor reads back");
    }

    if (failures == 0) std::printf("expert_policy_test: ok\n");
    return failures == 0 ? 0 : 1;
}
