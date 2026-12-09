// tests/engines/qwen4/host/qwen4_lane_tier_test.cpp - the Qwen4 tier registry is the only place a lane's
// optional kernel tier is written down, and gdn_mma_arch asks it instead of testing a captured architecture.
//
// Why this law: the GDN prefill schedule, the one-block argmax, the NVFP4 halves tile and the FP4 prompt
// product are opt-in tiers.  Each used to be a `major == 8` / `cc == 860` test (or a lane list) inside a
// kernel file, which is how a fast path reaches a lane it cannot run, or a lane loses its fallback with
// the check.  The fix moved every one of them into platform/gpu_tier.hpp, keyed by lane, so the card is
// resolved once and every other lane falls back to its correct portable arm.  Reverting any row, the
// Feature enum, feature_on's switch, or gdn_mma_arch fails this test.
//
// Host only: no card, no driver.  A synthetic lane feeds the resolver so a lane the machine lacks is
// still covered.
#include "platform/gpu_tier.hpp"
#include "kernels/gdn/gdn_mma_policy.hpp"

#include <cstdio>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    using hyper::core::Feature;
    using hyper::core::LaneRules;
    using hyper::core::feature_on;
    using hyper::core::lane_rules;
    using hyper::core::TierFlags;

    std::printf("qwen4_lane_tier_test\n");

    // What each supported lane must report.  A feature is on for the lane that measured it and off for
    // every other lane, whose kernel file then takes the portable arm (gdn_single, the plain argmax, the
    // LUT tiles, the int8 NVFP4 tiles).
    struct Exp {
        int cc;
        bool gdn_mma, argmax_rows, nvfp4_halves, nvfp4_fp4;
    };
    static const Exp kExpect[] = {
        {60, false, false, false, false},    // Pascal (GP100)
        {61, false, false, false, false},    // Pascal (GP10x)
        {70, false, false, false, false},    // Volta
        {75, false, false, false, false},    // Turing
        {80, false, true, false, false},     // Ampere data centre
        {86, true, true, true, false},       // Ampere consumer (owner rig)
        {89, true, true, false, false},      // Ada
        {90, false, false, false, false},    // Hopper
        {100, false, false, false, false},   // Blackwell data centre
        {103, false, false, false, false},   // Blackwell Ultra
        {120, true, false, false, true},     // Blackwell consumer
    };

    for (const Exp& e : kExpect) {
        const LaneRules* r = lane_rules(e.cc);
        check(r != nullptr, "lane " + std::to_string(e.cc) + " has a tier row");
        if (!r) continue;
        check(feature_on(Feature::gdn_mma, r, TierFlags{}) == e.gdn_mma,
              "lane " + std::to_string(e.cc) + " gdn_mma row is " + (e.gdn_mma ? "on" : "off"));
        check(feature_on(Feature::argmax_rows, r, TierFlags{}) == e.argmax_rows,
              "lane " + std::to_string(e.cc) + " argmax_rows row is " + (e.argmax_rows ? "on" : "off"));
        check(feature_on(Feature::nvfp4_halves, r, TierFlags{}) == e.nvfp4_halves,
              "lane " + std::to_string(e.cc) + " nvfp4_halves row is " + (e.nvfp4_halves ? "on" : "off"));
        check(feature_on(Feature::nvfp4_fp4, r, TierFlags{}) == e.nvfp4_fp4,
              "lane " + std::to_string(e.cc) + " nvfp4_fp4 row is " + (e.nvfp4_fp4 ? "on" : "off"));
        // The policy the GDN adapter calls must agree with the registry row, lane for lane.
        check(hyper::kernels::gdn_mma_arch(e.cc / 10, e.cc % 10) == e.gdn_mma,
              "gdn_mma_arch(" + std::to_string(e.cc / 10) + ", " + std::to_string(e.cc % 10) +
                  ") agrees with lane " + std::to_string(e.cc) + "'s row");
    }

    // A lane the table does not carry is not a silent yes: gdn_mma_arch returns false and the adapter keeps
    // gdn_single, which is the correct fallback, never a wrong answer.
    for (int cc : {72, 110, 121, 0}) {
        check(lane_rules(cc) == nullptr, "lane " + std::to_string(cc) + " is outside the table");
        check(!hyper::kernels::gdn_mma_arch(cc / 10, cc % 10),
              "gdn_mma_arch refuses unknown lane " + std::to_string(cc));
    }

    // A synthetic lane proves feature_on reads the row it is handed, not a captured global: the table can
    // grow or lose a row and every caller follows it.
    {
        LaneRules all_on{};
        all_on.cc = 999;
        all_on.gdn_mma = all_on.argmax_rows = all_on.nvfp4_halves = all_on.nvfp4_fp4 = true;
        check(feature_on(Feature::gdn_mma, &all_on, TierFlags{}), "synthetic lane: gdn_mma follows its row");
        check(feature_on(Feature::nvfp4_halves, &all_on, TierFlags{}), "synthetic lane: nvfp4_halves follows its row");
        LaneRules all_off{};
        all_off.cc = 998;
        check(!feature_on(Feature::argmax_rows, &all_off, TierFlags{}), "synthetic lane: a false row stays off");
        // HYPER_KERNEL_TIER=off pins every lane to the portable tier, whatever its row says.
        TierFlags forced;
        forced.forced_off = true;
        check(!feature_on(Feature::gdn_mma, &all_on, forced), "forced_off pins the portable tier even on an on row");
        check(!feature_on(Feature::nvfp4_fp4, &all_on, forced), "forced_off pins nvfp4_fp4 too");
    }

    if (g_fail) {
        std::printf("qwen4_lane_tier_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_lane_tier_test: %d checks, all passed\n", g_checks);
    return 0;
}
