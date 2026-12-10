// tests/engines/qwen4/host/qwen4_low_residency_rules_test.cpp - the low-residency cache rules.
//
// LEVER-cache-policy.md found two missing rules against the reference engine: no swap-rate damper while the
// cache holds under a quarter of the table (swap pace 32 below 25%, 16 below 12.5%, 0 at zero slots), and an
// adaptive half-life that could lengthen into a frozen hot set at that residency. Both now exist behind compiled
// constants, and both are required to be inert at or above 25% residency: that half of this test is the guard
// that the shipped behaviour above the line is unchanged. Pure helper: no card, no model file, no clock.
#include "experts/policy/value.hpp"

#include <cstdint>
#include <cstdio>

namespace {
int failures = 0;
int checks = 0;

void check_int(int got, int want, const char* name, int resident, int total) {
    ++checks;
    if (got != want) {
        std::fprintf(stderr, "FAIL %s (resident=%d total=%d): got %d want %d\n", name, resident, total, got, want);
        ++failures;
    }
}

void check_float(float got, float want, const char* name, int resident, int total) {
    ++checks;
    if (got != want) {
        std::fprintf(stderr, "FAIL %s (resident=%d total=%d): got %.3f want %.3f\n", name, resident, total,
                     (double) got, (double) want);
        ++failures;
    }
}
}  // namespace

int main() {
    using hyper::core::kPolicyLowResidencyHalfMax;
    using hyper::core::kPolicyLowResidencyHalfMin;
    using hyper::core::kPolicyLowResidencySwapCap;
    using hyper::core::kPolicyLowResidencySwapCapTight;
    using hyper::core::policy_low_residency;
    using hyper::core::policy_low_residency_half_life;
    using hyper::core::policy_low_residency_swap_cap;

    // The table is Qwen4's: 10,496 experts. The resident counts below are its recorded 1,553 (14.8%) and the
    // neighbours the rule names: zero, 12.4%, 14.8%, 25.0% and 40%.
    const int total = 10496;
    const int r_zero = 0;
    const int r_124 = 1302;   // 12.405%
    const int r_148 = 1553;   // 14.796%
    const int r_250 = 2624;   // 25.000% exactly
    const int r_400 = 4198;   // 39.996%

    // The compiled constants, so a reader sees the rule and the numbers in one place.
    check_int(kPolicyLowResidencySwapCap, 32, "constant: damper cap", r_148, total);
    check_int(kPolicyLowResidencySwapCapTight, 16, "constant: tight damper cap", r_124, total);
    check_float(kPolicyLowResidencyHalfMin, 128.f, "constant: half-life floor", r_148, total);
    check_float(kPolicyLowResidencyHalfMax, 256.f, "constant: half-life ceiling", r_148, total);

    // ---- the swap damper ---------------------------------------------------------------------------------------
    // 0%: the cache holds no slot, so it stops moving entirely, whatever pace it was given.
    check_int(policy_low_residency_swap_cap(64, r_zero, total), 0, "damper 0% from 64", r_zero, total);
    check_int(policy_low_residency_swap_cap(4, r_zero, total), 0, "damper 0% from 4", r_zero, total);

    // 12.4% (under an eighth): 16.
    check_int(policy_low_residency_swap_cap(64, r_124, total), 16, "damper 12.4% from 64", r_124, total);
    // 14.8% (over an eighth, under a quarter): 32.
    check_int(policy_low_residency_swap_cap(64, r_148, total), 32, "damper 14.8% from 64", r_148, total);

    // The damper never widens a budget that is already tighter.
    check_int(policy_low_residency_swap_cap(8, r_148, total), 8, "damper 14.8% keeps an 8", r_148, total);
    check_int(policy_low_residency_swap_cap(4, r_124, total), 4, "damper 12.4% keeps a 4", r_124, total);

    // 25.0% exactly is NOT low: the boundary belongs to the shipped behaviour.
    check_int(policy_low_residency_swap_cap(64, r_250, total), 64, "damper 25.0% unchanged", r_250, total);
    check_int(policy_low_residency_swap_cap(64, r_400, total), 64, "damper 40% unchanged", r_400, total);

    // ---- the half-life clamp -----------------------------------------------------------------------------------
    // 0%: under the low line, so the clamp applies; a zero-slot cache still keeps a short memory.
    check_float(policy_low_residency_half_life(64.f, r_zero, total), 128.f, "half 0% floor", r_zero, total);
    check_float(policy_low_residency_half_life(2048.f, r_zero, total), 256.f, "half 0% ceiling", r_zero, total);

    // 12.4% and 14.8%: held inside 128..256, an inside value passes through.
    check_float(policy_low_residency_half_life(2048.f, r_124, total), 256.f, "half 12.4% ceiling", r_124, total);
    check_float(policy_low_residency_half_life(256.f, r_148, total), 256.f, "half 14.8% at ceiling", r_148, total);
    check_float(policy_low_residency_half_life(200.f, r_148, total), 200.f, "half 14.8% inside", r_148, total);
    check_float(policy_low_residency_half_life(64.f, r_148, total), 128.f, "half 14.8% floor", r_148, total);

    // 25.0% and 40%: the value is returned as it came in, the shipped behaviour.
    check_float(policy_low_residency_half_life(2048.f, r_250, total), 2048.f, "half 25.0% unchanged", r_250, total);
    check_float(policy_low_residency_half_life(64.f, r_250, total), 64.f, "half 25.0% low unchanged", r_250, total);
    check_float(policy_low_residency_half_life(4096.f, r_400, total), 4096.f, "half 40% unchanged", r_400, total);
    check_float(policy_low_residency_half_life(128.f, r_400, total), 128.f, "half 40% floor unchanged", r_400, total);

    // ---- the residency test and the boundary -------------------------------------------------------------------
    check_int(policy_low_residency(r_zero, total) ? 1 : 0, 1, "low: 0%", r_zero, total);
    check_int(policy_low_residency(r_148, total) ? 1 : 0, 1, "low: 14.8%", r_148, total);
    check_int(policy_low_residency(r_250, total) ? 1 : 0, 0, "not low: 25.0%", r_250, total);
    // 12.5% exactly is the tight boundary, not a tight residency.
    check_int(policy_low_residency_swap_cap(64, 1312, total), 32, "12.5% exactly damps to 32", 1312, total);
    // An unread shape (total 0) leaves both rules off.
    check_int(policy_low_residency_swap_cap(64, 0, 0), 64, "no shape: damper off", 0, 0);
    check_float(policy_low_residency_half_life(2048.f, 0, 0), 2048.f, "no shape: half unchanged", 0, 0);

    if (failures == 0) {
        std::printf("PASS qwen4 low-residency rules: %d checks\n", checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED qwen4 low-residency rules: %d of %d checks\n", failures, checks);
    return 1;
}
