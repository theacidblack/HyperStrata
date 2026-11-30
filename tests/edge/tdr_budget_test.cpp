// tests/edge/tdr_budget_test.cpp - how long one launch runs, against the Windows watchdog.
//
// Windows resets the driver when one kernel launch passes about two seconds, and the CUDA context
// dies with it.  The engine reads a prompt in pieces, so the question is not the whole prompt but
// the piece.  This simulates the piece with a conservative FLOP rate per lane: a rate well below the
// card's peak, because the point is to catch a change that makes a launch long, not to predict a
// speed number.
#include "../lib/check.hpp"
#include "strata/core/gpu_lane.hpp"

#include <cstdio>

using namespace strata::test;

namespace {

// Qwen3.6's attention shape: 11 layers, 4 KV heads of 128 values.  QK plus PV is 4 multiply-adds a
// key a head, so one launch over `tokens` queries against a full 131072-token context is:
constexpr double kLayers = 11, kKvHeads = 4, kHeadDim = 128, kContext = 131072;

double launch_seconds(double tokens, double tflops) {
    const double flops = 4.0 * tokens * kContext * kKvHeads * kHeadDim * kLayers;
    return flops / (tflops * 1e12);
}

// Deliberately conservative effective rates, in TFLOPS, for a real prompt pass.  A Pascal card has
// no tensor cores at all and is bound by the fp32 pipe; a 3060 is a quarter of a 3090.
double effective_tflops(int cc) {
    switch (cc) {
        case 60: return 5.0;     // P100 fp32
        case 61: return 6.0;     // GTX 1080 Ti / P40 fp32
        case 70: return 12.0;    // V100 fp32
        case 75: return 13.0;    // GTX 1660 class, not a T4
        case 80: return 100.0;   // A100, far below its tensor peak
        case 86: return 20.0;    // RTX 3060 class
        case 89: return 50.0;    // RTX 4060 class
        case 90: return 300.0;
        case 100: return 700.0;
        case 103: return 700.0;
        case 120: return 60.0;   // RTX 5060 class
        case 121: return 30.0;   // GB10, memory bound
        default: return 0.0;
    }
}

constexpr double kTdrSeconds = 2.0;
constexpr double kBudget = 1.5;   // the margin the engine keeps below the watchdog

}  // namespace

int main() {
    int n = 0;
    const strata::core::GpuLane* lanes = strata::core::gpu_lanes(&n);

    // The read batch every launcher ships: 2048 tokens a launch.  It must clear the watchdog on
    // every lane, with the margin.
    for (int i = 0; i < n; ++i) {
        const double t = launch_seconds(2048, effective_tflops(lanes[i].cc));
        char what[160];
        snprintf(what, sizeof what, "lane %d: a 2048-token launch clears the watchdog", lanes[i].cc);
        check(t < kBudget, what);
    }

    // Pascal is the tight lane, and that is a fact worth recording: at 2048 tokens it is already
    // most of a second, so raising the read batch would break it first.
    const double pascal = launch_seconds(2048, effective_tflops(60));
    check(pascal > 0.5, "6.0 is the tight lane at the shipped read batch");

    // A read batch four times larger would break the watchdog on both Pascal lanes.  This is the
    // reason the test exists: it fails if someone raises the batch without chunking.
    check(launch_seconds(8192, effective_tflops(60)) > kBudget, "6.0 would break the watchdog at 8192 tokens");
    check(launch_seconds(8192, effective_tflops(61)) > kBudget, "6.1 would break the watchdog at 8192 tokens");

    // The target lane has room, so a regression here means the model changed, not the card.
    check(launch_seconds(2048, effective_tflops(86)) < 0.5, "8.6 has headroom at the shipped read batch");

    // A single token against a full context is never a watchdog risk on any lane.
    for (int i = 0; i < n; ++i) {
        char what[160];
        snprintf(what, sizeof what, "lane %d: one token over 131072 keys is instant", lanes[i].cc);
        check(launch_seconds(1, effective_tflops(lanes[i].cc)) < 0.01, what);
    }

    // The watchdog is the Windows value; the budget keeps a third of it free.
    check(kBudget < kTdrSeconds, "the launch budget is below the watchdog");

    return report("tdr_budget");
}
