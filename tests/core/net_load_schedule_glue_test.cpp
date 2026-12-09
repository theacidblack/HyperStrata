// tests/core/net_load_schedule_glue_test.cpp - the scheduler glue's deadline/class mapping.
//
// Pins the two pure functions the engine's copy-issuance uses to feed the deadline scheduler:
// class_of(page_warm, predicted) and deadline_of(now, ahead_layers, layer_ms).
// A change that flips a class or mis-scales the deadline fails here. No card, no clock, no engine.

#include "runtime/net_load/schedule_glue.hpp"

#include <cmath>
#include <cstdio>

namespace nl = hyper::net_load;

namespace {
int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-80s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("net_load_schedule_glue_test\n");
    // A file-page warm is always a guess; a predicted expert is warm unless it is a page warm.
    check(nl::class_of(true, true) == nl::TransferClass::Guess, "page warm + predicted is Guess");
    check(nl::class_of(true, false) == nl::TransferClass::Guess, "page warm is Guess");
    check(nl::class_of(false, true) == nl::TransferClass::Warm, "predicted, resident path is Warm");
    check(nl::class_of(false, false) == nl::TransferClass::Mandatory, "a mandatory swap is Mandatory");
    // The deadline is now + ahead layers, each a layer time.
    check(nl::deadline_of(10.0, 0, 0.25) == 10.0, "ahead 0 is now");
    check(std::fabs(nl::deadline_of(10.0, 2, 0.25) - 10.5) < 1e-9, "ahead 2 at 0.25 ms is now + 0.5");
    // Degenerate inputs clamp instead of producing a past or negative deadline.
    check(nl::deadline_of(10.0, -3, 0.25) == 10.0, "negative ahead clamps to now");
    check(nl::deadline_of(10.0, 2, -1.0) == 10.0, "negative layer_ms clamps to now");
    // Each channel's class carries a prefetch cap: expert 4, KV 2, drafter 1 layers.
    check(nl::Scheduler::cap(nl::class_of(false, false)) == 4, "the mandatory/expert channel caps at 4 layers");
    check(nl::Scheduler::cap(nl::class_of(false, true)) == 2, "the warm/KV channel caps at 2 layers");
    check(nl::Scheduler::cap(nl::class_of(true, true)) == 1, "the guess/drafter channel caps at 1 layer");
    std::printf(g_fail ? "net_load_schedule_glue_test: %d FAILED\n" : "net_load_schedule_glue_test: %d checks\n",
                g_fail ? g_fail : g_checks);
    return g_fail ? 1 : 0;
}
