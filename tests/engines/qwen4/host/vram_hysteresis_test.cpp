// tests/engines/qwen4/host/vram_hysteresis_test.cpp - the VRAM-squeeze confirmation pin.
//
// The logged run of 2026-12-09 evicted the expert cache at the start of every request and paid for
// it mid-decode with swaps; the shrink decision only runs on a squeeze that is confirmed over two
// consecutive sightings.  This test fails when the confirmation is reverted to a single sighting.
// It is a pure helper: no card, no server, no model file.
#include "runtime/engine/experts/vram_hysteresis.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char* name, int64_t free_mib, int64_t threshold) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (free=%lld threshold=%lld)\n", name, (long long) free_mib,
                     (long long) threshold);
        ++failures;
    }
}
}  // namespace

int main() {
    using hyper::qwen4::squeeze_confirmed;
    const int64_t threshold = 48;   // quarter of a 192 MiB reserve, the logged run's contract

    // One sighting below the threshold is the previous answer's tail: it must NOT confirm.
    int streak = 0;
    check(!squeeze_confirmed(streak, 30, threshold), "first sighting below threshold", 30, threshold);
    check(streak == 1, "sighting registers the streak", 30, threshold);

    // A second consecutive sighting confirms the squeeze.
    check(squeeze_confirmed(streak, 30, threshold), "second sighting confirms", 30, threshold);
    check(streak == 2, "streak stays at two", 30, threshold);

    // Any sighting at or above the threshold resets the streak.
    streak = 5;
    check(!squeeze_confirmed(streak, threshold, threshold), "at threshold is not a squeeze", threshold,
          threshold);
    check(!squeeze_confirmed(streak, 30, threshold), "first sighting after reset", 30, threshold);
    check(streak == 1, "reset clears the streak", 30, threshold);

    // A squeeze that comes and goes with the streak intact is still refused: the interval between
    // the two sightings must be consecutive, not merely total.
    streak = 0;
    check(!squeeze_confirmed(streak, 60, threshold), "above threshold breaks conformance", 60, threshold);
    check(!squeeze_confirmed(streak, 30, threshold), "non-consecutive is refused", 30, threshold);

    if (failures == 0) {
        std::printf("PASS vram hysteresis: 7 checks\n");
        return 0;
    }
    std::fprintf(stderr, "PASS %d failures\n", failures);
    return 1;
}