// tests/engines/qwen4/host/vram_hysteresis_test.cpp - the VRAM-squeeze confirmation pin.
//
// The logged run of 2026-12-09 evicted the expert cache at the start of every request and paid for
// it mid-decode with swaps; the shrink decision only runs on a squeeze that is confirmed over two
// consecutive sightings.  This test fails when the confirmation is reverted to a single sighting.
// It is a pure helper: no card, no server, no model file.
#include "runtime/engine/experts/vram_hysteresis.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
int checks = 0;
void check(bool ok, const char* name, int64_t free_mib, int64_t threshold) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (free=%lld threshold=%lld)\n", name, (long long) free_mib,
                     (long long) threshold);
        ++failures;
    }
}
void check_bool(bool ok, const char* name) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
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

    // The long-context floor, pinned against the owner's 2026-12-09 run: 1950..1965 slots at about
    // 3.5 GiB decoded at 36..43 t/s; 1005 slots at 1.81 GiB decoded at 2.4 t/s.  A shrink may not
    // take the cache below kExpertCacheFloorSlots (1536), about 2.75 GiB at the recorded slot size.
    using hyper::qwen4::cache_shrink_bytes;
    using hyper::qwen4::kExpertCacheFloorSlots;
    using hyper::qwen4::plan_cache_shrink;
    const size_t gib = size_t(1) << 30;
    const size_t want = gib;
    const size_t healthy = 7 * gib / 2;   // 3.5 GiB

    // Already below the floor: the squeezed 1005-slot cache refuses the whole shrink.
    check_bool(cache_shrink_bytes(want, 2 * gib, 1005, true) == 0, "floor refuses under the floor");
    check_bool(cache_shrink_bytes(want, 2 * gib, 1005, false) == want, "flag off keeps the old decision");

    // At the healthy size the floor lets go only what lies above 1536 slots, never the whole request.
    const size_t allowed = cache_shrink_bytes(want, healthy, 1950, true);
    check_bool(allowed > 0 && allowed < want, "floor clamps a shrink above the floor");
    const size_t slot = healthy / 1950;
    check_bool((healthy - allowed) / slot >= (size_t) kExpertCacheFloorSlots, "floor keeps 1536 slots");

    // The shrink decision is a request-boundary act: inside a read (all its chunks) it is refused,
    // between requests it is allowed.
    check_bool(plan_cache_shrink(want, 3 * gib, 1950, true, true) == 0, "shrink refused inside a read");
    check_bool(plan_cache_shrink(want, 3 * gib, 1950, true, false) > 0, "shrink allowed between requests");

    if (failures == 0) {
        std::printf("PASS vram hysteresis: %d checks\n", checks);
        return 0;
    }
    std::fprintf(stderr, "PASS %d failures\n", failures);
    return 1;
}