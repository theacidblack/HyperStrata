// tests/engines/qwen4/host/keepwarm_test.cpp - the idle keep-warm's rules.
//
// A request after an idle spell paid seconds of 0 t/s: the driver demotes an idle process's VRAM.  The
// engine answers with a background touch (runtime/engine/keepwarm.hpp).  These are its rules, and none
// of them needs a card: the flag's parse, the no-wake-while-busy gate, the named idle interval, and the
// bounded touch list.  Revert any one of them and this test fails.
#include "runtime/engine/keepwarm.hpp"

#include <cstdio>
#include <cstdint>

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace hyper::keepwarm;
    const std::int64_t ms = 1000000;   // nanoseconds in a millisecond

    // 1. The flag.  Absent is ON; exactly "0" is OFF; anything else leaves it ON, so a stray value never
    //    silently disables a path the run did not ask about.
    check(flag_from_env(nullptr) == Flag::kOn, "unset is on");
    check(flag_from_env("0") == Flag::kOff, "\"0\" is the off arm");
    check(flag_from_env("1") == Flag::kOn, "\"1\" is on");
    check(flag_from_env("") == Flag::kOn, "empty is on");
    check(flag_from_env("no") == Flag::kOn, "\"no\" is on: only 0 turns it off");
    check(flag_from_env("00") == Flag::kOn, "\"00\" is not the off arm");

    // 2. The idle interval is named, 3 s, and the gate is what uses it.
    check(kIdleMs == 3000, "the idle interval is 3 s");
    const std::int64_t last = 5000000;   // any compute stamp

    // 3. No wake while busy, whatever the clock says.
    check(!wake_due(last + 60 * 1000 * ms, last, true), "work queued: no wake after a minute idle");
    check(!wake_due(last + 4 * 1000 * ms, last, true), "work queued: no wake past the interval");

    // 4. The idle gate: not a millisecond early, and on at the interval.
    check(!wake_due(last + 2999 * ms, last, false), "2.999 s idle is not enough");
    check(wake_due(last + 3000 * ms, last, false), "3.000 s idle is the gate");
    check(wake_due(last + 60 * 1000 * ms, last, false), "a long idle still wakes");
    check(wake_due(last + 1000 * ms, 0, false), "never computed is idle from the load");
    check(!wake_due(last, last, false), "the same instant is not idle");

    // 5. The touch list is bounded by construction: one page a region, at most kMaxRegions, at most
    //    kTouchMib in all.
    Plan p = plan_regions(0, 1u << 26);
    check(p.count == 0 && p.bytes == 0, "nothing resident: nothing to touch");

    p = plan_regions(3, 100);
    check(p.count == 3 && p.bytes == 300, "a short region is read whole");

    p = plan_regions(200, 1u << 26);
    check(p.count == kMaxRegions, "200 allocations are cut to the region cap");
    check(p.bytes == kMaxRegions * 4096, "one page an allocation");
    check(p.bytes <= (kTouchMib << 20), "the wake stays inside the byte cap");

    p = plan_regions(4096, 1u << 26);
    check(p.count == kMaxRegions && p.bytes <= (kTouchMib << 20), "a whole model is still bounded");

    p = plan_regions(96, 0);
    check(p.count == 0 && p.bytes == 0, "an empty region is skipped");

    if (failures == 0) {
        std::printf("PASS keepwarm: 21 checks\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL keepwarm: %d checks failed\n", failures);
    return 1;
}
