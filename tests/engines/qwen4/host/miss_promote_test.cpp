// tests/engines/qwen4/host/miss_promote_test.cpp - a miss is asked for where it happens, and the
// scheduler's numbers are the engine's own.
//
// Why this law: every expert miss used to be served on the CPU and only *asked for* at the next eval, so
// nothing could hide the copy, and the transfer planner modelled the lane at 12 MB/s with a queue-time
// "exposed" figure that read 6.25e6 ms.  Reverting the miss-site ask, the measured lane, the wall-time
// exposed accounting or the add_checked() counting fails this test.
//
// Host only: the scheduler arithmetic is the header's own, and the engine facts are read as source.  No
// card, no model, no subprocess.
#include "runtime/net_load/schedule.hpp"

#include "../../../lib/check.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_lacks;
using hyper::test::check_near;
using hyper::net_load::AddResult;
using hyper::net_load::Scheduler;
using hyper::net_load::Transfer;
using hyper::net_load::TransferClass;

Transfer make(int id, TransferClass cls, unsigned long long size, double deadline) {
    Transfer t;
    t.id = id;
    t.cls = cls;
    t.size = size;
    t.deadline_ms = deadline;
    t.ready_ms = 0.0;
    return t;
}

std::string read_source(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The unit folder, found from the test's own path first (CMake passes an absolute source path), then by
// walking up from the working directory.  Empty when none is found.
std::filesystem::path find_unit() {
    std::filesystem::path p = std::filesystem::path(__FILE__);
    std::error_code ec;
    p = std::filesystem::absolute(p, ec);
    if (ec) return {};
    if (std::filesystem::is_regular_file(p, ec)) p = p.parent_path();
    for (int up = 0; up < 12 && !p.empty(); ++up) {
        const std::filesystem::path candidate = p / "runtime/engine/experts/moe.cpp";
        if (std::filesystem::is_regular_file(candidate, ec)) return p;
        if (p == p.parent_path()) break;
        p = p.parent_path();
    }
    return {};
}

}  // namespace

int main() {
    std::printf("miss_promote_test\n");

    // 1. The lane is the engine's measured copy rate, not 12 MB/s.  One routed expert of this file is
    //    1.75 MiB and its timed copy is 0.146 ms (experts/pool.cpp), so the default is about 12.6e6 B/ms.
    check(Scheduler::kDefaultBytesPerMs != 12000.0,
          "the scheduler's default lane is not the old 12000 bytes a ms");
    check(Scheduler::kDefaultBytesPerMs >= 1.0e6,
          "the default lane is a real H2D rate (at least 1e6 bytes a ms), not 12 MB/s");

    // 2. exposed_ms is wall time the engine can act on.  A mandatory copy of 5,000 bytes at 1,000 B/ms takes
    //    5 ms; its deadline was 10 ms ago at the window's start.  The old arithmetic counted 15 ms (done minus
    //    the deadline); the wall time still ahead of the engine is the 5 ms of the copy itself.
    {
        Scheduler s(1000.0);
        check_eq(s.add(make(0, TransferClass::Mandatory, 5000, 90.0)), 0, "one mandatory copy added");
        s.plan(100.0);
        check_near(s.stats().exposed_ms, 5.0, 1e-9,
                   "exposed_ms is the overrun past `now`, not every ms since a deadline already behind");
    }

    // 3. add_checked() counts a copy the lane cannot place; the engine's sched_add() must call it, so a
    //    dropped or late copy is visible instead of silently joining an unconditional add().
    {
        Scheduler s(1000.0);
        // 2,000,000 bytes at 1,000 B/ms is 2,000 ms; the deadline is 0.5 ms out, inside the class cap, so the
        // refusal is the arrival rule and not the layer cap.
        check(s.add_checked(make(0, TransferClass::Mandatory, 2000000, 0.5), 0.0) == AddResult::DroppedLate,
              "a mandatory copy that cannot finish before its deadline is refused by add_checked");
        check_eq(s.stats().dropped, 1, "the refusal is counted in stats().dropped");
    }

    // 4. The engine facts, as source.  A revert of the miss-site ask, the flag, the measured lane or the
    //    wall-time accounting fails one of these.
    const std::filesystem::path unit = find_unit();
    if (unit.empty()) {
        std::printf("  source tree not found from the test's path; engine source checks skipped\n");
        return hyper::test::report("miss_promote_test");
    }
    const std::string moe = read_source(unit / "runtime/engine/experts/moe.cpp");
    const std::string experts = read_source(unit / "runtime/engine/experts/experts.cpp");
    const std::string header = read_source(unit / "runtime/net_load/schedule.hpp");
    const std::string schedule = read_source(unit / "runtime/net_load/schedule.cpp");
    check(!moe.empty() && !experts.empty() && !header.empty() && !schedule.empty(), "the four sources read");

    // the flag: default on, read once, =0 the control
    const std::string defaults = read_source(unit / "runtime/cli/defaults.hpp");
    check_has(defaults, "kEnvMissPromoteDefault = true",
              "the compiled default of HYPER_QWEN4_MISS_PROMOTE is on, in runtime/cli/defaults.hpp");
    check_has(moe, "cli::kEnvMissPromoteDefault", "moe.cpp takes the shared compiled default");
    check_has(moe, "HYPER_QWEN4_MISS_PROMOTE", "the arm is named");
    check_has(moe, "static const bool on", "the arm is read once, when the code loads");
    check_has(moe, "v[0] == '0'", "=0 restores today's next-eval ask");

    // the miss site asks, and it honours the existing admission vetoes and the slot budget
    check_has(moe, "Swap::kAsked", "the miss site asks for the copy (Swap::kAsked)");
    check_has(moe, "in_flight_swap", "a copy already on its way is not asked for twice");
    check_has(moe, "worth_swap", "the promotion honours worth_swap()");
    check_has(moe, "imminent", "the promotion never takes a resident due again now");
    check_has(moe, "is_protected", "the promotion never takes a protected resident");
    check_has(moe, "kSwapMin", "the promotion honours the kSwapMin admission floor");
    check_has(moe, "Swap::kFree", "the slot budget is a free entry of the existing table");
    check_has(moe, "swap_", "the promotion asks through the engine's own swap table");

    // the engine's scheduler glue: the measured lane and add_checked()
    check_has(experts, "add_checked", "sched_add() uses add_checked(), so a refusal is counted");
    check_has(experts, "copy_ms_per_byte_", "the lane comes from the copy the engine timed at load");
    check_has(experts, "set_bandwidth(1.0 / copy_ms_per_byte_)", "the lane is the measured copy rate, inverted");
    check_has(experts, "sched_dropped_", "a refusal reaches the run totals");

    // the scheduler: no hardcoded 12000, and exposed is computed from now_ms
    check_lacks(header, "12000.0", "schedule.hpp no longer hardcodes the 12 MB/s lane");
    check_has(schedule, "t.deadline_ms > now_ms ? t.deadline_ms : now_ms",
              "exposed_ms starts from the later of the deadline and the window's now");
    check_has(schedule, "done - from", "exposed_ms is the wall time still ahead of the engine");

    return hyper::test::report("miss_promote_test");
}
