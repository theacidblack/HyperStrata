// tests/core/traffic_test.cpp - the per-step byte budget's laws.
//
// Traffic books copies against one direction's budget for the step the caller
// opened, retires them when the caller says they landed, and reports stalls and a
// throttle.  These laws are pure host arithmetic: no card, no model, no clock.
//
//   1. the per-step budget is bps * step_ms / 1000, and a zero lane has none;
//   2. a copy that would overrun the committed bytes is refused by name;
//   3. a copy that cannot land by its deadline is refused;
//   4. one step is one direction: H2D and D2H never share a step;
//   5. the achieved-rate EWMA moves toward the measured value;
//   6. a late retire counts a stall and raises the throttle, a clean one lowers it;
//   7. slack_ms falls as bytes are committed;
//   8. reset() returns every counter to zero and keeps the budget.
#include "runtime/net_load/traffic.hpp"

#include "../lib/check.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_near;

using hyper::net_load::Budget;
using hyper::net_load::Direction;
using hyper::net_load::Traffic;

// The reference rig: 8.6 GB/s effective H2D, D2H half that, a 20 ms step at
// 50 t/s.  One step's H2D budget is 172,000,000 bytes.
Budget rig_budget() {
    Budget b;
    b.h2d_bps = 8.6e9;
    b.d2h_bps = 4.3e9;
    b.step_ms = 20.0;
    return b;
}

bool refused_with(const Traffic& t, const char* part) {
    return std::strstr(t.last_refusal(), part) != nullptr;
}

}  // namespace

int main() {
    std::printf("traffic_test\n");

    // 1. The per-step budget arithmetic.
    {
        const Budget b = rig_budget();
        check_near(b.bytes_per_step(Direction::H2d), 172000000.0, 1e-6,
                   "8.6 GB/s over a 20 ms step is 172 MB");
        check_near(b.bytes_per_step(Direction::D2h), 86000000.0, 1e-6,
                   "half the lane is half the bytes");
        check_near(b.bytes_per_step(Direction::Nvme), 0.0, 0.0, "NVMe is not a VRAM lane");

        Budget z;
        z.step_ms = 20.0;
        check_near(z.bytes_per_step(Direction::H2d), 0.0, 0.0, "an unknown lane has no budget");

        Budget s = rig_budget();
        check(s.set_step_ms(25.0), "a positive step is accepted");
        check_near(s.bytes_per_step(Direction::H2d), 215000000.0, 1e-6, "a longer step buys more bytes");
        check(!s.set_step_ms(0.0), "a zero step is refused");
        check_near(s.bytes_per_step(Direction::H2d), 215000000.0, 1e-6, "the refused step keeps the old one");
    }

    // 2. A full budget refuses a further issue by name and books nothing.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        t.issue(100000000ull, Direction::H2d, 20.0, 1);
        check_near(t.inflight(Direction::H2d), 100000000.0, 0.0, "the first copy is in flight");

        check(!t.can_issue(80000000ull, Direction::H2d, 0.0), "180 MB will not fit a 172 MB step");
        t.issue(80000000ull, Direction::H2d, 20.0, 2);
        check(refused_with(t, "budget"), "the over-budget copy is refused by name");
        check_near(t.inflight(Direction::H2d), 100000000.0, 0.0, "the refused copy booked nothing");
        check_near(t.slack_ms(0.0), 72000000.0 / 8.6e9 * 1000.0, 1e-9,
                   "slack is the bytes left at the lane rate");

        check(t.can_issue(72000000ull, Direction::H2d, 0.0), "the exact remainder fits");
        t.issue(72000000ull, Direction::H2d, 20.0, 3);
        check_near(t.inflight(Direction::H2d), 172000000.0, 0.0, "the step is now fully committed");
        check_near(t.slack_ms(0.0), 0.0, 0.0, "no slack is left");
        check(!t.can_issue(1ull, Direction::H2d, 0.0), "one byte past the budget does not fit");
    }

    // 3. A copy that cannot land by its deadline is refused.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        // 170 MB takes 19.767 ms; a 19 ms deadline is missed.
        t.issue(170000000ull, Direction::H2d, 19.0, 1);
        check(refused_with(t, "lands at"), "a copy that lands late is refused by name");
        check_near(t.inflight(Direction::H2d), 0.0, 0.0, "the late copy booked nothing");
        check(t.can_issue(170000000ull, Direction::H2d, 0.0), "the same copy fits the step window");
        check(!t.can_issue(170000000ull, Direction::H2d, 15.0),
              "started 15 ms in, it can no longer finish inside the step");
        t.issue(170000000ull, Direction::H2d, 20.0, 2);
        check_near(t.inflight(Direction::H2d), 170000000.0, 0.0, "the on-time copy is booked");
    }

    // 4. One step is one direction; the other way is refused by name.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        t.issue(8600000ull, Direction::H2d, 20.0, 1);
        check(!t.can_issue(8600000ull, Direction::D2h, 0.0), "D2H cannot share an H2D step");
        t.issue(8600000ull, Direction::D2h, 20.0, 2);
        check(refused_with(t, "step is H2D"), "the wrong direction is refused by name");
        check_near(t.inflight(Direction::D2h), 0.0, 0.0, "no D2H byte was booked");

        t.end_step();
        t.begin_step(Direction::D2h, 0.0);
        check(t.can_issue(8600000ull, Direction::D2h, 0.0), "a D2H step takes a D2H copy");
        t.issue(8600000ull, Direction::H2d, 20.0, 3);
        check(refused_with(t, "step is D2H"), "H2D in a D2H step is refused by name");

        Traffic n(rig_budget());
        n.issue(1000ull, Direction::H2d, 20.0, 4);
        check(refused_with(n, "no step open"), "a copy outside a step is refused by name");
    }

    // 5. The achieved-rate EWMA moves toward the measured value.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        t.issue(8600000ull, Direction::H2d, 1000.0, 1);
        t.retire(1, 1.0);  // 8.6 MB in 1 ms = 8.6 GB/s
        check_near(t.rate(Direction::H2d), 8.6e9, 1.0, "the first sample sets the rate");
        check_near(t.rate(Direction::D2h), 0.0, 0.0, "the other lane keeps its own rate");

        t.begin_step(Direction::H2d, 0.0);
        t.issue(8600000ull, Direction::H2d, 1000.0, 2);
        t.retire(2, 2.0);  // 4.3 GB/s, slower than the EWMA
        const double moved = t.rate(Direction::H2d);
        check(moved < 8.6e9, "the EWMA fell toward the slower sample");
        check(moved > 4.3e9, "the EWMA did not jump to the newest sample");
        check_near(moved, 0.75 * 8.6e9 + 0.25 * 4.3e9, 1.0, "the EWMA is alpha of the newest sample");
    }

    // 6. A late retire stalls and raises the throttle; a clean one lowers it.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        t.issue(8600000ull, Direction::H2d, 1.0, 1);  // lands at 1.0 ms
        t.retire(1, 2.0);                             // 1 ms late
        check_eq(t.stalls(), 1, "a retire past its deadline is a stall");
        check_near(t.throttle(), 1.0, 0.0, "all-late window is full throttle");

        t.begin_step(Direction::H2d, 0.0);
        t.issue(8600000ull, Direction::H2d, 1000.0, 2);
        t.retire(2, 1.0);  // on time
        check_eq(t.stalls(), 1, "an on-time retire is not a stall");
        check_near(t.throttle(), 0.5, 0.0, "one clean step lowers the throttle");

        for (int i = 0; i < 10; ++i) {
            t.begin_step(Direction::H2d, 0.0);
            t.issue(8600000ull, Direction::H2d, 1000.0, 100 + i);
            t.retire(100 + i, 1.0);
        }
        check(t.throttle() < 0.5 && t.throttle() > 0.0, "more clean steps keep lowering it");
    }

    // 7. slack_ms falls as bytes are committed, and is zero outside a step.
    {
        Traffic t(rig_budget());
        check_near(t.slack_ms(0.0), 0.0, 0.0, "no step means no slack");
        t.begin_step(Direction::H2d, 0.0);
        const double empty = t.slack_ms(0.0);
        check_near(empty, 20.0, 1e-9, "an empty step has the whole 20 ms");
        t.issue(100000000ull, Direction::H2d, 20.0, 1);
        const double half = t.slack_ms(0.0);
        check(half < empty, "committing bytes lowers the slack");
        t.issue(70000000ull, Direction::H2d, 20.0, 2);  // 170 MB total
        const double near_full = t.slack_ms(0.0);
        check(near_full < half, "more bytes lower it further");
        check_near(near_full, 2000000.0 / 8.6e9 * 1000.0, 1e-9,
                   "170 MB leaves 2 MB, about 0.233 ms");
    }

    // 8. reset() returns every counter to zero and keeps the budget.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        t.issue(8600000ull, Direction::H2d, 1.0, 1);
        t.retire(1, 2.0);  // one stall, a rate, a throttle
        t.begin_step(Direction::H2d, 0.0);
        t.issue(1000ull, Direction::H2d, 20.0, 2);
        check(t.stalls() > 0, "the state to clear is non-trivial");

        t.reset();
        check(!t.step_open(), "reset closes the step");
        check_near(t.inflight(Direction::H2d), 0.0, 0.0, "reset clears H2D in flight");
        check_near(t.inflight(Direction::D2h), 0.0, 0.0, "reset clears D2H in flight");
        check_near(t.rate(Direction::H2d), 0.0, 0.0, "reset clears the rate");
        check_eq(t.stalls(), 0, "reset clears the stalls");
        check_near(t.throttle(), 0.0, 0.0, "reset clears the throttle");
        check_near(t.slack_ms(0.0), 0.0, 0.0, "reset clears the step");
        check_near(t.budget().bytes_per_step(Direction::H2d), 172000000.0, 1e-6,
                   "reset keeps the budget");
        check(std::strcmp(t.last_refusal(), "") == 0, "reset clears the last refusal");
    }

    // 9. explain() names the budget, committed bytes, rate, stalls and throttle.
    {
        Traffic t(rig_budget());
        t.begin_step(Direction::H2d, 0.0);
        t.issue(50000000ull, Direction::H2d, 20.0, 1);
        const std::string line = t.explain();
        check_has(line, "budget=172000000B", "explain names the budget");
        check_has(line, "committed=50000000B", "explain names the committed bytes");
        check_has(line, "rate_h2d=", "explain names the H2D rate");
        check_has(line, "stalls=0", "explain names the stalls");
        check_has(line, "throttle=", "explain names the throttle");
    }

    return hyper::test::report("traffic_test");
}
