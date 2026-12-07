// tests/core/dev_steps_test.cpp - the decode step histogram's line and its arithmetic.
//
// STRATA_DEV_LOG adds one `DEV_STEPS` line per request.  It exists to name a slow step that an
// average hides, so its percentiles, its worst step and its above-twice-the-median count are a
// promise.  The values are synthetic: no clock, no card.
#include "runtime/dev_steps.hpp"

#include "../lib/check.hpp"

#include <string>

namespace {

using strata::test::check;
using strata::test::check_text;
using strata::poly::DevSteps;

}  // namespace

int main() {
    // 1. Nothing recorded is no line, not a zero line.
    DevSteps empty;
    check(empty.empty(), "a fresh histogram is empty");
    check(empty.line().empty(), "an empty histogram prints nothing");

    // 2. Ten steps, one to ten milliseconds.  Nearest rank: p50 is the fifth step, not 5.5.
    DevSteps ten;
    for (int i = 1; i <= 10; ++i) ten.add((double) i);
    check(ten.size() == 10, "every step is kept");
    check_text(ten.line(),
               "DEV_STEPS n=10 p50_ms=5.00 p90_ms=9.00 p99_ms=10.00 max_ms=10.00 worst_step=9 over2x=0",
               "the ten-step line has the pinned shape");
    check(ten.line().find("  ") == std::string::npos, "no double space in the line");

    // 3. One outlier names itself: the worst index and the count above twice the median.
    DevSteps tail;
    for (int i = 0; i < 4; ++i) tail.add(10.0);
    tail.add(40.0);   // a step that waited on the driver
    check_text(tail.line(),
               "DEV_STEPS n=5 p50_ms=10.00 p90_ms=40.00 p99_ms=40.00 max_ms=40.00 worst_step=4 over2x=1",
               "a forty-millisecond tail is named at step four");

    // 4. A two-step answer still reports, and the lower middle step is the median.
    DevSteps two;
    two.add(4.0);
    two.add(6.0);
    check_text(two.line(),
               "DEV_STEPS n=2 p50_ms=4.00 p90_ms=6.00 p99_ms=6.00 max_ms=6.00 worst_step=1 over2x=0",
               "two steps keep the lower middle median");

    // 5. Rounding is two decimals, and a value never carries a space.
    DevSteps odd;
    odd.add(1.234);
    odd.add(2.346);
    check_text(odd.line(),
               "DEV_STEPS n=2 p50_ms=1.23 p90_ms=2.35 p99_ms=2.35 max_ms=2.35 worst_step=1 over2x=0",
               "the millisecond values round to two decimals");

    return strata::test::report("dev_steps_test");
}
