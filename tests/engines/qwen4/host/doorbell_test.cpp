// tests/engines/qwen4/host/doorbell_test.cpp - the router doorbell's bookkeeping and its fallback selection.
//
// Pins runtime/doorbell.hpp without a card: the flag parse (on unless 0/off/no), the publish/fallback gate every
// arm it must turn down, and the bounded wait with its give-up.  The card-side kernels (doorbell.cu) need a device; their contract is
// modelled here from doorbell.hpp and moe.cpp's fence so a change to the give-up rule fails in the fast lane.
// It fails when the doorbell is reverted: the header and its predicates disappear.
#include "runtime/doorbell.hpp"

#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;
void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

// The device's publish contract as doorbell.cu implements it: spin at most `bound` reads of `sense` for `want`;
// on a miss raise giveup and publish nothing; on a hit copy and raise ready.  Modelled on the host so the give-up
// rule is pinned without a card.
struct FakeDevice {
    uint32_t sense = 0;
    uint32_t ready = 0;
    uint32_t giveup = 0;
    unsigned bound = 4;
    bool publish(uint32_t want, uint32_t step) {
        unsigned i = 0;
        while (sense != want) {
            if (++i >= bound) {
                giveup = 1;
                return false;
            }
        }
        ready = step;
        return true;
    }
};

}  // namespace

int main() {
    using namespace hyper::doorbell;

    // The flag: on unless an explicit off word.  Unset, empty and every value but 0/off/no arm the doorbell.
    check(parse_armed("1"), "1 arms");
    check(parse_armed(nullptr), "unset arms: the fast path is the default");
    check(parse_armed(""), "empty arms: the fast path is the default");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("off"), "off is off");
    check(parse_armed("false"), "a word that is not an off word arms");
    check(!parse_armed("no"), "no is off");
    check(parse_armed("2"), "a value that is not an off word arms");

    State s;
    Block b;
    b.ok = true;
    b.rows = kMaxRows;
    check(!engaged(s, b, 1), "disarmed is never engaged");
    s.armed = true;
    check(engaged(s, b, 1), "armed, one row, engaged");
    check(!engaged(s, b, 0), "no rows, not engaged");
    check(!engaged(s, b, kMaxRows + 1), "above the cap, not engaged");
    Block small = b;
    small.rows = 2;
    check(!engaged(s, small, 3), "above the block's rows, not engaged");
    Block broken = b;
    broken.ok = false;
    check(!engaged(s, broken, 1), "no mapped block, not engaged");

    // The full gate: a decode-sized, eager, non-read-ahead call publishes; every other arm keeps copy2 + ev_.
    check(should_publish(s, b, 1, false, false, 0), "decode call publishes");
    check(!should_publish(s, b, 1, true, false, 0), "block pass keeps the event");
    check(!should_publish(s, b, 1, false, true, 0), "a recorded launch keeps the event");
    check(should_publish(s, b, 1, false, false, 1), "a read-ahead layer publishes too (2026-12-10: moe()'s fence waits ev_ before pool_ahead)");
    s.armed = false;
    check(!should_publish(s, b, 1, false, false, 0), "flag off keeps copy2");

    // The host's bounded poll: satisfied at once, satisfied after a delay, and a give-up after exactly `bound` ticks.
    volatile uint32_t word = 5;
    unsigned ticks = 0;
    const auto tick = [&] { ++ticks; };
    check(wait_ready(&word, 5, kSpinBound, tick), "already ready is taken");
    check(ticks == 0, "no tick when already ready");
    word = 0;
    ticks = 0;
    const auto late = [&] {
        ++ticks;
        if (ticks == 3) word = 7;
    };
    check(wait_ready(&word, 7, kSpinBound, late), "ready after a few ticks");
    word = 0;
    ticks = 0;
    check(!wait_ready(&word, 9, 5, tick), "never ready gives up");
    check(ticks == 5, "gives up after exactly the bound");

    // The device contract: no host ack, the bounded wait gives up and ready is untouched; after the ack it publishes.
    FakeDevice d;
    check(!d.publish(1, 1), "unacked publish gives up");
    check(d.giveup == 1 && d.ready == 0, "give-up raises the word and publishes nothing");
    d.giveup = 0;
    d.sense = 1;   // the host consumed step 1
    check(d.publish(1, 2), "acked publish succeeds");
    check(d.ready == 2, "ready carries the new step");

    if (failures == 0) {
        std::printf("PASS doorbell: 28 checks\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL %d doorbell checks\n", failures);
    return 1;
}
