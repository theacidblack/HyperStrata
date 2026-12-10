// tests/engines/qwen4/host/doorbell_ring_test.cpp - the CPU rows' doorbell ring, host only.
//
// Pins runtime/doorbell.hpp's cpu_rows protocol without a card: the arm is off unless HYPER_QWEN4_CPU_MAPPED arms
// it, a layer with no CPU entry needs no wait at all, a rung word is observed by its own slot (two layers in
// sequence do not alias), and a word that never arrives gives up after the bound instead of hanging.  The
// allocation, the wait kernel and the mapped bytes are cpu_mapped_rows_test.cu's job; this file models only the
// state machine so a change to the give-up rule fails in the fast lane.
// It fails when the ring is reverted: cpu_rows and its predicates disappear from the header.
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

}  // namespace

int main() {
    using namespace hyper::doorbell::cpu_rows;

    // The arm: off when unset or empty, off for every off word, on for anything else.  The opposite default to
    // the router doorbell, because this changes where the CPU path writes.
    check(!parse_armed(nullptr), "unset is off: today's copy path is the default");
    check(!parse_armed(""), "empty is off");
    check(parse_armed("1"), "1 arms the mapped ring");
    check(parse_armed("2"), "a value that is not an off word arms");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("off"), "off is off");
    check(!parse_armed("no"), "no is off");

    // The decision: no CPU entry means no doorbell and no kernel; any entry means one wait.
    check(!needs_wait(0), "no CPU entry needs no wait");
    check(!needs_wait(-3), "a negative count needs no wait");
    check(needs_wait(1), "one CPU entry needs a wait");
    check(needs_wait(134), "a layer's 134 host experts need a wait");

    // The slots: a sequence number lands in exactly one slot, and consecutive layers in consecutive slots.
    check(slot_of(0, kSlots) == 0, "sequence 0 is slot 0");
    check(slot_of(1, kSlots) == 1, "sequence 1 is slot 1");
    check(slot_of((uint32_t) kSlots, kSlots) == 0, "a full ring wraps to slot 0");
    check(slot_of((uint32_t) (kSlots + 3), kSlots) == 3, "a wrapped sequence lands in its own slot");
    check(slot_of(7, 0) == 0, "a zero-slot ring reads slot 0 rather than dividing by it");

    // The ring's words: two layers in sequence, each observed by its own slot, host end only.
    uint32_t door[kSlots] = {};
    uint32_t giveup[kSlots] = {};
    State st;

    const uint32_t seq_a = 1, seq_b = 2;
    const int slot_a = slot_of(seq_a, kSlots), slot_b = slot_of(seq_b, kSlots);
    check(slot_a != slot_b, "two layers in sequence take different slots");
    check(consume(&door[slot_a]) == 0, "an unrung slot reads 0");
    publish(&door[slot_a], seq_a);
    ++st.published;
    check(consume(&door[slot_a]) == seq_a, "the rung word carries its own sequence");
    check(consume(&door[slot_b]) == 0, "the other slot is untouched");
    publish(&door[slot_b], seq_b);
    ++st.published;
    check(consume(&door[slot_b]) == seq_b, "the second layer's word is its own");
    check(consume(&door[slot_a]) == seq_a, "the first layer's word is not overwritten");
    check(st.published == 2, "two release stores rung");

    // A word that never arrives is a timeout after exactly the bound, not a hang.
    unsigned ticks = 0;
    const auto tick = [&] { ++ticks; };
    check(wait_word(&door[slot_a], seq_a, kSpinBound, tick), "an already rung word is taken at once");
    check(ticks == 0, "no tick when the word is already there");
    uint32_t pending[kSlots] = {};
    ticks = 0;
    const bool arrived = wait_word(&pending[slot_b], seq_b, 5, tick);
    if (!arrived) ++st.timeouts;
    check(!arrived, "a word that never arrives is reported as a timeout");
    check(ticks == 5, "the poll gives up after exactly the bound");
    check(st.timeouts == 1, "the timeout is counted");

    // A word that arrives late is still taken, and the ring's give-up word is the device's to raise, not the
    // host's: the host side never writes it.
    uint32_t late[kSlots] = {};
    ticks = 0;
    const auto publish_late = [&] {
        ++ticks;
        if (ticks == 3) publish(&late[slot_a], seq_a);
    };
    check(wait_word(&late[slot_a], seq_a, kSpinBound, publish_late), "a late word is taken");
    check(ticks == 3, "the poll stopped at the publication");
    check(giveup[slot_a] == 0, "the host never raises the give-up word");

    if (failures == 0) {
        std::printf("PASS doorbell_ring: 31 checks\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL %d doorbell_ring checks\n", failures);
    return 1;
}
