// tests/engines/qwen4/host/kv_append_ring_test.cpp - the deferred KV append ring's contract.
//
// Pins cache/kv_host/append_ring.hpp without a card: the flag (HYPER_QWEN4_KV_ASYNC, on unless an
// explicit off word), the publish/consume order a row travels in, the full-ring and gap fallbacks
// that send the store back to the blocking append, and the generation word that keeps a stale slot
// from ever being read as a live row.  It fails when the ring is reverted: the type and its
// predicates disappear, and with them the engine's deferred path.
#include "cache/kv_host/append_ring.hpp"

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

int checks = 0;
void expect(bool ok, const char* name) {
    ++checks;
    check(ok, name);
}

}  // namespace

int main() {
    using hyper::kv_host::AppendRing;

    // The flag: on unless an explicit off word, so the ring is the host tier's default path.
    expect(AppendRing::parse_armed(nullptr), "unset arms the ring");
    expect(AppendRing::parse_armed(""), "empty arms the ring");
    expect(AppendRing::parse_armed("1"), "1 arms the ring");
    expect(AppendRing::parse_armed("true"), "a word that is not an off word arms the ring");
    expect(!AppendRing::parse_armed("0"), "0 is off");
    expect(!AppendRing::parse_armed("off"), "off is off");
    expect(!AppendRing::parse_armed("no"), "no is off");

    // The flag-off path: a ring that was never opened never defers, so the store runs the blocking
    // append it always ran.
    AppendRing disarmed;
    expect(!disarmed.on(), "an unopened ring is off");
    expect(!disarmed.can_defer(0, 0, 0, 1), "an unopened ring never defers");
    expect(disarmed.row(0, 0, 0) == -1, "an unopened ring holds no row");
    expect(disarmed.pending(0) == 0, "an unopened ring has nothing to append");

    AppendRing ring;
    ring.open(2, 4);
    expect(ring.on(), "open turns the ring on");
    expect(ring.rows() == 4, "the ring holds the rows it was opened with");
    expect(ring.layers() == 2, "one window a layer");

    // Publish and consume order: the rows come out in the order the card wrote them, and a consumed
    // row is the host tier's from then on.
    expect(ring.can_defer(0, 0, 0, 2), "a contiguous run from the empty window defers");
    ring.publish(0, 0, 0, 2);
    expect(ring.pending(0) == 2, "two rows wait for the append");
    expect(ring.row(0, 0, 0) == 0, "the first row is ring row 0");
    expect(ring.row(0, 0, 1) == 1, "the second row is ring row 1");
    expect(ring.pending_pos(0, 0) == 0 && ring.pending_pos(0, 1) == 1, "the append takes them in order");
    expect(ring.produced(0) == 2, "the producer's index is one past the run");
    ring.consumed(0, 1);
    expect(ring.row(0, 0, 0) == -1, "a consumed row comes from the host tier, not the ring");
    expect(ring.row(0, 0, 1) == 1, "the unconsumed row is still the ring's");
    expect(ring.pending(0) == 1 && ring.pending_pos(0, 0) == 1, "one row still to append");
    expect(!ring.can_defer(0, 0, 2, 1), "a run offered before the flush is refused: one run a window");

    // The generation guard: a slot keeps the generation it was published in, so a re-based window
    // can never read its bytes as a live row.
    ring.consumed(0, 1);
    const uint32_t gen = ring.generation(0);
    const uint32_t slot_gen = ring.slot_generation(0, 1);
    expect(slot_gen == gen, "a slot carries the generation it was written in");
    ring.reset(0, 2);
    expect(ring.generation(0) == gen + 1, "a re-base is a new generation");
    expect(ring.slot_generation(0, 1) == slot_gen, "the old bytes keep the old generation");
    expect(ring.row(0, 0, 1) == -1, "a previous generation's row is refused");
    expect(ring.pending(0) == 0, "the re-based window is empty");

    // The full-ring fallback: a run longer than the ring, or one that would overrun it.
    expect(!ring.can_defer(0, 0, 2, 5), "a run longer than the ring is refused");
    expect(ring.can_defer(0, 0, 2, 4), "a run that fills the ring exactly defers");
    ring.publish(0, 0, 2, 3);
    ring.consumed(0, 3);
    expect(!ring.can_defer(0, 0, 5, 2), "a run that would overrun the ring is refused");
    expect(ring.can_defer(0, 0, 5, 1), "the last free row still defers");

    // The gap fallback: a batched head's rows are not the ring's next run, so nothing is deferred
    // until a sync names the next one.
    ring.forget(0);
    expect(!ring.can_defer(0, 0, 5, 1), "after a forgotten window nothing defers");
    ring.sync(0, 0, 7);
    expect(ring.can_defer(0, 0, 7, 1), "a sync names the next run");
    expect(!ring.can_defer(0, 1, 7, 1), "another sequence is refused");
    ring.publish(0, 0, 7, 1);
    expect(ring.row(0, 0, 7) == 0, "the first row of the new window is row 0");
    expect(ring.row(0, 1, 7) == -1, "a row of another sequence is refused");
    expect(ring.row(1, 0, 7) == -1, "a row of another layer is refused");
    expect(ring.row(0, 0, 8) == -1, "a row the producer has not written is refused");

    // What the report line is built on.
    const int before = ring.fallbacks();
    ring.note_fallback();
    expect(ring.fallbacks() == before + 1, "a fallback is counted");

    if (failures == 0) std::printf("kv_append_ring_test: %d checks\n", checks);
    return failures == 0 ? 0 : 1;
}
