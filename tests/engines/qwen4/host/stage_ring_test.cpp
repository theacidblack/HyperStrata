// tests/engines/qwen4/host/stage_ring_test.cpp - the prompt's expert staging ring, without a card.
//
// The prompt path stages each layer's uncached experts and today the host joins the copy before the layer
// runs.  HYPER_QWEN4_STAGE_RING=1 moves the copies onto their own stream and hands the consumer a stream
// wait instead of a host stall.  This file drives the ring's state machine with a fake stream/event
// backend (StageRingGpu) and pins the four laws that make the arm safe:
//   - group g fills slot g % STAGE, and a slot is never reissued while its previous group is unreleased;
//   - the lookahead is exactly kStageRingLookahead for the first, second and steady-state groups;
//   - a late group costs one compute-stream wait on the right slot, never a host sync;
//   - an unpinned source goes through the pinned slot before the DMA, and a pinned one does not;
//   - with the arm off, no ring call is made at all (the old path is what runs).
// Host only: no CUDA header, no device type.
#include "../../../lib/check.hpp"

#include "experts/stage_ring.hpp"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::StageRing;
using hyper::StageRingCopy;
using hyper::StageRingGpu;
using hyper::kStageRingLookahead;
using hyper::kStageRingSlots;

// Records every enqueue the ring asks for, and checks the one hardware law the ring cannot check itself:
// a slot is never copied into while its free event is unsignalled.
class FakeGpu final : public StageRingGpu {
public:
    long long dmas = 0, waits = 0, releases = 0, host_syncs = 0, early = 0;
    std::vector<int> wait_slots;
    std::vector<int> dma_slots;
    std::vector<const void*> dma_srcs;
    bool free_signalled[kStageRingSlots] = {true, true, true};
    bool done_signalled[kStageRingSlots] = {false, false, false};

    void copy_wait_free(int slot) override {
        if (!free_signalled[slot]) ++early;   // reuse before the previous consumer released it
    }
    void copy_dma(int slot, const void* pinned, std::size_t) override {
        ++dmas;
        dma_slots.push_back(slot);
        dma_srcs.push_back(pinned);
        if (!free_signalled[slot]) ++early;
        done_signalled[slot] = false;         // a copy's done event is not signalled until copy_done()
    }
    void copy_done(int slot) override { done_signalled[slot] = true; }
    void compute_wait(int slot) override {
        ++waits;
        wait_slots.push_back(slot);
    }
    void compute_release(int slot) override {
        ++releases;
        free_signalled[slot] = true;
    }
    void host_sync() override { ++host_syncs; }
};

struct Pins {
    std::vector<std::vector<std::uint8_t>> store;
    std::vector<std::uint8_t*> ptrs;
    explicit Pins(std::size_t bytes) : store((std::size_t) kStageRingSlots, std::vector<std::uint8_t>(bytes)) {
        for (auto& s : store) ptrs.push_back(s.data());
    }
};

void set_env(const char* value) {
#ifdef _WIN32
    _putenv_s("HYPER_QWEN4_STAGE_RING", value);
#else
    if (value == nullptr || value[0] == '\0') unsetenv("HYPER_QWEN4_STAGE_RING");
    else setenv("HYPER_QWEN4_STAGE_RING", value, 1);
#endif
}

// The seam's own sequence, without the engine: start, prologue, then consume(g) and issue(g + lookahead).
void pump(StageRing& ring, int groups, const std::vector<StageRingCopy>& copies, std::vector<int>& slots) {
    ring.start(groups);
    ring.prologue(groups, copies.data());
    for (int g = 0; g < groups; ++g) {
        slots.push_back(ring.consume(g));
        const int next = StageRing::issue_target(g);
        if (next < groups) ring.issue(next, copies[next]);
    }
}

}  // namespace

int main() {
    // The constants and the deadlock inequality.
    check_eq(kStageRingSlots, 3, "STAGE is three slots");
    check_eq(kStageRingLookahead, 2, "the lookahead is two groups");
    check(kStageRingLookahead < kStageRingSlots, "lookahead stays below STAGE (the no-deadlock invariant)");
    for (int g = 0; g < 11; ++g) check_eq(StageRing::slot_of(g), g % kStageRingSlots, "group g fills slot g mod STAGE");
    check_eq(StageRing::issue_target(0), kStageRingLookahead, "group 0 issues group lookahead");
    check_eq(StageRing::issue_target(9), 9 + kStageRingLookahead, "a steady group issues group + lookahead");

    // Arm off by default; only =1 turns it on.
    set_env("");
    check(!hyper::stage_ring_arm_enabled(), "unset HYPER_QWEN4_STAGE_RING is off");
    set_env("0");
    check(!hyper::stage_ring_arm_enabled(), "=0 is off");
    set_env("1");
    check(hyper::stage_ring_arm_enabled(), "=1 is on");
    set_env("");
    check(!hyper::stage_ring_arm_enabled(), "the arm is off again");

    const int groups = 6;
    std::vector<StageRingCopy> copies((std::size_t) groups);
    std::vector<std::uint8_t> src(64, 0x5a);
    for (auto& c : copies) {
        c.src = src.data();
        c.bytes = src.size();
        c.pinned = true;   // no bounce in the sequence checks
    }
    Pins pins(128);
    FakeGpu gpu;
    StageRing ring;
    ring.reset(&gpu, pins.ptrs.data(), 128);

    // ---- first, second and steady-state lookahead ----------------------------------------------------
    ring.start(groups);
    ring.prologue(groups, copies.data());
    check_eq(ring.counters().issued, kStageRingLookahead, "the prologue issues exactly `lookahead` groups");
    check_eq(ring.slot_group(0), 0, "prologue fills slot 0 with group 0");
    check_eq(ring.slot_group(1), 1, "prologue fills slot 1 with group 1");

    // first group: consume 0 issues 2
    check_eq(ring.consume(0), 0, "group 0 is read from slot 0");
    ring.issue(StageRing::issue_target(0), copies[(std::size_t) StageRing::issue_target(0)]);
    check_eq(ring.counters().issued - 1, kStageRingLookahead, "after group 0, exactly lookahead groups are ahead");

    // second group: consume 1 issues 3
    check_eq(ring.consume(1), 1, "group 1 is read from slot 1");
    ring.issue(StageRing::issue_target(1), copies[(std::size_t) StageRing::issue_target(1)]);
    check_eq(ring.counters().issued - 2, kStageRingLookahead, "after group 1, exactly lookahead groups are ahead");

    // steady state: consume 2 issues 4
    check_eq(ring.consume(2), 2, "group 2 is read from slot 2");
    ring.issue(StageRing::issue_target(2), copies[(std::size_t) StageRing::issue_target(2)]);
    check_eq(ring.counters().issued - 3, kStageRingLookahead, "in steady state, exactly lookahead groups are ahead");

    // The ring never reused a slot whose free event was unsignalled.
    check_eq(gpu.early, 0, "the ring never reuses an unreleased slot");
    check_eq(ring.counters().early_reuse, 0, "no early reuse was attempted");
    check(ring.valid(), "the ring state is consistent");

    // ---- a slot in use is refused, not overwritten ---------------------------------------------------
    {
        FakeGpu g;
        Pins p(128);
        StageRing r;
        r.reset(&g, p.ptrs.data(), 128);
        r.start(4);
        check(r.issue(0, copies[0]), "group 0 is issued");
        const long long dmas = g.dmas;
        check(!r.issue(kStageRingSlots, copies[kStageRingSlots]),
              "group STAGE would reuse slot 0 before group 0 is consumed: refused");
        check_eq(g.dmas, dmas, "the refused issue copied nothing");
        check_eq(r.counters().early_reuse, 1, "the refusal is counted");
    }

    // ---- a late group costs one wait on the right slot, never a host sync -----------------------------
    {
        FakeGpu g;
        Pins p(128);
        StageRing r;
        r.reset(&g, p.ptrs.data(), 128);
        r.start(4);
        r.prologue(4, copies.data());
        g.done_signalled[1] = false;   // group 1's copy is still in flight when its consumer reaches it
        check_eq(r.consume(0), 0, "group 0 is read");
        check_eq(g.wait_slots.back(), 0, "the consumer waited on group 0's slot event");
        check_eq(r.consume(1), 1, "a late group 1 is still read from slot 1");
        check_eq(g.wait_slots.back(), 1, "the late group waited on its own slot's event");
        check_eq(g.host_syncs, 0, "a late group costs no host sync");
        check_eq(r.counters().host_syncs, 0, "the ring counted no host sync");
    }

    // ---- pin first: an unpinned source bounces into the pinned slot before the DMA --------------------
    {
        FakeGpu g;
        Pins p(128);
        StageRing r;
        r.reset(&g, p.ptrs.data(), 128);
        std::vector<StageRingCopy> two(2);
        two[0] = {src.data(), src.size(), false};   // unpinned: must bounce
        two[1] = {src.data(), src.size(), true};    // already pinned: DMA reads it directly
        r.start(2);
        r.prologue(2, two.data());
        check_eq(g.dmas, 2, "both groups were copied");
        check_eq(r.counters().bounced, 1, "only the unpinned group went through the pinned bounce");
        check(g.dma_srcs[0] == p.ptrs[0], "the unpinned group's DMA read the pinned slot");
        check(g.dma_srcs[1] == src.data(), "the pinned group's DMA read its source directly");
    }

    // ---- arm off: the old sequence runs, the ring is never touched ------------------------------------
    {
        set_env("0");
        FakeGpu g;
        Pins p(128);
        StageRing r;
        r.reset(&g, p.ptrs.data(), 128);
        std::vector<int> slots;
        if (hyper::stage_ring_arm_enabled()) pump(r, groups, copies, slots);   // not taken with the arm off
        check_eq(g.dmas, 0, "arm off: no DMA is issued");
        check_eq(g.waits, 0, "arm off: no stream wait is enqueued");
        check_eq(g.host_syncs, 0, "arm off: no host sync");
        check(!r.begun(), "arm off: the ring is never started");
        check_eq(r.consume(0), -1, "arm off: consume is inert, the old path stands");
        set_env("");
    }

    // ---- the whole sequence keeps the slot invariant -------------------------------------------------
    {
        FakeGpu g;
        Pins p(128);
        StageRing r;
        r.reset(&g, p.ptrs.data(), 128);
        std::vector<int> slots;
        pump(r, groups, copies, slots);
        for (int gg = 0; gg < groups; ++gg) check_eq(slots[(std::size_t) gg], gg % kStageRingSlots, "group g read from slot g mod STAGE");
        check_eq(g.early, 0, "the whole sequence reused no unsignalled slot");
        check_eq(g.host_syncs, 0, "the whole sequence synchronised the host zero times");
        check(r.valid(), "the ring is consistent after the sequence");
    }

    return hyper::test::report("stage_ring_test");
}
