// tests/core/kv_page_table_test.cpp - the host KV tier's residency bookkeeping, host only.
//
// The KV lives in host RAM (authoritative) with a small VRAM hot slab and NVMe as last resort.  The
// dangerous part is the residency decision: a block read this call must never be evicted, an eviction
// must be deterministic, and a selection larger than the slab must still read every block (overflow
// counted, never a wrong answer).  These tests pin every one of those invariants on a plain table:
// no card, no model, no copy, no I/O.
#include "../lib/check.hpp"
#include "cache/kv_host/page_table.hpp"

#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::kv_host::PageTable;
using hyper::kv_host::Res;
using hyper::kv_host::next_demotion;

// Claim a fresh slot for a block and record the copy as landed in VRAM, the way the copy stage will.
void load(PageTable& t, int block, unsigned long long epoch) {
    const int s = t.claim(block, epoch);
    if (s >= 0) t.set_residence(block, Res::Vram);
}

// Case 1: a fresh table holds nothing and has counted nothing.
void test_fresh() {
    PageTable t(4, 16);
    check_eq(t.slots(), 4, "fresh: slot count");
    check_eq(t.max_blocks(), 16, "fresh: block space");
    check_eq(t.occupied(), 0, "fresh: no slot occupied");
    check(!t.resident(0), "fresh: block 0 not resident");
    check_eq(t.slot_of(0), -1, "fresh: block 0 has no slot");
    check(t.residence(0) == Res::Missing, "fresh: block 0 is Missing");
    check_eq(t.hits(), 0, "fresh: 0 hits");
    check_eq(t.host_hits(), 0, "fresh: 0 host hits");
    check_eq(t.cold_hits(), 0, "fresh: 0 cold hits");
    check_eq(t.misses(), 0, "fresh: 0 misses");
}

// Case 2: a first selection of 3 blocks on a 4-slot slab is all misses; claims fill all slots.
void test_first_call() {
    PageTable t(4, 16);
    const int blocks[3] = {2, 5, 7};
    const int hits = t.begin_call(blocks, 3, 1);
    check_eq(hits, 0, "first call: 0 hits");
    check_eq(t.misses(), 3, "first call: 3 misses");
    for (int i = 0; i < 3; ++i) load(t, blocks[i], 1);
    check(t.resident(2) && t.resident(5) && t.resident(7), "first call: all resident after claims");
    check_eq(t.occupied(), 3, "first call: 3 slots occupied");
    check(t.residence(2) == Res::Vram, "first call: block 2 is Vram");
}

// Case 3: the same selection next call is all hits, no misses; same epoch is idempotent.
void test_repeat_call() {
    PageTable t(4, 16);
    const int blocks[3] = {2, 5, 7};
    t.begin_call(blocks, 3, 1);
    for (int i = 0; i < 3; ++i) load(t, blocks[i], 1);
    t.end_call();

    const int hits = t.begin_call(blocks, 3, 2);
    check_eq(hits, 3, "repeat call: 3 hits");
    check_eq(t.misses(), 0, "repeat call: 0 misses");

    // Rule 2: a second begin_call with the same epoch does not double-count.
    const int again = t.begin_call(blocks, 3, 2);
    check_eq(again, 3, "repeat call: same epoch still 3 hits");
    check_eq(t.hits(), 3, "repeat call: hits not inflated by a repeat begin_call");
    check_eq(t.misses(), 0, "repeat call: still 0 misses");
}

// Case 4: a full slab evicts the oldest epoch first, and never an in-use slot.
void test_victim_oldest() {
    PageTable t(2, 16);
    t.begin_call(nullptr, 0, 0);
    load(t, 0, 1);  // slot 0, epoch 1
    load(t, 1, 2);  // slot 1, epoch 2
    t.end_call();

    check_eq(t.victim(), 0, "victim: oldest epoch wins (slot 0)");

    // Pin the oldest slot: the victim must move to the newer, unpinned one.
    t.mark_in_use(0);
    check_eq(t.victim(), 1, "victim: an in-use slot is never chosen");
    check_eq(t.block_at(0), 0, "victim: block 0 still in slot 0");

    // A third block on a full slab evicts the pinned-free slot 1.
    const int s = t.claim(2, 3);
    check_eq(s, 1, "victim: claim lands in the evicted slot 1");
    check_eq(t.block_at(1), 2, "victim: slot 1 now holds block 2");
    check_eq(t.evictions(), 1, "victim: one eviction counted");
}

// Case 5: every slot in use this call -> claim is refused with -1 and overflow grows.
void test_overflow() {
    PageTable t(2, 16);
    const int blocks[2] = {0, 1};
    t.begin_call(blocks, 2, 1);
    load(t, 0, 1);
    load(t, 1, 1);
    t.mark_in_use(0);
    t.mark_in_use(1);
    check_eq(t.victim(), -1, "overflow: no evictable slot");
    const int s = t.claim(2, 1);
    check_eq(s, -1, "overflow: claim refused with -1");
    check_eq(t.overflow(), 1, "overflow: refusal counted");
    check(!t.resident(2), "overflow: refused block not resident");
}

// Case 6: the ref bit buys exactly one CLOCK pass -- protected this call, evictable after end_call.
void test_clock() {
    PageTable t(1, 8);
    t.begin_call(nullptr, 0, 0);
    load(t, 0, 1);  // sets ref
    check_eq(t.victim(), -1, "clock: ref/in-use slot survives this call");
    t.end_call();   // sweep clears the reference bit
    check_eq(t.victim(), 0, "clock: after end_call the slot is a victim");
}

// Case 7: a selection larger than the slab still reports every block; refusals are overflow.
void test_oversubscribed() {
    PageTable t(4, 32);
    int blocks[10];
    for (int i = 0; i < 10; ++i) blocks[i] = i;  // dense in-range ids; the slab holds only 4

    const int hits = t.begin_call(blocks, 10, 1);
    check_eq(hits, 0, "oversubscribed: 0 vram hits");
    check_eq(t.misses(), 10, "oversubscribed: all 10 selected are misses");

    int placed = 0;
    for (int i = 0; i < 10; ++i) {
        const int s = t.claim(blocks[i], 1);
        if (s < 0) continue;
        ++placed;
        t.set_residence(blocks[i], Res::Vram);
        t.mark_in_use(blocks[i]);  // keep it hot so later claims must overflow
    }
    check_eq(placed, 4, "oversubscribed: 4 blocks fit the slab");
    check_eq(t.occupied(), 4, "oversubscribed: slab full");
    check_eq(t.overflow(), 6, "oversubscribed: 6 claims refused");
    check_eq(t.hits() + t.host_hits() + t.cold_hits() + t.misses(), 10,
             "oversubscribed: every selected block accounted once");
}

// Case 8: the same state picks the same victim; a fixed sequence reproduces every counter.
struct Trace {
    std::vector<int> victims;
    int hits, host_hits, cold_hits, misses, evictions, overflow, occupied;
};

Trace run_fixed_sequence() {
    PageTable t(4, 32);
    Trace tr{};
    unsigned state = 1234567u;
    unsigned long long epoch = 0;
    for (int step = 0; step < 40; ++step) {
        ++epoch;
        state = state * 1103515245u + 12345u;
        int blocks[3];
        const int nb = 1 + static_cast<int>((state >> 16) % 3u);
        for (int i = 0; i < nb; ++i) {
            state = state * 1103515245u + 12345u;
            blocks[i] = static_cast<int>((state >> 16) % 12u);
        }
        t.begin_call(blocks, nb, epoch);
        for (int i = 0; i < nb; ++i) {
            if (t.slot_of(blocks[i]) < 0) load(t, blocks[i], epoch);
            else t.mark_in_use(blocks[i]);
        }
        tr.victims.push_back(t.victim());
        t.end_call();
    }
    tr.hits = t.hits();
    tr.host_hits = t.host_hits();
    tr.cold_hits = t.cold_hits();
    tr.misses = t.misses();
    tr.evictions = t.evictions();
    tr.overflow = t.overflow();
    tr.occupied = t.occupied();
    return tr;
}

void test_determinism() {
    // Two tables driven by the same script make the same choice at every step.
    const Trace a = run_fixed_sequence();
    const Trace b = run_fixed_sequence();
    check_eq(static_cast<long long>(a.victims.size()), static_cast<long long>(b.victims.size()),
             "determinism: same number of steps");
    bool same = a.victims.size() == b.victims.size();
    for (std::size_t i = 0; same && i < a.victims.size(); ++i) same = a.victims[i] == b.victims[i];
    check(same, "determinism: identical victim at every step");
    check_eq(a.hits, b.hits, "determinism: same hits");
    check_eq(a.host_hits, b.host_hits, "determinism: same host hits");
    check_eq(a.cold_hits, b.cold_hits, "determinism: same cold hits");
    check_eq(a.misses, b.misses, "determinism: same misses");
    check_eq(a.evictions, b.evictions, "determinism: same evictions");
    check_eq(a.overflow, b.overflow, "determinism: same overflow");
    check_eq(a.occupied, b.occupied, "determinism: same occupancy");
}

// Case 9: a block in RAM is a host hit, never a VRAM hit (rule 7).
void test_ram_hit() {
    PageTable t(4, 16);
    t.set_residence(3, Res::Ram);
    const int blocks[1] = {3};
    const int hits = t.begin_call(blocks, 1, 1);
    check_eq(hits, 0, "ram hit: not a vram hit");
    check_eq(t.hits(), 0, "ram hit: vram hit counter stays 0");
    check_eq(t.host_hits(), 1, "ram hit: counted as a host hit");
    check_eq(t.misses(), 0, "ram hit: not a miss");
    check(t.residence(3) == Res::Ram, "ram hit: residence stays Ram");
}

// Case 10: a block on NVMe is a cold hit.
void test_nvme_hit() {
    PageTable t(4, 16);
    t.set_residence(4, Res::Nvme);
    const int blocks[1] = {4};
    const int hits = t.begin_call(blocks, 1, 1);
    check_eq(hits, 0, "nvme hit: not a vram hit");
    check_eq(t.cold_hits(), 1, "nvme hit: counted as a cold hit");
    check_eq(t.host_hits(), 0, "nvme hit: not a host hit");
    check_eq(t.misses(), 0, "nvme hit: not a miss");
}

// Case 11: the demotion ladder.
void test_demotion() {
    check(next_demotion(Res::Vram) == Res::Ram, "demotion: Vram -> Ram");
    check(next_demotion(Res::Ram) == Res::Nvme, "demotion: Ram -> Nvme");
    check(next_demotion(Res::Nvme) == Res::Nvme, "demotion: Nvme -> Nvme is idempotent");
    check(next_demotion(Res::Missing) == Res::Missing, "demotion: Missing has nothing to demote");
}

// Case 12: an out-of-range block id is refused safely, never an out-of-bounds write.
void test_bounds() {
    PageTable t(2, 4);
    check(t.residence(-1) == Res::Missing, "bounds: negative id is Missing");
    check(t.residence(4) == Res::Missing, "bounds: id == max_blocks is Missing");
    check(t.residence(9999) == Res::Missing, "bounds: far id is Missing");

    t.set_residence(4, Res::Vram);   // out of range: no-op
    t.set_residence(-7, Res::Ram);   // out of range: no-op
    check_eq(t.occupied(), 0, "bounds: out-of-range set_residence touched no slot");
    check(!t.resident(4), "bounds: out-of-range block never resident");
    check_eq(t.slot_of(-1), -1, "bounds: out-of-range slot lookup is -1");

    // An out-of-range id in a selection is a miss, not a crash.
    const int blocks[2] = {-1, 250};
    t.begin_call(blocks, 2, 1);
    check_eq(t.misses(), 2, "bounds: out-of-range selection blocks count as misses");
    check_eq(t.claim(250, 1), -1, "bounds: claim on an out-of-range block is refused");
}

// Case 13 (K1 slice 2, compiled): the pin hold lives outside the call window.  begin_call() and
// end_call() never clear it, victim() never hands out a held slot, the hold is reference counted, an
// unbalanced unpin is a no-op, and an explicit demotion cannot free a held slot.  This is the law the
// slice-3 gather stream rests on: chunk N's staged blocks stay pinned while chunk N+1's resolve runs.
void test_pin_hold() {
    PageTable t(2, 8);
    t.begin_call(nullptr, 0, 0);
    load(t, 0, 1);  // slot 0
    load(t, 1, 2);  // slot 1
    t.end_call();
    check_eq(t.victim(), 0, "pin: block 0's slot is the oldest victim");
    check_eq(t.pin(7), -1, "pin: a block with no slot has nothing to hold");
    check_eq(t.pin(0), 0, "pin: block 0 pins slot 0");
    check_eq(t.pinned(0), 1, "pin: slot 0 counts one hold");

    // The next call's begin_call/claim/end_call never touch the hold.
    const int blocks[1] = {5};
    t.begin_call(blocks, 1, 3);
    t.end_call();
    check_eq(t.pinned(0), 1, "pin: begin_call/end_call never clear the hold");
    check_eq(t.victim(), 1, "pin: victim() skips a held slot");

    check_eq(t.pin(0), 0, "pin: a second hold on the same block returns its slot");
    check_eq(t.pinned(0), 2, "pin: the hold is reference counted");
    t.unpin(0);
    check_eq(t.pinned(0), 1, "pin: one release leaves the other hold");
    check_eq(t.victim(), 1, "pin: the slot is still not a victim");
    t.unpin(0);
    check_eq(t.pinned(0), 0, "pin: the last release frees the hold");
    t.begin_call(nullptr, 0, 0);
    t.end_call();  // the CLOCK sweep clears the reference bit the hold had set
    check_eq(t.victim(), 0, "pin: unpin restores eviction");

    t.unpin(0);
    check_eq(t.pinned(0), 0, "pin: an unbalanced release does not underflow");

    check_eq(t.pin(1), 1, "pin: block 1 pins slot 1");
    const Res before = t.residence(1);
    t.set_residence(1, Res::Ram);
    check_eq(t.pinned(1), 1, "pin: set_residence does not release a held slot");
    check(t.residence(1) == before, "pin: the held block keeps its residency");
    check(t.slot_of(1) >= 0, "pin: the held block keeps its slab slot");
    t.unpin(1);
    t.set_residence(1, Res::Ram);
    check_eq(t.slot_of(1), -1, "pin: after the release a demotion frees the slot as before");
}

}  // namespace

int main() {
    test_fresh();
    test_first_call();
    test_repeat_call();
    test_victim_oldest();
    test_overflow();
    test_clock();
    test_oversubscribed();
    test_determinism();
    test_ram_hit();
    test_nvme_hit();
    test_demotion();
    test_bounds();
    test_pin_hold();
    return hyper::test::report("kv_page_table_test");
}
