// tests/core/kv_lru_test.cpp - the host KV tier's cross-conversation LRU, host only.
//
// The eviction choice is the dangerous part: a block a live step is using must never be given
// up, and the block given up must be the one untouched for the longest.  These tests pin the
// order (touch to the front), the pin (never chosen), the victim (oldest unpinned), the
// refusal when every block is pinned, and the counters: no card, no model, no I/O.
#include "../lib/check.hpp"
#include "cache/kv_host/lru.hpp"

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::kv_host::LruSet;

// Case 1: a fresh set is empty, reports its capacity, and holds nothing.
void test_fresh() {
    LruSet s(4);
    check_eq(s.capacity(), 4, "fresh: capacity");
    check_eq(s.size(), 0, "fresh: empty");
    check_eq(s.pinned(), 0, "fresh: nothing pinned");
    check(s.empty(), "fresh: reports empty");
    check(!s.full(), "fresh: not full");
    check(!s.contains(0), "fresh: block 0 not held");
    check(!s.is_pinned(0), "fresh: block 0 not pinned");
}

// Case 2: insert adds at the front and a duplicate insert is refused and counted.
void test_insert() {
    LruSet s(4);
    check(s.insert(1), "insert: block 1 lands");
    check(s.insert(2), "insert: block 2 lands");
    check_eq(s.size(), 2, "insert: two held");
    check(s.contains(1) && s.contains(2), "insert: both held");
    check(!s.insert(1), "insert: a held block is refused");
    check_eq(s.size(), 2, "insert: a duplicate does not grow the set");
    check_eq(s.stats().inserts, 2, "insert: two inserts counted");
    check_eq(s.stats().refused, 1, "insert: the duplicate refusal counted");
}

// Case 3: touch moves a block to the front, so the block behind it becomes the victim.
void test_touch_order() {
    LruSet s(4);
    s.insert(1);
    s.insert(2);
    s.insert(3);           // most recent order: 3, 2, 1
    check(s.touch(1), "touch: a held block is touched");
    check_eq(s.stats().touches, 1, "touch: counted");

    int victim = -1;
    check(s.evict_one(victim), "touch: an eviction is available");
    check_eq(victim, 2, "touch: block 1 moved off the back, so 2 is the victim");

    check(!s.touch(99), "touch: an unheld block is refused");
    check_eq(s.stats().refused, 1, "touch: the refusal is counted");
}

// Case 4: a pinned block is never chosen; when only pinned blocks remain, evict_one refuses.
void test_pinned_never_evicted() {
    LruSet s(4);
    s.insert(1);
    s.insert(2);
    s.insert(3);
    check(s.pin(2), "pin: block 2 pins");
    check(s.is_pinned(2), "pin: block 2 reports pinned");
    check_eq(s.pinned(), 1, "pin: one pinned");

    int victim = -1;
    check(s.evict_one(victim), "pin: an unpinned victim exists");
    check_eq(victim, 1, "pin: the oldest unpinned block is the victim");
    check(s.evict_one(victim), "pin: a second unpinned victim exists");
    check_eq(victim, 3, "pin: the next oldest unpinned block");

    check(!s.evict_one(victim), "pin: every remaining block is pinned, so eviction refuses");
    check_eq(s.size(), 1, "pin: the pinned block is still held");
    check(s.contains(2), "pin: block 2 survived both evictions");
    check_eq(s.stats().refused, 1, "pin: the refusal is counted");

    check(!s.pin(2), "pin: pinning an already pinned block is refused");
    check(!s.pin(99), "pin: pinning an unheld block is refused");
}

// Case 5: unpin returns a block to the most-recent end of the unpinned order.
void test_unpin() {
    LruSet s(4);
    s.insert(1);
    s.insert(2);
    s.pin(1);
    check_eq(s.pinned(), 1, "unpin: block 1 pinned");
    check(s.unpin(1), "unpin: block 1 releases");
    check(!s.is_pinned(1), "unpin: block 1 no longer pinned");
    check_eq(s.pinned(), 0, "unpin: nothing pinned");
    check_eq(s.stats().unpins, 1, "unpin: counted");

    int victim = -1;
    check(s.evict_one(victim), "unpin: an eviction is available");
    check_eq(victim, 2, "unpin: block 1 came back at the front, so 2 is the victim");

    check(!s.unpin(1), "unpin: releasing an unpinned block is refused");
    check(!s.unpin(99), "unpin: releasing an unheld block is refused");
}

// Case 6: capacity is a hard limit; a full set refuses an insert and counts it.
void test_capacity() {
    LruSet s(2);
    check(s.insert(10), "capacity: first insert lands");
    check(s.insert(11), "capacity: second insert lands");
    check(s.full(), "capacity: the set reports full");
    check(!s.insert(12), "capacity: an insert past capacity is refused");
    check_eq(s.size(), 2, "capacity: the set did not grow");
    check_eq(s.stats().refused, 1, "capacity: the refusal is counted");
}

// Case 7: the counters add up, and clear returns the set to fresh.
void test_stats_and_clear() {
    LruSet s(4);
    s.insert(1);
    s.insert(2);
    s.touch(1);
    s.pin(2);
    s.unpin(2);
    int victim = -1;
    s.evict_one(victim);

    const auto st = s.stats();
    check_eq(st.inserts, 2, "stats: inserts");
    check_eq(st.touches, 1, "stats: touches");
    check_eq(st.pins, 1, "stats: pins");
    check_eq(st.unpins, 1, "stats: unpins");
    check_eq(st.evictions, 1, "stats: evictions");
    check_eq(st.refused, 0, "stats: no refusal on this path");

    s.clear();
    check(s.empty(), "clear: empty");
    check_eq(s.size(), 0, "clear: size 0");
    check_eq(s.pinned(), 0, "clear: pinned 0");
    check_eq(s.stats().inserts, 0, "clear: counters reset");
}

}  // namespace

int main() {
    test_fresh();
    test_insert();
    test_touch_order();
    test_pinned_never_evicted();
    test_unpin();
    test_capacity();
    test_stats_and_clear();
    return hyper::test::report("kv_lru_test");
}
