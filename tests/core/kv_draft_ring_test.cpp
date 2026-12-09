// tests/core/kv_draft_ring_test.cpp - the drafter's own KV region, host only.
//
// The draft ring is the only place a speculative row may land, so a rejected draft is dropped
// by rolling this ring back and nothing else.  The dangerous cases are a rollback that reaches
// past what the pass wrote (it must be refused, not clamped onto a kept row) and the wrap (the
// ring must still report its live blocks and hand out block ids that wrapped).  These tests pin
// both, and that a rollback returns the write head to the marker exactly: no card, no model.
#include "../lib/check.hpp"
#include "cache/kv_host/draft_ring.hpp"

#include <string>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::kv_host::DraftRing;

// Case 1: a fresh ring is sized as asked and holds nothing.
void test_fresh() {
    DraftRing ring(2, 4);
    check(ring.on(), "fresh: ring is on");
    check_eq(ring.blocks(), 2, "fresh: blocks");
    check_eq(ring.rows_per_block(), 4, "fresh: rows per block");
    check_eq(static_cast<long long>(ring.capacity_rows()), 8, "fresh: capacity rows");
    check_eq(static_cast<long long>(ring.live_rows()), 0, "fresh: no live rows");
    check_eq(ring.live_blocks(), 0, "fresh: no live blocks");
    check_eq(ring.rows_written(), 0, "fresh: nothing written");
    check_eq(static_cast<long long>(ring.marker()), 0, "fresh: marker at 0");
    check_eq(static_cast<long long>(ring.write_pos()), 0, "fresh: head at 0");

    DraftRing off(0, 4);
    check(!off.on(), "fresh: zero blocks is off");
    check_eq(off.advance(), -1, "fresh: an off ring refuses to advance");
}

// Case 2: begin marks the head; advance fills a block, then a second; live blocks follow.
void test_advance_and_live_blocks() {
    DraftRing ring(2, 4);
    ring.begin();
    for (int i = 0; i < 4; ++i) {
        check_eq(ring.advance(), 0, "advance: first block holds the first four rows");
    }
    check_eq(ring.live_blocks(), 1, "advance: one block live");
    check_eq(static_cast<long long>(ring.live_rows()), 4, "advance: four rows live");

    check_eq(ring.advance(), 1, "advance: the fifth row lands in block 1");
    check_eq(ring.live_blocks(), 2, "advance: a second block is live, partial");
    check_eq(ring.rows_written(), 5, "advance: five rows in this pass");
}

// Case 3: the ring wraps at the end and keeps the block ids cycling.
void test_wrap() {
    DraftRing ring(2, 4);
    ring.begin();
    std::vector<int> ids;
    for (int i = 0; i < 9; ++i) ids.push_back(ring.advance());

    // Two full blocks then the ninth row overwrites the oldest block and lands in block 0.
    const int want[9] = {0, 0, 0, 0, 1, 1, 1, 1, 0};
    for (int i = 0; i < 9; ++i) {
        check_eq(ids[static_cast<std::size_t>(i)], want[i], "wrap: block id sequence");
    }

    // The window is at most the ring: the eighth advance dropped the oldest block, so five rows
    // remain live (the four of block 1 plus the new row in block 0).
    check_eq(static_cast<long long>(ring.live_rows()), 5, "wrap: live rows after the wrap");
    check_eq(ring.live_blocks(), 2, "wrap: live blocks across the wrap");
    check_eq(static_cast<long long>(ring.write_pos()), 9, "wrap: head advanced 9 rows");
}

// Case 4: rollback drops exactly the rows asked and returns the head to the marker.
void test_rollback_to_marker() {
    DraftRing ring(2, 4);
    ring.begin();
    ring.advance();
    ring.advance();
    ring.advance();
    check_eq(ring.rows_written(), 3, "rollback: three rows written");

    std::string err = "sentinel";
    check(ring.rollback(1, err), "rollback: one row is dropped");
    check(err.empty(), "rollback: a good rollback clears the error");
    check_eq(ring.rows_written(), 2, "rollback: two rows remain in the pass");
    check_eq(static_cast<long long>(ring.live_rows()), 2, "rollback: two rows live");

    check(ring.rollback(2, err), "rollback: the rest of the pass is dropped");
    check_eq(ring.rows_written(), 0, "rollback: no rows in the pass");
    check_eq(static_cast<long long>(ring.live_rows()), 0, "rollback: no rows live");
    check_eq(static_cast<long long>(ring.write_pos()), static_cast<long long>(ring.marker()),
             "rollback: the head is back at the marker");
    check_eq(ring.live_blocks(), 0, "rollback: no blocks live");
}

// Case 5: a rollback larger than the pass wrote is refused by name and changes nothing.
void test_over_rollback_refused() {
    DraftRing ring(2, 4);
    ring.begin();
    ring.advance();
    ring.advance();

    std::string err;
    check(!ring.rollback(3, err), "over rollback: three rows for a two-row pass is refused");
    check_has(err, "draft_ring_over_rollback", "over rollback: the refusal is named");
    check_eq(ring.rows_written(), 2, "over rollback: the pass is unchanged");
    check_eq(static_cast<long long>(ring.live_rows()), 2, "over rollback: the live rows are unchanged");
    check_eq(ring.refusals(), 1, "over rollback: counted once");

    check(!ring.rollback(-1, err), "over rollback: a negative count is refused");
    check_eq(ring.refusals(), 2, "over rollback: the negative count is counted too");
}

// Case 6: the ring is its own region, so two rings never see each other's rows.
void test_separate_region() {
    DraftRing draft(2, 4);
    DraftRing other(2, 4);

    draft.begin();
    draft.advance();
    draft.advance();

    check_eq(static_cast<long long>(other.write_pos()), 0, "separate: the other ring is untouched");
    check_eq(other.live_blocks(), 0, "separate: the other ring has no live block");

    // Rolling the draft back cannot move the other ring, and reset returns a ring to fresh.
    std::string err;
    check(draft.rollback(2, err), "separate: the draft ring rolls back");
    draft.reset();
    check_eq(static_cast<long long>(draft.write_pos()), 0, "separate: reset clears the head");
    check_eq(static_cast<long long>(draft.marker()), 0, "separate: reset clears the marker");
    check_eq(draft.refusals(), 0, "separate: reset clears the refusal count");
}

}  // namespace

int main() {
    test_fresh();
    test_advance_and_live_blocks();
    test_wrap();
    test_rollback_to_marker();
    test_over_rollback_refused();
    test_separate_region();
    return hyper::test::report("kv_draft_ring_test");
}
