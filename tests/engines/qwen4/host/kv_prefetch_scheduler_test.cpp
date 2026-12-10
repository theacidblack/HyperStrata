// dev/tests/engines/qwen4/host/kv_prefetch_scheduler_test.cpp - the host KV lookahead prefetch scheduler's laws.
//
// The scheduler is the host half of BasinKV's KV offload (PolyStrata 654eab8): the authoritative KV stays in
// host RAM and a small window of blocks is kept on the card, prefetched ahead of the QSA selection.  This test
// pins the four facts the caller relies on:
//   1. a prefetch lists exactly the not-resident blocks, in selection order, and land() makes them resident;
//   2. a re-selected resident (or in-flight) block is never fetched twice;
//   3. when the staging window is full, the oldest resident block is evicted first, deterministically;
//   4. a selected block needed before its prefetch lands is reported late, never treated as resident.
// Host only: no card, no model, no file, no CUDA.
#include <cstdio>
#include <vector>

#include "cache/kv_host/prefetch.hpp"

using hyper::kv_host::PrefetchScheduler;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// 1. Fetch order and residency.
void test_fetch_order_and_residency() {
    PrefetchScheduler s(4);
    const std::vector<int> sel = {1, 2, 3};
    const PrefetchScheduler::Plan p = s.prefetch(sel);
    check(p.fetch.size() == 3 && p.fetch[0] == 1 && p.fetch[1] == 2 && p.fetch[2] == 3,
          "the fetch list is the selection in order");
    check(p.evict.empty(), "nothing is evicted while the window has room");
    check(s.pending_count() == 3 && s.resident_count() == 0, "three blocks are in flight, none resident yet");

    s.land_all();
    check(s.resident_count() == 3, "landing installs every in-flight block");
    check(s.resident(1) && s.resident(2) && s.resident(3), "all three blocks are resident after landing");
    check(s.order().size() == 3 && s.order()[0] == 1 && s.order()[2] == 3, "residency keeps issue order");
}

// 2. A re-selected block is not fetched twice, whether resident or still in flight.
void test_no_double_fetch() {
    PrefetchScheduler s(4);
    s.prefetch(std::vector<int>{1, 2, 3});
    s.land_all();

    const PrefetchScheduler::Plan again = s.prefetch(std::vector<int>{1, 2, 3});
    check(again.fetch.empty(), "resident blocks are not fetched again");
    check(again.evict.empty(), "a no-op prefetch evicts nothing");

    const PrefetchScheduler::Plan more = s.prefetch(std::vector<int>{2, 4});
    check(more.fetch.size() == 1 && more.fetch[0] == 4, "only the new block is fetched");

    // An in-flight block is not queued twice.
    PrefetchScheduler t(4);
    t.prefetch(std::vector<int>{5, 6});
    const PrefetchScheduler::Plan dup = t.prefetch(std::vector<int>{5, 6, 7});
    check(dup.fetch.size() == 1 && dup.fetch[0] == 7, "in-flight blocks are not fetched twice");

    // A duplicate id inside one selection counts once.
    PrefetchScheduler u(4);
    const PrefetchScheduler::Plan one = u.prefetch(std::vector<int>{9, 9, 9});
    check(one.fetch.size() == 1 && one.fetch[0] == 9, "a repeated id in one selection is issued once");
}

// 3. Deterministic eviction: oldest resident first, ties by insertion order.
void test_eviction_order() {
    PrefetchScheduler s(2);
    s.prefetch(std::vector<int>{1, 2});
    s.land_all();
    check(s.order()[0] == 1 && s.order()[1] == 2, "blocks 1 then 2 are resident, oldest first");

    const PrefetchScheduler::Plan p = s.prefetch(std::vector<int>{3, 4});
    check(p.evict.size() == 2 && p.evict[0] == 1 && p.evict[1] == 2,
          "the two oldest resident blocks are evicted, in order");
    check(p.fetch.size() == 2 && p.fetch[0] == 3 && p.fetch[1] == 4, "the two new blocks are fetched");
    s.land_all();
    check(s.resident_count() == 2 && s.order()[0] == 3 && s.order()[1] == 4, "the window holds only the new blocks");
    check(!s.resident(1) && !s.resident(2), "the evicted blocks are gone");
}

// 4. A block needed before its prefetch lands is reported late, never silently read.
void test_late_is_reported() {
    PrefetchScheduler s(2);
    s.prefetch(std::vector<int>{5});
    check(s.pending(5) && !s.resident(5), "block 5 is in flight, not resident");

    const PrefetchScheduler::Need before = s.need(std::vector<int>{5});
    check(before.ready.empty(), "a block in flight is not reported ready");
    check(before.late.size() == 1 && before.late[0] == 5, "a block needed before it lands is reported late");

    s.land(5);
    const PrefetchScheduler::Need after = s.need(std::vector<int>{5});
    check(after.late.empty() && after.ready.size() == 1 && after.ready[0] == 5,
          "once landed the block is reported ready");

    // A block that was never prefetched is late too, and the resident one beside it is still ready.
    const PrefetchScheduler::Need mixed = s.need(std::vector<int>{5, 6});
    check(mixed.ready.size() == 1 && mixed.ready[0] == 5, "the resident block is ready");
    check(mixed.late.size() == 1 && mixed.late[0] == 6, "the never-fetched block is reported late");
}

// A zero-capacity window fetches nothing and every need is late: it never pretends to hold a block.
void test_zero_capacity() {
    PrefetchScheduler s(0);
    const PrefetchScheduler::Plan p = s.prefetch(std::vector<int>{1, 2});
    check(p.fetch.empty(), "a zero-capacity window fetches nothing");
    const PrefetchScheduler::Need n = s.need(std::vector<int>{1, 2});
    check(n.ready.empty() && n.late.size() == 2, "every needed block is late with no staging");
}

}  // namespace

int main() {
    test_fetch_order_and_residency();
    test_no_double_fetch();
    test_eviction_order();
    test_late_is_reported();
    test_zero_capacity();
    if (failures != 0) {
        std::fprintf(stderr, "kv_prefetch_scheduler_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("kv_prefetch_scheduler_test: %d checks\n", checks);
    return 0;
}
