// tests/core/arbiter_test.cpp - the aggressive-offload arbiter.
//
// What must hold: an item read this step is never offloaded; an item whose copy back
// would land past its next use is kept even when it is the coldest; the rest leave by
// value per byte, RAM before disk, ties by ClassId; a deficit nothing legal can cover
// is reported with its byte count and the class that had to stay; two runs on one
// input agree; an empty plan does nothing; and offload_value moves the right way in
// each of its three inputs.
// No card, no Engine, no model, no clock.
#include "runtime/net_load/arbiter.hpp"

#include "../lib/check.hpp"

#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::net_load::Action;
using hyper::net_load::Arbiter;
using hyper::net_load::ClassId;
using hyper::net_load::Decision;
using hyper::net_load::Item;
using hyper::net_load::action_name;
using hyper::net_load::class_name;
using hyper::net_load::offload_value;

constexpr unsigned long long kMib = 1ull << 20;

Item item(ClassId id, unsigned long long bytes, double next_use_ms, double copy_back_ms,
          double value_per_byte, bool read_this_step = false) {
    Item it;
    it.id = id;
    it.vram_bytes = bytes;
    it.next_use_ms = next_use_ms;
    it.copy_back_ms = copy_back_ms;
    it.value_per_byte = value_per_byte;
    it.read_this_step = read_this_step;
    return it;
}

int find(const Decision* out, int n, ClassId id) {
    for (int i = 0; i < n; ++i)
        if (out[i].id == id) return i;
    return -1;
}

int count_newlines(const std::string& text) {
    int n = 0;
    for (char c : text)
        if (c == '\n') ++n;
    return n;
}

}  // namespace

int main() {
    // 1. An item the current step reads never leaves, even when it is the coldest.
    // The warmer item gives its bytes instead.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[2];
        items[0] = item(ClassId::KvMain, kMib * 8, 100.0, 1.0, 0.0, true);
        items[1] = item(ClassId::Dense, kMib * 4, 100.0, 1.0, 5.0, false);

        const int n = a.decide(items, 2, kMib * 4, 0.0);
        check_eq(n, 2, "read: one decision an item");

        const int read_at = find(out, n, ClassId::KvMain);
        check(read_at >= 0 && out[read_at].action == Action::Keep,
              "read: a class read this step is kept");
        const int dense_at = find(out, n, ClassId::Dense);
        check(dense_at >= 0 && out[dense_at].action == Action::OffloadToRam,
              "read: the warmer idle class gives its bytes");
        check(!a.shortfall(), "read: the deficit is met without a shortfall");
    }

    // 2. An item that cannot be brought back before its layer needs it is kept even
    // when it has the lowest value per byte; a warmer item is evicted instead.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[2];
        items[0] = item(ClassId::Dense, kMib * 4, 5.0, 10.0, 0.0);   // coldest, too late
        items[1] = item(ClassId::KvMain, kMib * 4, 100.0, 1.0, 9.0);  // warmer, can return

        const int n = a.decide(items, 2, kMib * 4, 0.0);
        check_eq(n, 2, "late: one decision an item");

        const int dense_at = find(out, n, ClassId::Dense);
        check(dense_at >= 0 && out[dense_at].action == Action::Keep,
              "late: the too-late class is kept even as the coldest");
        const int kv_at = find(out, n, ClassId::KvMain);
        check(kv_at >= 0 && out[kv_at].action == Action::OffloadToRam,
              "late: something warmer is evicted instead");
        check(!a.shortfall(), "late: the warmer eviction covers the deficit");
    }

    // 3a. Eviction follows value per byte: the cheapest bytes leave first and the
    // expensive class stays.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[3];
        items[0] = item(ClassId::Scratch, kMib, 100.0, 1.0, 0.5);
        items[1] = item(ClassId::Staging, kMib, 100.0, 1.0, 0.25);
        items[2] = item(ClassId::Vision, kMib, 100.0, 1.0, 4.0);

        const int n = a.decide(items, 3, kMib * 2, 0.0);
        const int staging_at = find(out, n, ClassId::Staging);
        const int scratch_at = find(out, n, ClassId::Scratch);
        const int vision_at = find(out, n, ClassId::Vision);
        check(staging_at >= 0 && scratch_at >= 0 && vision_at >= 0, "order: every item decided");
        check(staging_at < scratch_at, "order: the lower value per byte leaves first");
        check(out[staging_at].action == Action::OffloadToRam,
              "order: the cheapest class goes to RAM");
        check(out[scratch_at].action == Action::OffloadToRam,
              "order: the next class goes to RAM");
        check(out[vision_at].action == Action::Keep,
              "order: the expensive class stays when the deficit is met");
    }

    // 3b. On an equal value per byte, a class that can still come back is evicted
    // before one that is parked on disk.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[2];
        items[0] = item(ClassId::KvMain, kMib, 40.0, 1.0, 1.0);  // dead at now=50
        items[1] = item(ClassId::Dense, kMib, 100.0, 1.0, 1.0);  // live

        const int n = a.decide(items, 2, kMib * 2, 50.0);
        const int dense_at = find(out, n, ClassId::Dense);
        const int kv_at = find(out, n, ClassId::KvMain);
        check(dense_at >= 0 && kv_at >= 0, "tier: every item decided");
        check(dense_at < kv_at, "tier: RAM is preferred before NVMe on a tie");
        check(out[dense_at].action == Action::OffloadToRam,
              "tier: the live class moves to RAM");
        check(out[kv_at].action == Action::OffloadToNvme,
              "tier: the class with no use in the plan moves to disk");
    }

    // 4. A deficit nothing legal can cover is reported by size and by the coldest
    // class that had to stay.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[1];
        items[0] = item(ClassId::Dense, kMib * 2, 5.0, 10.0, 0.0);

        const int n = a.decide(items, 1, kMib * 8, 0.0);
        check_eq(n, 1, "shortfall: one decision an item");
        check(a.shortfall(), "shortfall: the deficit is reported");
        check_eq(static_cast<long long>(a.shortfall_bytes()), static_cast<long long>(kMib * 8),
                 "shortfall: the missing bytes are counted");
        check(std::string(a.shortfall_name()) == class_name(ClassId::Dense),
              "shortfall: the coldest class that stayed is named");
        check_has(a.explain(), "copy back would finish late",
                  "shortfall: the reason is the copy window");
    }

    // 5. Ties break by ClassId and the plan is reproducible: the same input twice
    // gives the same decisions, in the same order, with the same text.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[2];
        items[0] = item(ClassId::KvMain, kMib, 100.0, 1.0, 1.0);
        items[1] = item(ClassId::Dense, kMib, 100.0, 1.0, 1.0);

        const int n = a.decide(items, 2, kMib, 0.0);
        const int dense_at = find(out, n, ClassId::Dense);
        const int kv_at = find(out, n, ClassId::KvMain);
        check(dense_at >= 0 && kv_at >= 0, "ties: every item decided");
        check(dense_at < kv_at, "ties: the lower ClassId is evicted first");
        check(out[dense_at].action == Action::OffloadToRam,
              "ties: the chosen class leaves for RAM");
        check(out[kv_at].action == Action::Keep,
              "ties: the other class stays");

        const std::string first = a.explain();
        check_eq(count_newlines(first), n - 1, "ties: one line a decision");
        const int again = a.decide(items, 2, kMib, 0.0);
        check_eq(again, n, "ties: the second call holds the same count");
        check(first == a.explain(), "ties: two runs on one input agree");
    }

    // 6. An empty plan is a no-op: no decision, no shortfall, no text.
    {
        Decision out[4];
        Arbiter a(out, 4);
        check_eq(a.decide(nullptr, 0, kMib * 4, 0.0), 0, "empty: no decision");
        check_eq(a.count(), 0, "empty: the count is zero");
        check(!a.shortfall(), "empty: a deficit with no items is not a shortfall");
        check(a.explain().empty(), "empty: the report is empty");
        check(std::string(a.refusal()) == "none", "empty: the call is not a refusal");
    }

    // 7. A class that is not resident but is needed inside its copy window comes back;
    // one with no future use stays put.
    {
        Decision out[8];
        Arbiter a(out, 8);
        Item items[2];
        items[0] = item(ClassId::Vision, 0, 100.0, 2.0, 1.0);
        items[1] = item(ClassId::PageCache, 0, 0.0, 0.0, 1.0);

        const int n = a.decide(items, 2, 0, 10.0);
        const int vision_at = find(out, n, ClassId::Vision);
        const int page_at = find(out, n, ClassId::PageCache);
        check(vision_at >= 0 && out[vision_at].action == Action::BringBack,
              "resident: an absent class needed soon is brought back");
        check(page_at >= 0 && out[page_at].action == Action::Keep,
              "resident: an absent class with no use is left alone");
    }

    // 8. The value helper rises with time saved and uses, falls with bytes, and a
    // zero or broken input contributes nothing.
    {
        const double base = offload_value(1.0, 1.0, 1024);
        check(base > 0.0, "value: a real input is positive");
        check(offload_value(2.0, 1.0, 1024) > base, "value: rises with time saved");
        check(offload_value(1.0, 2.0, 1024) > base, "value: rises with uses");
        check(offload_value(1.0, 1.0, 2048) < base, "value: falls as the bytes grow");
        check(offload_value(1.0, 1.0, 0) == 0.0, "value: zero bytes is zero");
        check(offload_value(0.0, 1.0, 1024) == 0.0, "value: no saving is zero");
        check(offload_value(-1.0, 1.0, 1024) == 0.0, "value: a negative saving is zero");
        check(offload_value(1.0, 0.0, 1024) == 0.0, "value: no uses is zero");
    }

    // 9. The action names are the stable strings the report and the debug line use.
    {
        check(std::string(action_name(Action::Keep)) == "keep", "name: keep");
        check(std::string(action_name(Action::OffloadToRam)) == "offload_ram",
              "name: offload_ram");
        check(std::string(action_name(Action::OffloadToNvme)) == "offload_nvme",
              "name: offload_nvme");
        check(std::string(action_name(Action::BringBack)) == "bring_back", "name: bring_back");
    }

    return hyper::test::report("arbiter_test");
}
