// tests/core/net_load_classes_test.cpp - the net-load class table: a fixed container, its arithmetic
// and the accounting that makes one line true.
//
// The balancer reads one row per class of memory the engine holds.  The laws of that table are pure
// host facts and need no card and no model:
//
//   1. add() appends and hands back the row, and find() hands back the same row;
//   2. an id is added once - a second add is refused and leaves the table as it was;
//   3. the table holds kMax rows and refuses the next one;
//   4. bytes_of and floors_of sum one tier only;
//   5. every class this model owns has a row, a name and a place in the sums;
//   6. the three tier totals equal the per-class sum, on the table and in the line;
//   7. verify() catches a class whose bytes moved behind the table's back and names it;
//   8. the per-class counters accumulate and read back without allocation;
//   9. line() names every class, detail() carries one line a class with its counters, and json() is
//      balanced and names every class id.
#include "runtime/net_load/classes.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;
using hyper::net_load::Class;
using hyper::net_load::ClassId;
using hyper::net_load::Table;
using hyper::net_load::Tier;

constexpr unsigned int kClassCount = 30;
constexpr unsigned int kTierCount = 3;
constexpr unsigned long long kMib = 1ull << 20;

Tier tier_of(unsigned int i) { return (Tier) (unsigned char) (i % 3u); }

// The census as the engine must add it: one row each, in enumerator order, with a real-size byte
// count that grows class by class so the sum is checkable by hand.
void build_all(Table& t) {
    for (unsigned int i = 0; i < kClassCount; ++i)
        t.add((ClassId) (unsigned char) i, tier_of(i), (unsigned long long) (i + 1) * kMib, true);
}

unsigned int count_char(const std::string& s, char want) {
    unsigned int n = 0;
    for (char ch : s)
        if (ch == want) ++n;
    return n;
}

}  // namespace

int main() {
    std::printf("net_load_classes_test\n");

    // 1. add() appends, hands back the row, and find() finds the same row.
    {
        Table t;
        check_eq(t.n, 0, "a fresh table is empty");
        Class* dense = t.add(ClassId::Dense, Tier::Vram, 1234, true);
        check(dense != nullptr, "add returns the new entry");
        check_eq(t.n, 1, "add increments n");
        check_eq((long long) dense->id, (long long) ClassId::Dense, "the entry carries the id it was added with");
        check_eq((long long) dense->tier, (long long) Tier::Vram, "the entry carries its tier");
        check_eq((long long) dense->bytes, 1234, "the entry carries its bytes");
        check(dense->reclaimable, "the entry carries its reclaimable flag");
        check_eq((long long) dense->floor, 0, "a new entry starts with no floor");
        check_eq((long long) dense->cap, 0, "a new entry starts with no cap");
        check_eq((long long) dense->pinned_bytes, 0, "a new entry starts with no pinned bytes");
        check_eq((long long) dense->stats.hits, 0, "a new entry starts with no hits");
        check(!dense->in_use, "a new entry starts unused");

        Class* same = t.find(ClassId::Dense);
        check(same == dense, "find returns the row add returned");
        check_eq((long long) same->bytes, 1234, "find reads back the bytes");

        Class* second = t.add(ClassId::RoutedExpert, Tier::Ram, 99, false);
        check(second != nullptr && second != dense, "a second class gets its own row");
        check_eq(t.n, 2, "n counts both rows");
        check(!second->reclaimable, "reclaimable false is kept as false");
        check(t.find(ClassId::Dense) == dense, "the first row does not move when a second is added");
        check(t.find(ClassId::Ple) == nullptr, "find on an absent class is null");
    }

    // 1b. The full-row overload carries the floor, the cap and the reclaim flag in one call.
    {
        Table t;
        Class* c = t.add(ClassId::KvMain, Tier::Vram, 400 * kMib, 100 * kMib, 396 * kMib, true);
        check(c != nullptr, "the full-row add returns the new entry");
        check_eq((long long) c->floor, (long long) (100 * kMib), "the full-row add keeps its floor");
        check_eq((long long) c->cap, (long long) (396 * kMib), "the full-row add keeps its cap");
        check_eq((long long) c->floor_bytes(), (long long) c->floor, "floor_bytes() reads the floor");
        check_eq((long long) c->cap_bytes(), (long long) c->cap, "cap_bytes() reads the cap");
        check(c->reclaimable, "the full-row add keeps its reclaim flag");
        check(c->stats.hits == 0 && c->stats.misses == 0, "the full-row add starts its counters at zero");
    }

    // 2. One id, one row: a duplicate is refused and changes nothing.
    {
        Table t;
        Class* first = t.add(ClassId::KvMain, Tier::Vram, 500, true);
        Class* dup = t.add(ClassId::KvMain, Tier::Nvme, 7777, false);
        check(dup == nullptr, "a duplicate id is refused");
        check_eq(t.n, 1, "a refused add leaves n alone");
        check(t.find(ClassId::KvMain) == first, "a refused add leaves the existing row in place");
        check_eq((long long) first->bytes, 500, "a refused add does not overwrite the row's bytes");
        check_eq((long long) first->tier, (long long) Tier::Vram, "a refused add does not overwrite its tier");
    }

    // 3. The table is full at kMax, and the next add is refused.
    {
        Table t;
        bool added = true;
        for (int i = 0; i < Table::kMax; ++i) {
            Class* c = t.add((ClassId) (unsigned char) i, Tier::Ram, (unsigned long long) (i + 1), true);
            added = added && c != nullptr;
        }
        check(added, "every add up to kMax succeeds");
        check_eq(t.n, Table::kMax, "the table is full at kMax");
        check(t.add((ClassId) (unsigned char) Table::kMax, Tier::Ram, 1, true) == nullptr,
              "one past kMax is refused");
        check_eq(t.n, Table::kMax, "a refused full add leaves n at kMax");
        check_eq((long long) t.find((ClassId) (unsigned char) 0)->bytes, 1, "a refused full add leaves the rows alone");
    }

    // 4. bytes_of, floors_of and pinned_of sum one tier and ignore the others.
    {
        Table t;
        Class* a = t.add(ClassId::Dense, Tier::Vram, 100, true);
        Class* b = t.add(ClassId::SharedExpert, Tier::Vram, 250, false);
        Class* c = t.add(ClassId::RoutedExpert, Tier::Ram, 1000, true);
        Class* d = t.add(ClassId::Ple, Tier::Nvme, 4096, true);
        a->floor = 10;
        b->floor = 20;
        c->floor = 30;
        d->floor = 40;
        a->pinned_bytes = 5;
        b->pinned_bytes = 7;

        check_eq((long long) t.bytes_of(Tier::Vram), 350, "vram bytes sum only the vram rows");
        check_eq((long long) t.bytes_of(Tier::Ram), 1000, "ram bytes sum only the ram rows");
        check_eq((long long) t.bytes_of(Tier::Nvme), 4096, "nvme bytes sum only the nvme rows");
        check_eq((long long) t.floors_of(Tier::Vram), 30, "vram floors sum only the vram rows");
        check_eq((long long) t.floors_of(Tier::Ram), 30, "ram floors sum only the ram rows");
        check_eq((long long) t.floors_of(Tier::Nvme), 40, "nvme floors sum only the nvme rows");
        check_eq((long long) t.pinned_of(Tier::Vram), 12, "vram pinned sums only the vram rows");
        check_eq((long long) t.pinned_of(Tier::Ram), 0, "a tier with no pinned bytes sums to zero");

        Table empty;
        check_eq((long long) empty.bytes_of(Tier::Vram), 0, "an empty table sums to zero bytes");
        check_eq((long long) empty.floors_of(Tier::Nvme), 0, "an empty table sums to zero floors");
    }

    // 5. Every enumerator has a name, and no two names collide.
    {
        bool non_null = true, non_empty = true, distinct = true;
        const char* seen[kClassCount];
        for (unsigned int i = 0; i < kClassCount; ++i) {
            const char* name = hyper::net_load::class_name((ClassId) (unsigned char) i);
            non_null = non_null && name != nullptr;
            non_empty = non_empty && name != nullptr && name[0] != '\0';
            seen[i] = name;
            for (unsigned int j = 0; j < i; ++j) {
                if (seen[j] != nullptr && name != nullptr && std::strcmp(seen[j], name) == 0) distinct = false;
            }
        }
        check(non_null, "every class enumerator has a name");
        check(non_empty, "every class name is non-empty");
        check(distinct, "no two class enumerators share a name");

        bool tiers_ok = true, tiers_distinct = true;
        const char* tnames[kTierCount];
        for (unsigned int i = 0; i < kTierCount; ++i) {
            const char* name = hyper::net_load::tier_name((Tier) (unsigned char) i);
            tiers_ok = tiers_ok && name != nullptr && name[0] != '\0';
            tnames[i] = name;
            for (unsigned int j = 0; j < i; ++j) {
                if (tnames[j] != nullptr && name != nullptr && std::strcmp(tnames[j], name) == 0) tiers_distinct = false;
            }
        }
        check(tiers_ok, "every tier enumerator has a name");
        check(tiers_distinct, "no two tier enumerators share a name");

        // The three names are the three words the report prints.
        check_text(hyper::net_load::tier_name(Tier::Vram), "vram", "vram is named vram");
        check_text(hyper::net_load::tier_name(Tier::Ram), "ram", "ram is named ram");
        check_text(hyper::net_load::tier_name(Tier::Nvme), "nvme", "nvme is named nvme");
        check_text(hyper::net_load::class_name(ClassId::RoutedExpert), "routed_expert", "routed expert keeps its name");
        check_text(hyper::net_load::class_name(ClassId::KvIndexerPooled), "kv_indexer_pooled",
                   "the pooled indexer keeps its name");
        check_text(hyper::net_load::class_name(ClassId::ColdExpertDisk), "cold_expert_disk",
                   "cold experts on disk keep their name");
        check_text(hyper::net_load::class_name(ClassId::ParkedConversation), "parked_conversation",
                   "parked conversations keep their name");

        // Out of range is named "unknown", not a read past the name table.
        check_text(hyper::net_load::class_name((ClassId) (unsigned char) kClassCount), "unknown",
                   "an out-of-range class is named unknown");
        check_text(hyper::net_load::tier_name((Tier) (unsigned char) kTierCount), "unknown",
                   "an out-of-range tier is named unknown");
    }

    // 6. Every class of this model is present, and the tier totals equal the per-class sum.
    {
        Table t;
        build_all(t);
        check_eq(t.n, (long long) kClassCount, "the census adds every class exactly once");

        unsigned long long want[kTierCount] = {0, 0, 0}, want_all = 0;
        for (unsigned int i = 0; i < kClassCount; ++i) {
            const unsigned long long bytes = (unsigned long long) (i + 1) * kMib;
            want[i % 3u] += bytes;
            want_all += bytes;
        }

        const hyper::net_load::TierTotals total = t.total_by_tier();
        check_eq((long long) total.vram, (long long) want[0], "total_by_tier vram equals the vram rows");
        check_eq((long long) total.ram, (long long) want[1], "total_by_tier ram equals the ram rows");
        check_eq((long long) total.nvme, (long long) want[2], "total_by_tier nvme equals the nvme rows");
        check_eq((long long) total.all(), (long long) want_all, "the three totals sum to every row added");
        check_eq((long long) (t.bytes_of(Tier::Vram) + t.bytes_of(Tier::Ram) + t.bytes_of(Tier::Nvme)),
                 (long long) want_all, "the tier sums equal the totals");
        check(t.verify(), "a table built through add() verifies");

        // The line's totals are the same three numbers, and it names every class.
        const std::string line = t.line();
        for (unsigned int i = 0; i < kClassCount; ++i)
            check_has(line, std::string(hyper::net_load::class_name((ClassId) (unsigned char) i)),
                      "line() names every class");
        check_has(line, " vram=" + std::to_string(want[0] / kMib) + "MiB", "line totals carry vram");
        check_has(line, " ram=" + std::to_string(want[1] / kMib) + "MiB", "line totals carry ram");
        check_has(line, " nvme=" + std::to_string(want[2] / kMib) + "MiB", "line totals carry nvme");
        check_has(line, " all=" + std::to_string(want_all / kMib) + "MiB", "line totals carry the sum");
    }

    // 7. verify() catches a class whose bytes moved behind the table's back, and names it.
    {
        Table t;
        t.add(ClassId::Dense, Tier::Vram, 100 * kMib, true);
        t.add(ClassId::KvMain, Tier::Ram, 50 * kMib, true);
        check(t.verify(), "a table just built verifies");

        t.entries[0].bytes += kMib;  // a caller grew the class without telling the table
        const char* who = nullptr;
        check(!t.verify(&who), "a class that grew unaccounted fails verify()");
        check(who != nullptr, "verify() names the class on a mismatch");
        if (who != nullptr) check_text(std::string(who), "dense", "verify() names the class that moved");

        t.recount();
        check(t.verify(), "recount() re-records the rows and verify() is true again");

        check(t.set_bytes(ClassId::KvMain, 60 * kMib), "set_bytes finds a live class");
        check_eq((long long) t.find(ClassId::KvMain)->bytes, (long long) (60 * kMib), "set_bytes writes the row");
        check(t.verify(), "set_bytes keeps the accounting true");
        check(!t.set_bytes(ClassId::Ple, 1), "set_bytes refuses an absent class");
    }

    // 8. The per-class counters accumulate and read back; an absent class reads zero.
    {
        Table t;
        t.add(ClassId::RoutedExpert, Tier::Vram, 1024 * kMib, true);

        t.add_hit(ClassId::RoutedExpert);
        t.add_hit(ClassId::RoutedExpert);
        t.add_miss(ClassId::RoutedExpert);
        t.add_copy_ms(ClassId::RoutedExpert, 1.5);
        t.add_copy_ms(ClassId::RoutedExpert, 0.5);
        t.add_saved_ms(ClassId::RoutedExpert, 0.25);

        check_eq((long long) t.hits(ClassId::RoutedExpert), 2, "hits accumulate");
        check_eq((long long) t.misses(ClassId::RoutedExpert), 1, "misses accumulate");
        check_eq((long long) t.find(ClassId::RoutedExpert)->stats.hits, 2, "the row holds the hits the table counted");

        const double copy = t.copy_ms(ClassId::RoutedExpert);
        check(copy > 1.99 && copy < 2.01, "copy_ms accumulates as a double");
        const double saved = t.saved_ms(ClassId::RoutedExpert);
        check(saved > 0.24 && saved < 0.26, "saved_ms accumulates as a double");

        t.add_hit(ClassId::Ple);  // absent: a no-op, not a crash
        check_eq((long long) t.hits(ClassId::Ple), 0, "an absent class reads zero hits");
        check_eq((long long) t.misses(ClassId::Ple), 0, "an absent class reads zero misses");
        check(t.copy_ms(ClassId::Ple) == 0.0, "an absent class reads zero copy_ms");
        check(t.saved_ms(ClassId::Ple) == 0.0, "an absent class reads zero saved_ms");
    }

    // 9. detail() carries one line a class with its counters; json() is balanced and names every id.
    {
        Table t;
        build_all(t);
        t.add_hit((ClassId) 0);
        t.add_miss((ClassId) 0);

        const std::string detail = t.detail();
        check_eq((long long) count_char(detail, '\n') + 1, (long long) kClassCount,
                 "detail() prints one line a class");
        for (unsigned int i = 0; i < kClassCount; ++i)
            check_has(detail, std::string(hyper::net_load::class_name((ClassId) (unsigned char) i)),
                      "detail() names every class");
        check_has(detail, "hits=", "detail() carries hits");
        check_has(detail, "misses=", "detail() carries misses");
        check_has(detail, "copy_ms=", "detail() carries copy_ms");
        check_has(detail, "saved_ms=", "detail() carries saved_ms");

        const std::string json = t.json();
        check_eq((long long) count_char(json, '{'), (long long) count_char(json, '}'),
                 "json() has balanced braces");
        check_eq((long long) count_char(json, '['), (long long) count_char(json, ']'),
                 "json() has balanced brackets");
        check_has(json, "\"vram\":", "json() carries vram");
        check_has(json, "\"ram\":", "json() carries ram");
        check_has(json, "\"nvme\":", "json() carries nvme");
        check_has(json, "\"classes\":[", "json() carries the classes array");
        for (unsigned int i = 0; i < kClassCount; ++i)
            check_has(json, "\"" + std::string(hyper::net_load::class_name((ClassId) (unsigned char) i)) + "\"",
                      "json() names every class id");
    }

    // 10. fits(): a tier that is not a tier is refused, and a sum that would wrap is refused.
    {
        Table t;
        Class* a = t.add(ClassId::Dense, Tier::Vram, 100, true);
        a->floor = 1000;

        check(hyper::net_load::fits(t, Tier::Vram, 0), "zero extra bytes always fits");
        check(hyper::net_load::fits(t, Tier::Vram, 500), "a sum short of the wrap fits");
        check(!hyper::net_load::fits(t, (Tier) (unsigned char) kTierCount, 0), "a tier past nvme does not fit");
        check(!hyper::net_load::fits(t, (Tier) (unsigned char) 255, 0), "a far out-of-range tier does not fit");
        check(!hyper::net_load::fits(t, Tier::Vram, ~0ULL), "a sum that would wrap does not fit");
        check(hyper::net_load::fits(t, Tier::Vram, ~0ULL - 1000), "the last byte before the wrap fits");
        check(!hyper::net_load::fits(t, Tier::Vram, ~0ULL - 999), "one past the last byte does not fit");

        Table empty;
        check(hyper::net_load::fits(empty, Tier::Nvme, ~0ULL), "an empty tier fits any byte count");
    }

    return hyper::test::report("net_load_classes_test");
}
