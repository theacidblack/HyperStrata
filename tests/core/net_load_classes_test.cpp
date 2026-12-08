// tests/core/net_load_classes_test.cpp - the net-load class table: a fixed container and its arithmetic.
//
// The balancer reads one row per class of memory the engine holds.  Four laws of that table are
// pure host facts and need no card and no model:
//
//   1. add() appends and hands back the row, and find() hands back the same row;
//   2. an id is added once - a second add is refused and leaves the table as it was;
//   3. the table holds kMax rows and refuses the next one;
//   4. bytes_of and floors_of sum one tier only.
//
// It also pins that every enumerator has its own stable name, and that fits() refuses a tier that
// is not a tier and a sum that would wrap.
#include "runtime/net_load/classes.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <cstring>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_text;
using hyper::net_load::Class;
using hyper::net_load::ClassId;
using hyper::net_load::Table;
using hyper::net_load::Tier;

constexpr unsigned int kClassCount = 20;
constexpr unsigned int kTierCount = 3;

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

    // 4. bytes_of and floors_of sum one tier and ignore the others.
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

        check_eq((long long) t.bytes_of(Tier::Vram), 350, "vram bytes sum only the vram rows");
        check_eq((long long) t.bytes_of(Tier::Ram), 1000, "ram bytes sum only the ram rows");
        check_eq((long long) t.bytes_of(Tier::Nvme), 4096, "nvme bytes sum only the nvme rows");
        check_eq((long long) t.floors_of(Tier::Vram), 30, "vram floors sum only the vram rows");
        check_eq((long long) t.floors_of(Tier::Ram), 30, "ram floors sum only the ram rows");
        check_eq((long long) t.floors_of(Tier::Nvme), 40, "nvme floors sum only the nvme rows");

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

        // Out of range is named "unknown", not a read past the name table.
        check_text(hyper::net_load::class_name((ClassId) (unsigned char) kClassCount), "unknown",
                   "an out-of-range class is named unknown");
        check_text(hyper::net_load::tier_name((Tier) (unsigned char) kTierCount), "unknown",
                   "an out-of-range tier is named unknown");
    }

    // 6. fits(): a tier that is not a tier is refused, and a sum that would wrap is refused.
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
