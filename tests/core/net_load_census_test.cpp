// tests/core/net_load_census_test.cpp - the census contract the engine's memory ledger must keep.
//
// census_classes() fills a net_load::Table with one row per memory class the engine holds:
// twenty ClassIds, one tier and one byte count each.  Engine is not linked here, so this test
// pins what the census and its report promise without an engine:
//
//   1. a table of the twenty ClassIds holds all twenty rows, each add handing back its entry;
//   2. an id is added once - a repeat add is refused and the table stays at twenty;
//   3. Report::line() names NETLOAD, states classes=20, and its three tier sums are the sums
//      of the rows that were added, in MiB;
//   4. a class with zero bytes still prints a row, both on the line and in the detail block.
//
// A break in any of these means a class went missing from the census, a class was counted
// twice, or an honest zero was dropped from the report.
#include "runtime/net_load/classes.hpp"
#include "runtime/net_load/report.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::net_load::ClassId;
using hyper::net_load::Report;
using hyper::net_load::Table;
using hyper::net_load::Tier;

constexpr unsigned int kClassCount = 20;
constexpr unsigned long long kMib = 1ull << 20;

// The census order is the enumerator order the engine must add: one row each, never repeated.
constexpr ClassId kCensus[kClassCount] = {
    ClassId::Dense,          ClassId::GlobalDense,    ClassId::RoutedExpert,  ClassId::SharedExpert,
    ClassId::Ple,            ClassId::KvMain,         ClassId::KvIndexerRaw,  ClassId::KvIndexerPooled,
    ClassId::KvDraft,        ClassId::MtpWeights,     ClassId::Vision,        ClassId::GdnState,
    ClassId::Scratch,        ClassId::Staging,        ClassId::ExpertStaging, ClassId::CudaContext,
    ClassId::PinnedHost,     ClassId::PageCache,      ClassId::Process,       ClassId::Tokenizer,
};

// One tier a row, cycling vram / ram / nvme: the sums below are then fixed and checkable.
Tier tier_of(unsigned int i) {
    return (Tier) (unsigned char) (i % 3u);
}

std::string mib(unsigned long long bytes) {
    return std::to_string(bytes / kMib);
}

}  // namespace

int main() {
    std::printf("net_load_census_test\n");

    // 1. Twenty classes go in, twenty rows come out, and every add returns its entry.
    {
        Table t;
        bool all_added = true;
        for (unsigned int i = 0; i < kClassCount; ++i) {
            hyper::net_load::Class* c = t.add(kCensus[i], tier_of(i), (unsigned long long) (i + 1) * kMib, i % 2u == 0);
            all_added = all_added && c != nullptr;
            check(c != nullptr, "every census class is accepted");
            if (c != nullptr) check_eq((long long) c->id, (long long) kCensus[i], "the row carries the class it was added as");
        }
        check(all_added, "the census fills without a refused add");
        check_eq(t.n, (long long) kClassCount, "the census holds twenty rows");
    }

    // 2. One id, one row: re-adding any census class is refused and does not grow the table.
    {
        Table t;
        for (unsigned int i = 0; i < kClassCount; ++i) t.add(kCensus[i], tier_of(i), 1, false);
        check_eq(t.n, (long long) kClassCount, "the table is full before the repeat");
        hyper::net_load::Class* dup = t.add(ClassId::RoutedExpert, Tier::Vram, 42, true);
        check(dup == nullptr, "a repeated class is refused");
        check_eq(t.n, (long long) kClassCount, "a refused repeat leaves the row count at twenty");
    }

    // 3. The line names NETLOAD, counts the classes, and its tier sums are the rows' own sums.
    //    With each row (i + 1) MiB on tier i % 3, the tiers hold 70 / 77 / 63 MiB.
    {
        Table t;
        for (unsigned int i = 0; i < kClassCount; ++i)
            t.add(kCensus[i], tier_of(i), (unsigned long long) (i + 1) * kMib, false);

        check_eq((long long) t.bytes_of(Tier::Vram), (long long) (70ull * kMib), "vram rows sum to 70 MiB");
        check_eq((long long) t.bytes_of(Tier::Ram), (long long) (77ull * kMib), "ram rows sum to 77 MiB");
        check_eq((long long) t.bytes_of(Tier::Nvme), (long long) (63ull * kMib), "nvme rows sum to 63 MiB");
        check_eq((long long) (t.bytes_of(Tier::Vram) + t.bytes_of(Tier::Ram) + t.bytes_of(Tier::Nvme)),
                 (long long) (kClassCount * (kClassCount + 1) / 2) * (long long) kMib,
                 "the three tiers sum to every row added");

        const std::string line = Report().line(t);
        check_has(line, "NETLOAD", "the line names NETLOAD");
        check_has(line, "classes=20", "the line counts twenty classes");
        check_has(line, "vram=" + mib(t.bytes_of(Tier::Vram)) + "/0MiB", "the line's vram sum is the vram rows' sum");
        check_has(line, "ram=" + mib(t.bytes_of(Tier::Ram)) + "/0MiB", "the line's ram sum is the ram rows' sum");
        check_has(line, "nvme=" + mib(t.bytes_of(Tier::Nvme)) + "/0MiB", "the line's nvme sum is the nvme rows' sum");

        // The detail block repeats the totals over every row, and names samples of the classes.
        const std::string detail = Report().detail(t);
        check_has(detail, "classes 20", "the detail counts twenty classes");
        check_has(detail, "routed_expert", "the detail names a routed expert row");
        check_has(detail, "kv_indexer_pooled", "the detail names the pooled indexer row");
    }

    // 4. An honest zero still prints: the census keeps a row for a class with no bytes yet.
    {
        Table t;
        t.add(ClassId::Dense, Tier::Vram, 0, false);
        const std::string line = Report().line(t);
        check_has(line, "vram=0/0MiB", "a zero-byte class still prints its tier");
        check_has(line, "classes=1", "a zero-byte class still counts");

        const std::string detail = Report().detail(t);
        check_has(detail, "vram dense bytes=0 ", "a zero-byte class still prints its detail row");
    }

    return hyper::test::report("net_load_census_test");
}
