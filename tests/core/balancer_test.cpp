// tests/core/balancer_test.cpp - the per-tier balancer and the batch scratch loan.
//
// What must hold: a floor is a grant, a tier that cannot cover its floors is
// refused by name with its shortfall, the leftover goes to the higher priority,
// the margin holds a small move and lets a large one through, the card reserve
// clamps at 128 and 768, a RAM margin below 512 is refused, a loan that would
// starve the floor is refused, the batch defaults are the shipped sizes, and the
// report has one line a class whose totals are the sum of the shares.
// No card, no Engine, no model, no allocation beyond the report string.
#include "runtime/net_load/balancer.hpp"
#include "runtime/net_load/batch.hpp"

#include "../lib/check.hpp"

#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::net_load::Balancer;
using hyper::net_load::Batch;
using hyper::net_load::Demand;
using hyper::net_load::Reason;
using hyper::net_load::Share;
using hyper::net_load::Supply;
using hyper::net_load::Tier;
using hyper::net_load::card_reserve_mib;
using hyper::net_load::class_name;
using hyper::net_load::reason_name;

constexpr unsigned long long kMib = 1ull << 20;

unsigned long long mib(unsigned long long n) { return n * kMib; }

int count_lines(const std::string& text) {
    int lines = 1;
    for (char c : text)
        if (c == '\n') ++lines;
    return lines;
}

int count_newlines(const std::string& text) {
    int n = 0;
    for (char c : text)
        if (c == '\n') ++n;
    return n;
}

Demand demand(hyper::net_load::ClassId id, Tier tier, unsigned long long bytes_mib,
              unsigned long long floor_mib, unsigned long long cap_mib, int priority) {
    Demand d;
    d.id = id;
    d.tier = tier;
    d.bytes = mib(bytes_mib);
    d.floor = mib(floor_mib);
    d.cap = mib(cap_mib);
    d.priority = priority;
    return d;
}

Supply supply(unsigned long long vram_mib, unsigned long long ram_mib,
              unsigned long long nvme_mib) {
    Supply s;
    s.vram_total_mib = vram_mib;
    s.vram_free_mib = vram_mib;
    s.ram_total_mib = ram_mib;
    s.ram_free_mib = ram_mib;
    s.nvme_free_mib = nvme_mib;
    return s;
}

}  // namespace

int main() {
    // 1. Floors are grants.  On an 8 GiB card the dense floor is placed whole,
    // the KV floor beside it, and the routed set takes the rest above its floor.
    {
        Balancer b;
        check(b.set_supply(supply(8192, 32768, 0)), "floors: supply accepted");

        Demand d[3];
        d[0] = demand(hyper::net_load::ClassId::Dense, Tier::Vram, 2775, 2775, 0, 5);
        d[1] = demand(hyper::net_load::ClassId::RoutedExpert, Tier::Vram, 19743, 512, 0, 3);
        d[2] = demand(hyper::net_load::ClassId::KvMain, Tier::Vram, 2048, 128, 0, 4);
        check(b.set_demands(d, 3), "floors: demands accepted");
        check(b.compute(), "floors: the tier covers every floor");

        check(b.share_of(hyper::net_load::ClassId::Dense).share >= mib(2775),
              "floors: dense never drops below its floor");
        check(b.share_of(hyper::net_load::ClassId::RoutedExpert).share >= mib(512),
              "floors: routed never drops below its floor");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::Dense).share),
                 static_cast<long long>(mib(2775)),
                 "floors: a floor-only class gets exactly its floor");
        check(std::string(reason_name(b.share_of(hyper::net_load::ClassId::Dense).reason)) ==
                  "floor",
              "floors: a floor grant records Floor");
        check(std::string(reason_name(b.share_of(hyper::net_load::ClassId::RoutedExpert).reason)) ==
                  "priority",
              "floors: a class above its floor records Priority");
        check_eq(b.shortfall_mib(Tier::Vram), 0, "floors: no shortfall");
    }

    // 2. A tier that cannot cover its floors refuses every class in it by name
    // and records the shortfall.  3 GiB of RAM less the 1 GiB margin is 2048 MiB;
    // two 1500 MiB floors need 3000.
    {
        Balancer b;
        check(b.set_supply(supply(0, 3072, 0)), "shortfall: supply accepted");
        Demand d[2];
        d[0] = demand(hyper::net_load::ClassId::PageCache, Tier::Ram, 1500, 1500, 0, 1);
        d[1] = demand(hyper::net_load::ClassId::PinnedHost, Tier::Ram, 1500, 1500, 0, 1);
        check(b.set_demands(d, 2), "shortfall: demands accepted");
        check(!b.compute(), "shortfall: compute reports the refusal");

        check_has(std::string(b.reason()), "floor shortfall", "shortfall: reason names the shortfall");
        check_has(std::string(b.reason()), "ram", "shortfall: reason names the tier");
        check_eq(static_cast<long long>(b.shortfall_mib(Tier::Ram)), 3000 - 2048,
                 "shortfall: the shortfall is floors less usable");
        check(b.share_of(hyper::net_load::ClassId::PageCache).refused,
              "shortfall: the first class is refused");
        check(b.share_of(hyper::net_load::ClassId::PinnedHost).refused,
              "shortfall: the second class is refused");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::PageCache).share), 0,
                 "shortfall: a refused class gets nothing");
    }

    // 3. Water-filling: the bytes above the floors go by priority.  Two classes
    // with the same demand and no floor split 4:1 for priorities 4 and 1.
    {
        Balancer b;
        check(b.set_supply(supply(8192, 8192, 0)), "fill: supply accepted");
        Demand d[2];
        d[0] = demand(hyper::net_load::ClassId::Dense, Tier::Vram, 100000, 0, 0, 1);
        d[1] = demand(hyper::net_load::ClassId::RoutedExpert, Tier::Vram, 100000, 0, 0, 4);
        check(b.set_demands(d, 2), "fill: demands accepted");
        check(b.compute(), "fill: compute succeeds");

        const Share low = b.share_of(hyper::net_load::ClassId::Dense);
        const Share high = b.share_of(hyper::net_load::ClassId::RoutedExpert);
        check(high.share > low.share, "fill: the higher priority gets more");
        check(low.share * 3ull < high.share, "fill: the split is close to the weight ratio");
        check(high.share + low.share <= mib(b.usable_mib(Tier::Vram)),
              "fill: the shares stay inside the tier");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::Dense).reason),
                 static_cast<long long>(Reason::Priority), "fill: the reason is Priority");
    }

    // 4. Hysteresis: a 5 percent move inside the 10 percent band is held, a 100
    // percent move is allowed.  The band is per class id, so the demand can be
    // edited between computes without losing the anchor.
    {
        Balancer b;
        b.set_margins(10, 10);
        check(b.set_supply(supply(8192, 8192, 0)), "margin: supply accepted");
        Demand d = demand(hyper::net_load::ClassId::Dense, Tier::Vram, 4000, 0, 0, 1);
        check(b.set_demands(&d, 1), "margin: first demand accepted");
        check(b.compute(), "margin: first compute");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::Dense).share),
                 static_cast<long long>(mib(4000)), "margin: the first share is the raw one");

        d.bytes = mib(4200);
        check(b.set_demands(&d, 1), "margin: small demand accepted");
        check(b.compute(), "margin: small move compute");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::Dense).share),
                 static_cast<long long>(mib(4000)), "margin: a 5 percent move is held");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::Dense).reason),
                 static_cast<long long>(Reason::Margin), "margin: the held share records Margin");

        d.bytes = mib(8000);
        check(b.set_demands(&d, 1), "margin: large demand accepted");
        check(b.compute(), "margin: large move compute");
        check_eq(static_cast<long long>(b.share_of(hyper::net_load::ClassId::Dense).share),
                 static_cast<long long>(mib(8000)), "margin: a 100 percent move is allowed");
    }

    // 5. The card reserve clamps at 128 and 768 MiB, and an explicit value wins
    // the card-size rule.
    {
        check_eq(card_reserve_mib(1024), 128, "reserve: a small card keeps 128");
        check_eq(card_reserve_mib(8192), 128, "reserve: an 8 GiB card keeps 128");
        check_eq(card_reserve_mib(24576), 384, "reserve: a 24 GiB card keeps 384");
        check_eq(card_reserve_mib(65536), 768, "reserve: a large card clamps at 768");
        check_eq(card_reserve_mib(0), 128, "reserve: an unknown card keeps 128");

        Balancer b;
        b.set_vram_reserve_mib(300);
        check_eq(b.vram_reserve_mib(), 300, "reserve: an explicit value wins");
        b.set_vram_reserve_mib(-1);
        check(b.set_supply(supply(8192, 8192, 0)), "reserve: supply accepted");
        check_eq(b.vram_reserve_mib(), 128, "reserve: auto follows the card size");
    }

    // 6. The RAM margin is 1024 MiB by default, and below 512 MiB is refused by
    // name and does not take effect.
    {
        Balancer b;
        check_eq(static_cast<long long>(b.margin_mib()), 1024, "margin: default is 1024 MiB");
        check(!b.set_margin_mib(256), "margin: 256 MiB is refused");
        check_has(std::string(b.reason()), "512", "margin: the refusal names the 512 floor");
        check_eq(static_cast<long long>(b.margin_mib()), 1024,
                 "margin: a refused value does not take effect");
        check(b.set_margin_mib(512), "margin: 512 MiB is accepted");
        check_eq(static_cast<long long>(b.margin_mib()), 512, "margin: 512 MiB takes effect");
    }

    // 7. A loan that would starve the floor is refused by name; a return frees it.
    {
        Batch batch(mib(1024), mib(512));  // 512 MiB of room above the floor
        check(batch.loan(mib(400)), "loan: 400 MiB is inside");
        check_eq(static_cast<long long>(batch.loaned_bytes()), static_cast<long long>(mib(400)),
                 "loan: 400 MiB is out");
        check(!batch.loan(mib(200)), "loan: a loan into the floor is refused");
        check_has(std::string(batch.reason()), "floor", "loan: the refusal names the floor");
        check_eq(static_cast<long long>(batch.loaned_bytes()), static_cast<long long>(mib(400)),
                 "loan: a refused loan takes nothing");
        check_eq(static_cast<long long>(batch.give_back(mib(400))),
                 static_cast<long long>(mib(400)), "loan: the read takes it back");
        check(batch.loan(mib(512)), "loan: the whole room is loanable once returned");
    }

    // 8. The batch defaults are the shipped sizes, the scratch model scales with
    // the rows, and a bad pair is refused.
    {
        Batch batch;
        check_eq(batch.prompt_batch(), 1024, "batch: prompt default is 1024");
        check_eq(batch.decode_batch(), 128, "batch: decode default is 128");
        check_eq(static_cast<long long>(Batch::prompt_scratch_bytes(1024)),
                 static_cast<long long>(1024ull * Batch::kPromptRowBytes),
                 "batch: prompt scratch is rows times the row size");
        check_eq(static_cast<long long>(Batch::decode_scratch_bytes(128)),
                 static_cast<long long>(128ull * Batch::kDecodeRowBytes),
                 "batch: decode scratch is rows times the row size");
        check_eq(static_cast<long long>(batch.scratch_bytes()),
                 static_cast<long long>(Batch::prompt_scratch_bytes(1024)),
                 "batch: the reservation is the larger of the two");
        check(!batch.set_batches(0, 128), "batch: a zero prompt batch is refused");
        check(!batch.set_batches(64, 128), "batch: decode above prompt is refused");
    }

    // 9. The report is one line a class plus one totals line, and the totals are
    // the sum of the demands and the shares.
    {
        Balancer b;
        check(b.set_supply(supply(8192, 8192, 0)), "report: supply accepted");
        Demand d[3];
        d[0] = demand(hyper::net_load::ClassId::Dense, Tier::Vram, 2000, 1000, 0, 2);
        d[1] = demand(hyper::net_load::ClassId::RoutedExpert, Tier::Vram, 1000, 500, 0, 4);
        d[2] = demand(hyper::net_load::ClassId::KvMain, Tier::Vram, 200, 200, 0, 1);
        check(b.set_demands(d, 3), "report: demands accepted");
        check(b.compute(), "report: compute succeeds");

        const std::string text = b.report();
        check_eq(count_newlines(text), 3, "report: one newline a class line boundary");
        check_eq(count_lines(text), 4, "report: one line a class plus the totals line");
        check_has(text, class_name(hyper::net_load::ClassId::Dense), "report: names dense");
        check_has(text, class_name(hyper::net_load::ClassId::RoutedExpert),
                  "report: names the routed set");
        check_has(text, "totals", "report: ends with a totals line");

        const std::string expected =
            "totals bytes=" + std::to_string(3200) + "MiB share=" + std::to_string(3200) + "MiB";
        check_has(text, expected, "report: totals equal the sum of bytes and shares");
    }

    return hyper::test::report("balancer_test");
}
