// tests/core/net_load_report_test.cpp - the net-load report's text contract.
//
// The report is what the log and the lab's status strip show, so its shape is a
// promise, not a detail: the field order and the units in line(), the sort order
// and the totals in detail(), MiB floored, and a fixed two-line answer for an
// empty table.  Nothing here needs a card, an Engine or a model.
#include "runtime/net_load/report.hpp"
#include "runtime/net_load/classes.hpp"

#include "../lib/check.hpp"

#include <string>
#include <vector>

namespace {
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;
using hyper::net_load::Class;
using hyper::net_load::ClassId;
using hyper::net_load::Report;
using hyper::net_load::Table;
using hyper::net_load::Tier;

constexpr unsigned long long kMib = 1ull << 20;

Class make(ClassId id, Tier tier, unsigned long long mib, unsigned long long floor_mib,
           unsigned long long cap_mib) {
    Class c;
    c.id = id;
    c.tier = tier;
    c.bytes = mib * kMib;
    c.floor = floor_mib * kMib;
    c.cap = cap_mib * kMib;
    c.reclaimable = false;
    c.in_use = false;
    return c;
}

// A Dense 1922 MiB in Vram with an 8192 MiB cap, a RoutedExpert 1024 MiB in Ram,
// and a PinnedHost 512 MiB in Ram with no cap on that tier.  Dense and RoutedExpert
// carry counters so the detail line and counters() have something to sum.
Table sample() {
    Table t;
    t.entries[0] = make(ClassId::Dense, Tier::Vram, 1922, 1024, 8192);
    t.entries[0].stats.hits = 3;
    t.entries[0].stats.copy_ms = 4.5;
    t.entries[0].stats.saved_ms = 12.0;
    t.entries[0].pinned_bytes = 8 * kMib;
    t.entries[0].in_use = true;
    t.entries[1] = make(ClassId::RoutedExpert, Tier::Ram, 1024, 512, 0);
    t.entries[1].stats.misses = 7;
    t.entries[1].pinned_bytes = 2 * kMib;
    t.entries[1].reclaimable = true;
    t.entries[2] = make(ClassId::PinnedHost, Tier::Ram, 512, 0, 0);
    t.entries[2].pinned_bytes = 512 * kMib;
    t.n = 3;
    return t;
}

std::vector<std::string> lines(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : text) {
        if (ch == '\n') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    out.push_back(cur);
    return out;
}

// The whole line is pinned, not just the fields the task names: a reordering, a
// changed unit or a stray separator has to fail here.
void test_line_shape() {
    const Report r;
    const Table t = sample();
    const std::string line = r.line(t);
    check_has(line, "vram=1922/", "line carries vram bytes");
    check_has(line, "ram=", "line carries ram");
    check_has(line, "classes=3", "line carries the class count");
    check_has(line, "pinned=512MiB", "line carries the pinned bytes");
    check_text(line,
               "NETLOAD vram=1922/8192MiB ram=1536/0MiB nvme=0/0MiB classes=3 pinned=512MiB",
               "line is exact");
    check(line.find('\n') == std::string::npos, "line has no embedded newline");
}

void test_detail_order() {
    const Report r;
    const Table t = sample();
    const std::string text = r.detail(t);
    const std::vector<std::string> ls = lines(text);

    // header, one line a class, totals
    check_text(ls.empty() ? std::string() : ls[0], "NETLOAD classes 3", "detail header");
    check_text(ls.size() >= 5 ? ls[ls.size() - 1] : std::string(),
               "NETLOAD totals vram=1922 ram=1536 nvme=0 all=3458", "detail totals");
    check_eq(static_cast<long long>(ls.size()), 5, "detail line count");

    // The Vram class prints before both Ram classes; the two Ram classes print in
    // class_name() order.  The tier is the second field on each detail line.
    const std::string vram_tag = hyper::net_load::tier_name(Tier::Vram);
    const std::string ram_tag = hyper::net_load::tier_name(Tier::Ram);
    check(ls[1].find(std::string(" ") + vram_tag + " ") != std::string::npos,
          "detail first class is the vram tier");
    check(ls[2].find(std::string(" ") + ram_tag + " ") != std::string::npos,
          "detail second class is the ram tier");
    check(ls[3].find(std::string(" ") + ram_tag + " ") != std::string::npos,
          "detail third class is the ram tier");

    const std::string a = hyper::net_load::class_name(ClassId::RoutedExpert);
    const std::string b = hyper::net_load::class_name(ClassId::PinnedHost);
    const bool routed_first = a < b;
    const std::string first_name = routed_first ? a : b;
    const std::string second_name = routed_first ? b : a;
    check(ls[2].find(first_name) != std::string::npos, "detail ram order: lower name first");
    check(ls[3].find(second_name) != std::string::npos, "detail ram order: higher name second");

    // A class line is exact field by field: name tier used/total MiB then the
    // counters, whole milliseconds and floored MiB.
    check_text(ls[1],
               hyper::net_load::class_name(ClassId::Dense) + " " + vram_tag +
                   " 1922/8192MiB hits=3 misses=0 copy_ms=4 saved_ms=12 pinned=8MiB",
               "detail class line is exact");
}

// Every field the task names is present on a class with nonzero counters.
void test_detail_counters_fields() {
    const Report r;
    const Table t = sample();
    const std::vector<std::string> ls = lines(r.detail(t));
    const std::string& dense = ls[1];
    check_has(dense, "dense", "detail field: name");
    check_has(dense, "vram", "detail field: tier");
    check_has(dense, "1922/8192MiB", "detail field: used/total");
    check_has(dense, "hits=3", "detail field: hits");
    check_has(dense, "misses=0", "detail field: misses");
    check_has(dense, "copy_ms=4", "detail field: copy_ms");
    check_has(dense, "saved_ms=12", "detail field: saved_ms");
    check_has(dense, "pinned=8MiB", "detail field: pinned");
}

// counters() is the sum over the rows and nothing else; the totals line and
// line() keep their existing text.
void test_counters_sums() {
    const Report r;
    const Table t = sample();
    // hits 3+0+0, misses 0+7+0, copy 4.5+0+0, saved 12+0+0, pinned 8+2+512 MiB.
    check_text(r.counters(t),
               "NETLOAD counters hits=3 misses=7 copy_ms=4 saved_ms=12 pinned=522MiB",
               "counters is the per-class sum");
    check_text(r.line(t),
               "NETLOAD vram=1922/8192MiB ram=1536/0MiB nvme=0/0MiB classes=3 pinned=512MiB",
               "line is unchanged by counters");
}

void test_mib_floors() {
    const Report r;
    Table t;
    t.entries[0] = make(ClassId::Dense, Tier::Vram, 0, 0, 0);
    t.entries[0].bytes = kMib + kMib / 2;  // 1.5 MiB
    t.n = 1;
    const std::string text = r.detail(t);
    check_has(text, "dense vram 1/0MiB", "bytes floor to MiB");
    check_has(r.line(t), "vram=1/0MiB", "line bytes floor to MiB");
}

void test_empty_table() {
    const Report r;
    const Table t;
    check_text(r.detail(t), "NETLOAD classes 0\nNETLOAD totals vram=0 ram=0 nvme=0 all=0",
               "empty detail is header plus totals");
    check_text(r.line(t), "NETLOAD vram=0/0MiB ram=0/0MiB nvme=0/0MiB classes=0 pinned=0MiB",
               "empty line");
    check_text(r.counters(t),
               "NETLOAD counters hits=0 misses=0 copy_ms=0 saved_ms=0 pinned=0MiB",
               "empty counters");
}

}  // namespace

int main() {
    test_line_shape();
    test_detail_order();
    test_detail_counters_fields();
    test_counters_sums();
    test_mib_floors();
    test_empty_table();
    return hyper::test::report("net_load_report_test");
}
