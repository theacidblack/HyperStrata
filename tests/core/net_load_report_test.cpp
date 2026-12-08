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
// and a PinnedHost 512 MiB in Ram with no cap on that tier.
Table sample() {
    Table t;
    t.entries[0] = make(ClassId::Dense, Tier::Vram, 1922, 1024, 8192);
    t.entries[0].stats.hits = 3;
    t.entries[0].in_use = true;
    t.entries[1] = make(ClassId::RoutedExpert, Tier::Ram, 1024, 512, 0);
    t.entries[1].stats.misses = 7;
    t.entries[1].reclaimable = true;
    t.entries[2] = make(ClassId::PinnedHost, Tier::Ram, 512, 0, 0);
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

bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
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
    // class_name() order.
    const std::string vram_tag = hyper::net_load::tier_name(Tier::Vram);
    const std::string ram_tag = hyper::net_load::tier_name(Tier::Ram);
    check(starts_with(ls[1], vram_tag + " "), "detail first class is the vram tier");
    check(starts_with(ls[2], ram_tag + " "), "detail second class is the ram tier");
    check(starts_with(ls[3], ram_tag + " "), "detail third class is the ram tier");

    const std::string a = hyper::net_load::class_name(ClassId::RoutedExpert);
    const std::string b = hyper::net_load::class_name(ClassId::PinnedHost);
    const bool routed_first = a < b;
    const std::string first_name = routed_first ? a : b;
    const std::string second_name = routed_first ? b : a;
    check(ls[2].find(first_name) != std::string::npos, "detail ram order: lower name first");
    check(ls[3].find(second_name) != std::string::npos, "detail ram order: higher name second");

    // A class line is exact field by field.
    check_text(ls[1],
               vram_tag + " " + hyper::net_load::class_name(ClassId::Dense) +
                   " bytes=1922 floor=1024 cap=8192 hits=3 misses=0 evictions=0 preloads=0"
                   " inuse=1 reclaim=0",
               "detail class line is exact");
}

void test_mib_floors() {
    const Report r;
    Table t;
    t.entries[0] = make(ClassId::Dense, Tier::Vram, 0, 0, 0);
    t.entries[0].bytes = kMib + kMib / 2;  // 1.5 MiB
    t.n = 1;
    const std::string text = r.detail(t);
    check_has(text, "bytes=1 floor=0", "bytes floor to MiB");
    check_has(r.line(t), "vram=1/0MiB", "line bytes floor to MiB");
}

void test_empty_table() {
    const Report r;
    const Table t;
    check_text(r.detail(t), "NETLOAD classes 0\nNETLOAD totals vram=0 ram=0 nvme=0 all=0",
               "empty detail is header plus totals");
    check_text(r.line(t), "NETLOAD vram=0/0MiB ram=0/0MiB nvme=0/0MiB classes=0 pinned=0MiB",
               "empty line");
}

}  // namespace

int main() {
    test_line_shape();
    test_detail_order();
    test_mib_floors();
    test_empty_table();
    return hyper::test::report("net_load_report_test");
}
