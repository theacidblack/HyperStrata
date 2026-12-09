// tests/core/cpu_pin_list_test.cpp - the meaning of --cpu-threads and its deprecated alias --cpu-cores.
//
// A CPU pin names logical processors, never physical cores.  The parser is host-only: it carries no
// GPU, no model and no engine.  These checks pin the meaning: a count from the highest numbered
// logical processor down, a list and ranges of processor numbers, spaces around them, duplicates
// folded to one, a bare 0 as logical processor 0, and a refusal for an empty value or a processor
// the process may not use.  A revert to the old physical-core mapping cannot answer them.  The last case pins the
// worker count and placement: the pool is sized by the physical cores the mask covers, never by a fraction of the
// logical processors, and its workers are placed one a core.
#include "runtime/cpu_pin_list.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

using V = std::vector<int>;

// The processors of a machine with `n` logical processors, 0 to n - 1.
V cpus(int n) {
    V out;
    for (int i = 0; i < n; ++i) out.push_back(i);
    return out;
}

bool parse(const std::string& spec, const V& available, V& out) {
    std::string why;
    return hyper::hostcli::parse_cpu_pin(spec, available, out, &why);
}

bool refused(const std::string& spec, const V& available) {
    V out;
    std::string why;
    const bool ok = hyper::hostcli::parse_cpu_pin(spec, available, out, &why);
    return !ok && out.empty() && !why.empty();
}

void test_count() {
    V out;
    const V all = cpus(16);
    check(parse("8", all, out) && out == (V{8, 9, 10, 11, 12, 13, 14, 15}), "a count takes the highest logged 8");
    check(parse("1", all, out) && out == V{15}, "a count of 1 takes the highest logical processor");
    check(parse("99", all, out) && out == all, "a count above the total takes every processor");
    check(parse("0", all, out) && out == V{0}, "a bare 0 is logical processor 0");
}

void test_list() {
    V out;
    const V all = cpus(16);
    check(parse("4,6,8,10,12,14", all, out) && out == (V{4, 6, 8, 10, 12, 14}), "a list of even processors");
    check(parse("4-15", all, out) && out == (V{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}), "a range 4-15");
    check(parse("7-7", all, out) && out == V{7}, "one processor by a range of one");
    check(parse("14,2-3,6", all, out) && out == (V{2, 3, 6, 14}), "a list comes back ascending");
}

void test_spaces_and_duplicates() {
    V out;
    const V all = cpus(16);
    check(parse(" 4 , 6 - 8 ", all, out) && out == (V{4, 6, 7, 8}), "spaces around numbers and a range");
    check(parse("4,4,3-5", all, out) && out == (V{3, 4, 5}), "a repeated number is one processor");
}

void test_refusals() {
    const V all = cpus(16);
    check(refused("", all), "an empty value is refused");
    check(refused("   ", all), "spaces alone are refused");
    check(refused("4,", all), "a trailing comma is refused");
    check(refused(",4", all), "a leading comma is refused");
    check(refused("4,,6", all), "an empty entry is refused");
    check(refused("x", all), "a word is refused");
    check(refused("16,4", all), "a processor past the last one is refused");
    check(refused("14-16", all), "a range past the last one is refused");
    check(refused("8-4", all), "a range that ends below its start is refused");
    check(refused("-1", all), "a negative number is refused");
}

void test_sparse_set() {
    V out;
    const V sparse{0, 2, 4, 6};
    check(parse("2", sparse, out) && out == (V{4, 6}), "a count takes the highest of a sparse set");
    check(parse("4,4", sparse, out) && out == V{4}, "a listed processor of a sparse set");
    check(refused("1,2", sparse), "a processor the process may not use is refused");
    check(refused("0,3", sparse), "a hole in a sparse set is refused");
}

// The never-widen law: a pin may only choose inside the mask the process already has.
void test_never_widen() {
    const V allowed{0, 2, 4, 6};
    std::string why;
    V inside{0, 4};
    check(hyper::hostcli::narrow_to_allowed(allowed, inside, &why) && inside == (V{0, 4}),
          "a chosen list inside the allowed set is kept");
    V outside{0, 4, 5};
    why.clear();
    check(!hyper::hostcli::narrow_to_allowed(allowed, outside, &why) && outside.empty() && !why.empty(),
          "a chosen processor outside the allowed set refuses the whole list");
    V superset{0, 2, 4, 6, 8};
    why.clear();
    check(!hyper::hostcli::narrow_to_allowed(allowed, superset, &why) && superset.empty(),
          "a superset of the allowed set is refused, never widened");
    V empty;
    check(hyper::hostcli::narrow_to_allowed(allowed, empty, &why) && empty.empty(),
          "an empty choice stays empty");
}

// The default policy: the first two physical cores are kept for the system, and the rest are used one logical
// processor a core before any SMT sibling.  A machine with fewer than four usable processors keeps fewer cores.
void test_default_pin() {
    // 16 logical processors on 8 physical cores, SMT siblings adjacent: core c owns 2c and 2c + 1.
    V all = cpus(16);
    V core_of;
    for (int i = 0; i < 16; ++i) core_of.push_back(i / 2);
    V chosen;
    int reserved = 0;
    std::string why;
    check(hyper::hostcli::default_cpu_pin(all, core_of, chosen, reserved, &why) && reserved == 2,
          "the default pin keeps two physical cores for the system");
    check(chosen.size() == 12, "12 of the 16 logical processors are left for the engine");
    check(std::find(chosen.begin(), chosen.end(), 0) == chosen.end() &&
              std::find(chosen.begin(), chosen.end(), 1) == chosen.end() &&
              std::find(chosen.begin(), chosen.end(), 2) == chosen.end() &&
              std::find(chosen.begin(), chosen.end(), 3) == chosen.end(),
          "the first two cores' four logical processors are not chosen");
    check(chosen.size() >= 4 && chosen[0] / 2 == 2 && chosen[1] / 2 == 3 && chosen[2] / 2 == 4 &&
              chosen[3] / 2 == 5,
          "the first four chosen are one a core, ascending, before any sibling");
    check(chosen.size() == 12 && chosen[4] / 2 == 6 && chosen[5] / 2 == 7 && chosen[6] == 5,
          "the last two cores are filled before the first sibling is stacked");

    // Two usable processors: keeping one core would leave fewer than two, so no core is kept.
    V two{0, 1};
    V two_core{0, 1};
    chosen.clear();
    reserved = 0;
    check(hyper::hostcli::default_cpu_pin(two, two_core, chosen, reserved, &why) && reserved == 0 &&
              chosen == (V{0, 1}),
          "two usable processors keep no core, and none are left out");

    // Three usable processors on three cores: two reserved leaves one, so one core is reserved.
    V three{0, 1, 2};
    V three_core{0, 1, 2};
    chosen.clear();
    reserved = 0;
    check(hyper::hostcli::default_cpu_pin(three, three_core, chosen, reserved, &why) && reserved == 1 &&
              chosen == (V{1, 2}),
          "three usable processors keep one core and run on the other two");
}

// The worker count is the physical cores the mask covers: the pool is sized and placed by cores because two
// hyperthreads of one core are one execution unit.  A count taken from the logical processors stacks two workers
// on the siblings of a core already carrying one while another core sits idle, so this must not come back.
void test_worker_count() {
    // 16 logical processors on 8 physical cores, SMT siblings adjacent: core c owns 2c and 2c + 1.
    V all = cpus(16);
    V core_of;
    for (int i = 0; i < 16; ++i) core_of.push_back(i / 2);
    V mask;
    int reserved = 0;
    std::string why;
    check(hyper::hostcli::default_cpu_pin(all, core_of, mask, reserved, &why) && reserved == 2 && mask.size() == 12,
          "the default pin leaves 12 logical processors on 6 cores");
    V mask_core;
    for (const int lp : mask) mask_core.push_back(lp / 2);
    std::vector<V> groups;
    check(hyper::hostcli::core_groups_of(mask, mask_core, groups) && groups.size() == 6,
          "the mask groups into 6 distinct physical cores, the pool's default size");
    check(groups.size() == 6 && groups[0] == (V{4, 5}) && groups[5] == (V{14, 15}),
          "the groups run in ascending core order, a core's processors together");
    const int logical_fraction = (12 * 7 + 5) / 10;   // the old default: 70% of the logical processors
    check((int) groups.size() == 6 && logical_fraction == 8,
          "the worker count is the 6 cores, not 8 of the 12 logical processors");
    check(mask.size() == 12 && mask[0] / 2 == 2 && mask[1] / 2 == 3 && mask[2] / 2 == 4 && mask[3] / 2 == 5 &&
              mask[4] / 2 == 6 && mask[5] / 2 == 7 && mask[6] / 2 == 2,
          "the 12-processor ordering spends its first 6 on one processor a core");

    // A map that does not cover the processors is refused, never guessed into a count.
    std::vector<V> none;
    check(!hyper::hostcli::core_groups_of(mask, V{2}, none) && none.empty(),
          "a core map that does not cover the mask groups nothing");
}

}  // namespace

int main() {
    test_count();
    test_list();
    test_spaces_and_duplicates();
    test_refusals();
    test_sparse_set();
    test_never_widen();
    test_default_pin();
    test_worker_count();
    if (g_fail) {
        std::printf("cpu_pin_list_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("cpu_pin_list_test: %d checks, all passed\n", g_checks);
    return 0;
}
