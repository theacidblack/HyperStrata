// tests/engines/qwen4/model/qwen4_moe_group_test.cpp - a prompt call's routed experts must make one group each.
//
// The engine builds a prompt call's MoE launch plan in experts/moe_group.hpp: the cached experts by tile
// class, then the set copied ahead, then the rest, and it lays each group's rows back to back.  This test
// holds the rules a wrong plan would break: an expert's rows are its count, an expert with rows is in
// exactly one group, a class never holds an expert wider than its threshold, and the sum of the groups is
// the chunk's places.  It also holds the staged tile classes' default: the cached path's classes only when
// the card's MMQ splits a row's sums exactly, one class otherwise.  Host only, no card.
#include "experts/moe_group.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// A fixed LCG keeps the test deterministic without <random>'s engine differing between machines.
uint32_t next_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// HYPER_QWEN4_GROUP_TILE, set the way the suite's other host tests set a flag.  nullptr unsets it.
void set_env(const char* value) {
#ifdef _WIN32
    _putenv_s("HYPER_QWEN4_GROUP_TILE", value ? value : "");
#else
    if (value) setenv("HYPER_QWEN4_GROUP_TILE", value, 1);
    else unsetenv("HYPER_QWEN4_GROUP_TILE");
#endif
}

// One prompt call's routing: 1,024 tokens pick 8 of 256 experts each, so rr = 8,192 places.
constexpr int kNExpert = 256, kNUsed = 8, kN = 1024, kRr = kN * kNUsed;

// One plan, plus the arrays its groups read: a place count per expert, the cache slots (null for a staged
// expert), and the ahead set of a call.
struct Fixture {
    std::vector<int32_t> count;
    std::vector<uint8_t*> slot;
    std::vector<int32_t> chan;   // cached experts in slot order
    std::vector<int32_t> ahead;  // the experts copied ahead
    std::vector<uint8_t> sent;   // ahead's mark, as Engine::moe_rows sets it
    std::vector<uint8_t> on_cpu;
    std::vector<int32_t> group;
    std::vector<int32_t> bounds;
    std::vector<int32_t> first;
    int n_cached = 0;
};

// The routing, a deterministic 8,192 places over 256 experts, then a cache of every kCachedEvery-th expert
// (about the 8.5 percent slot share this model keeps) in slot order, and the ahead set from `ahead_cap`.
Fixture make_fixture(uint32_t seed, int cached_every, int ahead_cap) {
    Fixture f;
    f.count.assign(kNExpert, 0);
    for (int i = 0; i < kRr; ++i) ++f.count[(size_t) (next_u32(seed) % (uint32_t) kNExpert)];
    f.slot.assign(kNExpert, nullptr);
    f.sent.assign(kNExpert, 0);
    f.on_cpu.assign(kNExpert, 0);
    for (int e = 0; e < kNExpert; e += cached_every) f.slot[(size_t) e] = (uint8_t*) (uintptr_t) (1 + e);
    // a slot holds one pointer; the value only orders chan, as a real slot address would
    for (int e = 0; e < kNExpert; ++e)
        if (f.slot[(size_t) e]) f.chan.push_back(e);
    for (int e = 0; e < kNExpert && (int) f.ahead.size() < (ahead_cap < 0 ? kNExpert : ahead_cap); ++e)
        if (!f.slot[(size_t) e]) f.ahead.push_back(e);
    for (const int32_t e : f.ahead) f.sent[(size_t) e] = 1;
    f.bounds.assign((size_t) kNExpert + 1, 0);
    f.first.assign(kNExpert, -1);
    return f;
}

void run_plan(Fixture& f) {
    hyper::qwen4::build_groups(f.group, f.n_cached, kNExpert, f.count.data(), f.chan.data(), (int) f.chan.size(),
                               f.ahead.data(), (int) f.ahead.size(), f.sent.data(), f.on_cpu.data(), f.slot.data());
    const int n_group = (int) f.group.size();
    f.bounds.assign((size_t) n_group + 1, 0);
    int at = hyper::qwen4::assign_group_rows(f.group.data(), 0, f.n_cached, f.count.data(), f.bounds.data(),
                                             f.first.data(), 0);
    f.bounds[(size_t) f.n_cached] = at;
    at = hyper::qwen4::assign_group_rows(f.group.data(), f.n_cached, n_group, f.count.data(), f.bounds.data(),
                                         f.first.data(), at);
    f.bounds[(size_t) n_group] = at;
}

// The laws every plan must keep, whatever the routing.
void plan_holds(const Fixture& f, const std::string& what) {
    const int n_group = (int) f.group.size();
    std::vector<int> seen((size_t) kNExpert, 0);
    bool once = true;
    for (const int32_t e : f.group) {
        once = once && e >= 0 && e < kNExpert && seen[(size_t) e] == 0;
        if (e >= 0 && e < kNExpert) ++seen[(size_t) e];
    }
    check(once, what + ": no expert appears in two groups");
    bool routed = true;
    for (int e = 0; e < kNExpert; ++e)
        if (f.count[(size_t) e] > 0) routed = routed && seen[(size_t) e] == 1;
    check(routed, what + ": each expert with rows is in exactly one group");
    // A group's row range is its expert's count, back to back.
    bool ranges = true;
    for (int g = 0; g < n_group; ++g) {
        ranges = ranges && f.bounds[(size_t) g + 1] - f.bounds[(size_t) g] == f.count[(size_t) f.group[(size_t) g]];
        if (f.count[(size_t) f.group[(size_t) g]] > 0)
            ranges = ranges && f.first[(size_t) f.group[(size_t) g]] == f.bounds[(size_t) g];
    }
    check(ranges, what + ": a group's rows are its expert's count, laid back to back");
    int sum = 0;
    for (int g = 0; g < n_group; ++g) sum += f.bounds[(size_t) g + 1] - f.bounds[(size_t) g];
    check(sum == kRr, what + ": the groups' rows sum to the chunk's places");
    // The cached experts come first, class after class, and a class's in slot order.
    bool classes = true, order = true;
    int last_c = -1, last_chan = -1;
    for (int g = 0; g < f.n_cached; ++g) {
        const int e = f.group[(size_t) g];
        const int c = hyper::qwen4::group_class(f.count[(size_t) e]);
        classes = classes && c >= last_c;
        if (c < hyper::qwen4::kGroupClasses - 1)
            classes = classes && f.count[(size_t) e] <= hyper::qwen4::kGroupTile[c];
        const int j = (int) (std::find(f.chan.begin(), f.chan.end(), e) - f.chan.begin());
        if (c != last_c || last_c < 0) {
            order = order && c > last_c;   // a rebound to a lower class is a wrong plan
            last_chan = -1;
            last_c = c;
        }
        order = order && j > last_chan;
        last_chan = j;
    }
    check(classes, what + ": a cached group's class holds no expert wider than its threshold");
    check(order, what + ": a cached class's groups follow the slot order");
    // Each cached group's expert has a slot; each group after n_cached has none.
    bool split = true;
    for (int g = 0; g < n_group; ++g) {
        const bool cached = f.slot[(size_t) f.group[(size_t) g]] != nullptr;
        split = split && (g < f.n_cached ? cached : !cached);
    }
    check(split, what + ": the first n_cached groups are the cached experts and no later one is");
}

std::string read_source(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    std::printf("qwen4_moe_group_test\n");

    // The ladder is read once; start from the unset default whatever the runner had, then try other values below.
    set_env(nullptr);
    hyper::qwen4::ladder_reset();

    // The class rule itself: a row count's class and a staged threshold list's class.
    check(hyper::qwen4::group_class(0) == 0 && hyper::qwen4::group_class(32) == 0 &&
              hyper::qwen4::group_class(33) == 1 && hyper::qwen4::group_class(128) == 1 &&
              hyper::qwen4::group_class(129) == hyper::qwen4::kGroupClasses - 1,
          "class: a row count falls in the class its threshold names");
    const int thr[] = {8, 16};
    check(hyper::qwen4::staged_class(thr, 2, 8) == 0 && hyper::qwen4::staged_class(thr, 2, 9) == 1 &&
              hyper::qwen4::staged_class(thr, 2, 16) == 1 && hyper::qwen4::staged_class(thr, 2, 17) == 2 &&
              hyper::qwen4::staged_class(thr, 0, 99) == 0,
          "class: a staged expert falls in the class its threshold list names");

    // The default: one class (the arm off) unless the card splits a row's sums exactly, then the cached classes.
    check(hyper::qwen4::staged_tiles_default(false).empty(), "default: a stream-k card keeps one staged class");
    const std::vector<int> def = hyper::qwen4::staged_tiles_default(true);
    check(def.size() + 1 == (size_t) hyper::qwen4::kGroupClasses && def.front() == hyper::qwen4::kGroupTile[0],
          "default: a split-exact card takes the cached experts' classes");

    // One chunk, the whole ahead set staged (the read's widened buffer holds a layer's experts).
    uint32_t seed = 0x9e3779b9u;
    Fixture all = make_fixture(seed, 11, -1);
    run_plan(all);
    plan_holds(all, "whole ahead set");
    // rows per group, groups per chunk: one group an expert, the chunk's places over its routed experts
    int routed = 0;
    for (const int32_t c : all.count) routed += c > 0 ? 1 : 0;
    check((int) all.group.size() == all.n_cached + (int) all.ahead.size() && all.n_cached <= routed,
          "plan: one group an expert, the ahead set after the cached experts");

    // The ahead set cut short: the experts past it go to the tail, still once.
    uint32_t seed2 = 0x5bd1e995u;
    Fixture cut = make_fixture(seed2, 11, 40);
    run_plan(cut);
    plan_holds(cut, "ahead set cut short");

    // An expert on the CPU is not in the card's groups; its places are its own.
    uint32_t seed3 = 0x2545f491u;
    Fixture cpu = make_fixture(seed3, 11, -1);
    for (int e = 0; e < kNExpert; e += 7)
        if (!cpu.slot[(size_t) e]) cpu.on_cpu[(size_t) e] = 1;
    run_plan(cpu);
    bool no_cpu = true;
    for (const int32_t e : cpu.group) no_cpu = no_cpu && !cpu.on_cpu[(size_t) e];
    check(no_cpu, "plan: an expert the CPU serves is not in a card group");

    // Source half: the engine plans through this header, and the staged default is the split-exact gate.
    // The engine split (2026-12-09): the plan is built in runtime/engine/experts/rows.cpp and the staged
    // class default is set in runtime/engine/load/alloc.cpp.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path root = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::string engine = read_source(root / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "engine" /
                                           "experts" / "rows.cpp");
    const std::string alloc = read_source(root / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "engine" /
                                          "load" / "alloc.cpp");
    check(engine.find("#include \"experts/moe_group.hpp\"") != std::string::npos,
          "source: rows.cpp includes experts/moe_group.hpp");
    check(engine.find("qwen4::build_groups(group_, n_cached,") != std::string::npos,
          "source: moe_rows() builds the group list through the shared rule");
    check(engine.find("qwen4::assign_group_rows(group_.data()") != std::string::npos,
          "source: moe_rows() lays a group's rows through the shared rule");
    check(alloc.find("qwen4::staged_tiles_default(exact)") != std::string::npos &&
              alloc.find("Mmq::split_exact((int) L.gu_type, gu_rows)") != std::string::npos,
          "source: the staged classes default on Mmq::split_exact(), not unconditionally");
    check(alloc.find("HYPER_STAGED_TILE_KINDS") != std::string::npos,
          "source: the staged-class arm stays the measured opt-in");

    // A run-time ladder: the owner's control arm for the class padding.  These boundaries are reachable only
    // through HYPER_QWEN4_GROUP_TILE; the compile-time default {32, 128} cannot produce them, so a revert fails.
    set_env("16,32,64,128");
    hyper::qwen4::ladder_reset();
    const std::vector<int> lad = hyper::qwen4::ladder();
    check(lad.size() == 4 && lad[0] == 16 && lad[3] == 128 && hyper::qwen4::group_classes() == 5,
          "env: HYPER_QWEN4_GROUP_TILE sets a four-threshold ladder");
    const bool bounds = hyper::qwen4::group_class(0) == 0 && hyper::qwen4::group_class(16) == 0 &&
                        hyper::qwen4::group_class(17) == 1 && hyper::qwen4::group_class(32) == 1 &&
                        hyper::qwen4::group_class(33) == 2 && hyper::qwen4::group_class(64) == 2 &&
                        hyper::qwen4::group_class(65) == 3 && hyper::qwen4::group_class(128) == 3 &&
                        hyper::qwen4::group_class(129) == 4;
    check(bounds, "env: the run-time ladder's boundaries decide group_class()");
    check(hyper::qwen4::staged_tiles_default(true) == lad,
          "env: the staged default takes the run-time ladder");

    // A malformed value is refused by name, never clamped or ignored.
    bool threw = false;
    set_env("32,16");
    try {
        hyper::qwen4::ladder_reset();
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("HYPER_QWEN4_GROUP_TILE") != std::string::npos;
    }
    check(threw, "env: a non-rising HYPER_QWEN4_GROUP_TILE is refused by name");
    threw = false;
    set_env("0,64");
    try {
        hyper::qwen4::ladder_reset();
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("8 to 256") != std::string::npos;
    }
    check(threw, "env: a threshold outside 8 to 256 is refused by name");
    set_env(nullptr);
    hyper::qwen4::ladder_reset();

    if (g_fail) {
        std::printf("qwen4_moe_group_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_moe_group_test: %d checks, all passed\n", g_checks);
    return 0;
}
