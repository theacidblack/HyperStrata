// tests/speed/hold_quota_test.cpp - the working-set minimum the RAM hold asks for.
//
// The failure this pins is silent and expensive: the hold warmed 16.8 GiB of experts into the process's
// working set, then asked Windows for a working-set minimum clamped by the RAM still *available*.  Those
// pages were already resident, so "available" was about 5.9 GiB, and VirtualLock stopped there with
// ERROR_WORKING_SET_QUOTA (1453).  The other 10.9 GiB stayed trimmable and decode misses hit the disk.
//
// This suite is host-only: no card, no model, no Engine, no Windows headers.  The last section reads the
// engine's split sources, as window_budget_test.cpp does, so the clamp cannot come back while these laws pass.
#include "hyper/core/hold_quota.hpp"

#include "../lib/check.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

std::string read_source(const char* name) {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dir = here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4";
    std::ifstream in((dir / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "hold_quota_test: cannot open %s\n", (dir / name).string().c_str());
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

}  // namespace

int main() {
    using namespace hyper::core;
    using hyper::test::check;
    using hyper::test::check_eq;
    using hyper::test::check_near;

    constexpr std::uint64_t kMiB = std::uint64_t(1) << 20;
    constexpr std::uint64_t kGiB = std::uint64_t(1) << 30;
    constexpr std::uint64_t base = 200 * 1024;              // a start's default working-set minimum
    constexpr std::uint64_t floor = 512 * kMiB;             // the RAM a hold leaves free
    const std::uint64_t want = (std::uint64_t) (16.8 * (double) kGiB);   // the reference rig's outside-VRAM set
    constexpr std::uint64_t physical = 32 * kGiB;           // the reference rig's RAM

    // The reference rig: 200 KiB + 16.8 GiB + 512 MiB, about 17.3 GiB.  The bug asked for 5.9 GiB, the
    // RAM still free after the warm pass, so the next assertion is the one a revert breaks.
    {
        const std::uint64_t got = hold_working_set_min(base, want, floor, physical);
        check_eq((long long) got, (long long) (base + want + floor),
                 "the reference rig asks for the whole set plus the floor");
        check_near((double) got / (double) kGiB, 17.3, 0.01, "the reference rig asks for about 17.3 GiB");
        check(got > 10 * kGiB, "the raise is not clamped to the free RAM left after the warm pass (5.9 GiB)");
        check(got > want, "the minimum leaves the whole outside-VRAM set lockable");
    }

    // A set larger than the PC cannot be asked for: the best the machine can give is physical minus floor.
    {
        const std::uint64_t big = 40 * kGiB;
        const std::uint64_t got = hold_working_set_min(base, big, floor, physical);
        check_eq((long long) got, (long long) (physical - floor), "a set larger than RAM is capped at physical - floor");
        check_eq((long long) got, (long long) (32 * kGiB - 512 * kMiB), "the 32 GiB rig caps at 31.5 GiB");
    }

    // Unknown physical memory (0) clamps nothing.
    {
        const std::uint64_t got = hold_working_set_min(base, want, floor, 0);
        check_eq((long long) got, (long long) (base + want + floor), "an unknown physical size clamps nothing");
    }

    // A process whose minimum already reaches the cap keeps the cap, never more.
    {
        const std::uint64_t cap = physical - floor;
        const std::uint64_t got = hold_working_set_min(33 * kGiB, 1 * kGiB, floor, physical);
        check_eq((long long) got, (long long) cap, "a base already above the cap returns the cap");
        check_eq((long long) hold_working_set_min(cap, 1 * kGiB, floor, physical), (long long) cap,
                 "a base at the cap returns the cap");
        // want fits, base fits, but the floor has nowhere left: the cap is the answer.
        check_eq((long long) hold_working_set_min(0, cap, floor, physical), (long long) cap,
                 "a floor past the cap returns the cap");
    }

    // The hold's budget: free RAM above the floor, never past physical minus the floor.  This is what keeps a
    // large model (Qwen4 Q5: ~20 GiB outside VRAM, 11.5 GiB PLE) from pinning a 32 GiB PC out of memory.
    {
        constexpr std::uint64_t one_gib = std::uint64_t(1) << 30;
        check_eq((long long) hold_budget(31 * kGiB, one_gib, physical),
                 (long long) (30 * kGiB), "31 GiB free on a 32 GiB PC leaves a 30 GiB hold budget");
        check_eq((long long) hold_budget(8 * kGiB, one_gib, physical),
                 (long long) (7 * kGiB), "8 GiB free leaves 7 GiB above the 1 GiB floor");
        check_eq((long long) hold_budget(512 * kMiB, one_gib, physical),
                 0, "less than the floor free holds nothing");
        check_eq((long long) hold_budget(40 * kGiB, one_gib, physical),
                 (long long) (physical - one_gib), "the budget is capped at physical minus the floor");
        check_eq((long long) hold_budget(8 * kGiB, one_gib, 0),
                 (long long) (7 * kGiB), "an unknown physical size clamps nothing");
    }

    // engine.cpp must use this rule; the old free-RAM clamp must not come back.
    // The engine split (2026-12-09): the RAM hold is in runtime/engine/experts/residency.cpp and the
    // working-set sizing in runtime/engine/experts/cache_size.cpp.
    {
        const std::string cpp = read_source("runtime/engine/experts/residency.cpp");
        const std::string cache = read_source("runtime/engine/experts/cache_size.cpp");
        check(has(cpp, "hyper::core::hold_working_set_min("), "residency.cpp raises the minimum by the shared rule");
        check(has(cpp, "total_physical_memory()"), "residency.cpp hands the rule the PC's physical RAM");
        check(!has(cpp, "const size_t free0 = ram_available();"), "residency.cpp no longer clamps the raise by free RAM");
        // The owner's floor is 1 GiB: a 32 GiB PC keeps 31 GiB for the model and the rest of the process.
        check(has(cpp, "constexpr size_t kFloor = size_t(1024) << 20;"), "the RAM hold leaves 1024 MiB free");
        check(!has(cpp, "constexpr size_t kFloor = size_t(512) << 20;"), "the old 512 MiB floor is gone");
        // An outsider (no use rating) is never pinned: it stays in the mapping, which costs no RAM.
        check(has(cpp, "hyper::core::hold_budget("), "the hold is capped by the RAM above the floor");
        check(has(cpp, "if (c.value <= 0.0) continue;"), "the hold skips an expert with no use rating");
        check(has(cpp, "expert_rating((int) il, il * (size_t) n_expert_ + (size_t) e) <= 0.0"),
              "relock leaves an outsider to the mapping");
        check(has(cache, "if (!budgeted && c.recent <= 0.f && c.used <= 0) continue;"),
              "the working set keeps no outsider");
    }

    return hyper::test::report("hold_quota_test");
}
