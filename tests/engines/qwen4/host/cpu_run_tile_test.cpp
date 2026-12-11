// tests/engines/qwen4/host/cpu_run_tile_test.cpp - the per-run gate/up tile counters a CPU experts call owns.
//
// A run's last gate/up tile quantizes that run's hq, so the region needs one counter a run and no barrier after
// hq.  A thread_local counter is one per thread: the posting thread would size it and every worker would index its
// own empty vector, so the first fetch_add lands on null (the 0xC0000005 of 2026-12-09).  This pins the ownership
// rule, the in-bounds index for 1 and 8 runs, the never-zero tile count, the once-a-run hq, and the barrier arm the
// call takes when its counters are not one a run.
//
// Host only: the header's rules are called directly and the engine source is read as text.  No card, no model.
#include "experts/cpu_experts.hpp"

#include "../../../lib/check.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_lacks;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using namespace hyper::cpu_run_tile;

    // One counter a run, and its store exists before any worker can index it: 1 run, 8 runs, and none.
    std::vector<int> one = make(1);
    check(one.size() == (std::size_t) kCounterStrideInts && one.data() != nullptr,
          "1 run: one counter on its own cache line, and it is not null");
    check_eq(one[0], 0, "1 run: its counter starts at zero");

    std::vector<int> eight = make(8);
    check(eight.size() == 8 * (std::size_t) kCounterStrideInts && eight.data() != nullptr,
          "8 runs: eight counters, a cache line apart, and they are not null");
    bool all_in_bounds = true;
    for (int u = 0; u < 8; ++u)
        if ((std::size_t) (u + 1) * (std::size_t) kCounterStrideInts > eight.size() ||
            eight[(std::size_t) u * (std::size_t) kCounterStrideInts] != 0)
            all_in_bounds = false;
    check(all_in_bounds, "8 runs: every run's counter is in bounds and starts at zero");

    std::vector<int> none = make(0);
    check(none.empty(), "0 runs: no counter, because there is no run to count");

    // A stage has at least one tile, so a shape of no rows is one empty tile and never a division by zero.
    check_eq(tasks(512, 32), 16, "512 rows at 32 a tile is 16 tiles");
    check_eq(tasks(1, 32), 1, "a row under one tile is still one tile");
    check_eq(tasks(0, 32), 1, "a stage of no rows is one tile, never zero");
    check_eq(tasks(0, 0), 1, "a tile size of zero is one tile, never a division");
    check(tasks(0, 32) > 0, "no stage can be zero tiles: the run count cannot be zero tasks");

    // The counters are used only when there is exactly one a run; anything else takes the barrier after the region.
    check(counted(one.size(), 1), "1 run: the counters are armed");
    check(counted(eight.size(), 8), "8 runs: the counters are armed");
    check(!counted(make(0).size(), 0), "0 runs: nothing to count, the barrier arm is the one taken");
    check(!counted(one.size(), 2), "two runs on one counter: the barrier arm is the one taken");
    check(!counted(make(0).size(), 1), "one run on no counter: the barrier arm is the one taken");

    // A run of one tile: the one tile is its last, so its hq is quantized once there.
    std::vector<int> single = make(1);
    check(finishes_last(single, 0, 1), "1 run of 1 tile: the tile is the last");
    check(!finishes_last(single, 0, 1), "1 run of 1 tile: hq is quantized once, never twice");
    check(!finishes_last(single, 1, 1), "an index past the counters is a plain false, never a fault");
    check(!finishes_last(single, -1, 1), "a negative index is a plain false");

    // Eight runs of sixteen tiles, fanned over four threads: every run sees exactly one last tile, and that is one
    // hq quantisation a run.  This is the store the workers index, so it must be the call's own and in bounds.
    const int kRuns = 8, kTiles = tasks(512, 32);
    std::vector<int> shared = make(kRuns);
    std::vector<std::atomic<int>> last_per_run((std::size_t) kRuns);
    for (int u = 0; u < kRuns; ++u) last_per_run[(std::size_t) u].store(0, std::memory_order_relaxed);
    std::vector<std::thread> pool;
    for (int w = 0; w < 4; ++w) {
        pool.emplace_back([&shared, &last_per_run, kRuns, kTiles, w] {
            for (int t = w; t < kRuns * kTiles; t += 4) {
                const int u = t / kTiles;
                if (finishes_last(shared, u, kTiles))
                    last_per_run[(std::size_t) u].fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : pool) th.join();
    int quantised = 0;
    bool every_run_full = true;
    for (int u = 0; u < kRuns; ++u) {
        quantised += last_per_run[(std::size_t) u].load(std::memory_order_relaxed);
        if (shared[(std::size_t) u * (std::size_t) kCounterStrideInts] != kTiles) every_run_full = false;
    }
    check(every_run_full, "8 runs: every run's counter reached its tile count");
    check_eq(quantised, kRuns, "8 runs: hq is quantized exactly once a run, never zero and never twice");

    // The source: the counters are a local of the call, and the barrier arm is there for a shape that cannot use
    // them.  Reverting either - a thread_local counter, or no barrier arm - fails here.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string cpp = read_source(engine / "experts" / "cpu_experts.cpp");
    const std::string hpp = read_source(engine / "experts" / "cpu_experts.hpp");
    check(!cpp.empty() && !hpp.empty(), "source: the CPU experts files are there");
    check_lacks(cpp, "static thread_local std::vector<int> run_done",
                "cpu_experts.cpp: the counters are the call's own, never a thread_local");
    check_has(cpp, "cpu_run_tile::finishes_last(run_done, run_done_ints, u, gu_tasks)",
              "cpu_experts.cpp: the direct path counts through the call's store");
    check_has(cpp, "cpu_run_tile::finishes_last(s->run_done, u, gu_tasks)",
              "cpu_experts.cpp: the posted path counts through the job's store");
    check_has(cpp, "if (!counted)", "cpu_experts.cpp: the barrier arm is reachable when the counters are not one a run");
    check_has(hpp, "inline bool finishes_last(", "cpu_experts.hpp: the ownership rule is the header's, one copy");

    return hyper::test::report("cpu_run_tile_test");
}
