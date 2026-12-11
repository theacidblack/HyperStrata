// tests/engines/qwen4/host/cpu_path_layout_test.cpp - the CPU expert path's memory layout: one cache line a
// tile counter, no heap store for a decode call's counters, a posted job that reuses its counter store, the
// batch's left counter on its own line, and the down stage's scratch sized once a task, not once a row chunk.
//
// A run's tiles finish together and fetch_add their counters; adjacent ints put every run's adds on one line,
// handed core to core.  Padded a line apart the runs finish in parallel and each counter still sees exactly
// its own tiles, so the last tile still quantizes hq once a run (cpu_run_tile_test pins that count).  The
// direct path's counters were a heap vector a call; a decode call has at most eight runs, so 32 runs of
// stack store cover it and the heap store is the shape past that.  The posted job fills its reused store
// with assign instead of allocating a make() temporary a post to move in.  The arithmetic is untouched:
// same counters, same values, same last-tile rule.
//
// Host only: the header's rules are called directly and the engine source is read as text.  No card, no model,
// no thread is started.  Reverting the padding, the stack store, the assign or the hoist fails here.
#include "experts/cpu_experts.hpp"

#include "../../../lib/check.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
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

std::size_t count_of(const std::string& text, const std::string& part) {
    std::size_t n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

}  // namespace

int main() {
    using namespace hyper::cpu_run_tile;

    // One counter spans one cache line, and the store sizes follow: none, one, eight runs.
    check_eq((long long) kCounterStrideInts * (long long) sizeof(int), 64,
             "a counter's stride is one 64-byte cache line");
    check_eq((long long) store_size(0), 0, "no runs: no store");
    check_eq((long long) store_size(1), kCounterStrideInts, "one run: one line");
    check_eq((long long) store_size(8), 8 * kCounterStrideInts, "eight runs: eight lines");

    std::vector<int> eight = make(8);
    check(eight.size() == (std::size_t) 8 * (std::size_t) kCounterStrideInts, "make(8) sizes the padded store");
    check(&eight[(std::size_t) kCounterStrideInts] - &eight[0] == kCounterStrideInts,
          "neighbouring counters sit a line apart in the store");

    // The padded counters are independent: run 0 finishing says nothing about run 1, and each run's last
    // tile is still the one that reports.
    std::vector<int> two = make(2);
    int* buf = two.data();
    const std::size_t ints = two.size();
    check(!finishes_last(buf, ints, 0, 3), "run 0, tile 1 of 3: not last");
    check(!finishes_last(buf, ints, 0, 3), "run 0, tile 2 of 3: not last");
    check(finishes_last(buf, ints, 0, 3), "run 0, tile 3 of 3: last, quantizes hq");
    check_eq(buf[0], 3, "run 0's counter counted its three tiles");
    check_eq(buf[kCounterStrideInts], 0, "run 1's counter was not touched by run 0's tiles");
    check(finishes_last(buf, ints, 1, 1), "run 1, its only tile: last");
    check(!finishes_last(buf, ints, 1, 1), "run 1 again: never twice");

    // A shape the store cannot index is a plain false, never a fault; the barrier arm takes it instead.
    check(!finishes_last(buf, ints, 2, 1), "run 2 on a two-run store: plain false");
    check(!finishes_last(buf, ints, -1, 1), "a negative run: plain false");
    check(!finishes_last(nullptr, ints, 0, 1), "a null store: plain false");
    check(!finishes_last(buf, ints, 0, 0), "zero tiles: plain false");

    // Counted means exactly the padded store a call sized: the old unpadded size is refused, not indexed.
    check(counted(store_size(8), 8), "the padded store for eight runs is counted");
    check(!counted(8, 8), "an unpadded eight-int store is not one counter a run");
    check(!counted(store_size(8), 7), "a store sized for another run count is not counted");

    // The vector form delegates to the same rule.
    std::vector<int> one = make(1);
    check(!finishes_last(one, 0, 2), "vector form, tile 1 of 2: not last");
    check(finishes_last(one, 0, 2), "vector form, tile 2 of 2: last");

    // The wiring: stack store for the common shape, heap past it, the posted job's assign, the batch's other
    // counter on its own line, and the down scratch sized once a task in each path.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string cpp = read_source(engine / "experts" / "cpu_experts.cpp");
    const std::string hpp = read_source(engine / "experts" / "cpu_experts.hpp");
    check(!cpp.empty() && !hpp.empty(), "source: the CPU experts files are there");

    check_has(hpp, "alignas(64) std::atomic<int> left{0};",
              "cpu_experts.hpp: the batch's left counter has a cache line of its own");
    check_has(cpp, "alignas(64) int run_done_stack[32 * cpu_run_tile::kCounterStrideInts];",
              "cpu_experts.cpp: the direct path's counters live on the call's stack for decode shapes");
    check_has(cpp, "run_done_heap.assign(run_done_ints, 0);",
              "cpu_experts.cpp: past the stack store the heap store is the same zeroed ints");
    check_lacks(cpp, "std::vector<int> run_done = cpu_run_tile::make(n_run);",
                "cpu_experts.cpp: the direct path allocates no counter vector a call");
    check_has(cpp, "s->run_done.assign(cpu_run_tile::store_size(n_run), 0);",
              "cpu_experts.cpp: the posted path fills the reused job's store in place");
    check_lacks(cpp, "s->run_done = cpu_run_tile::make(n_run);",
                "cpu_experts.cpp: the posted path allocates no make() temporary a post");
    check_has(cpp, "cpu_run_tile::finishes_last(run_done, run_done_ints, u, gu_tasks)",
              "cpu_experts.cpp: the direct path counts through its stack or heap store");
    check_eq((long long) count_of(cpp, "if (native_q5k) block.resize((size_t) n * 8);"), 2,
             "cpu_experts.cpp: the down scratch is sized once a task in each path, not a row chunk");

    return hyper::test::report("cpu_path_layout_test");
}
