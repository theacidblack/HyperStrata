// tests/engines/qwen4/host/cpu_pool_budget_test.cpp - the CPU expert pool's two laws: every core the owner's
// mask holds is a worker (none is reserved), and the layer's stage count (experts/cpu_experts.cpp).
//
// Owner order 2026-12-09: the user pins the cores himself, so the pin IS the budget.  A six-core pin runs six
// worker threads, a one-core pin runs one; the engine reserves no core for the CUDA driver's threads or the
// serve host thread, and it drops none of the cores the pin gives it.  The layers were five fork-join regions
// (act, up's act, gate/up, hq, down); gate/up's two activation quantizations share one region and hq rides the
// gate/up region's last tile, so a layer is three regions and the down sums keep the order they had.
// HYPER_QWEN4_CPU_BENCH=N runs the path alone and prints GFLOP/s, and only the command line arms it.
//
// Host only: the pure rule is called directly, the wiring is read as source.  No card, no model, no thread.
#include "experts/cpu_experts.hpp"

#include "../../../lib/check.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;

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
    using hyper::cpu_pool::workers_for;

    // The mask is the budget: no core is reserved, and no count over the mask is run.
    check_eq(workers_for(6, 6), 6, "six-core pin: six workers, not five");
    check_eq(workers_for(6, 16), 6, "six-core pin: a larger count runs the six the mask holds");
    check_eq(workers_for(1, 1), 1, "one-core pin: one worker");
    check_eq(workers_for(1, 16), 1, "one-core pin: never more than the one core it holds");
    check_eq(workers_for(2, 2), 2, "two-core pin: two workers");
    check_eq(workers_for(8, 8), 8, "eight-core pin: eight workers");
    check_eq(workers_for(0, 11), 11, "an unreadable mask keeps the count that was asked for");
    check_eq(workers_for(0, 0), 1, "a pool never goes below one worker");

    // The source wiring.  Walk up until the engine tree is there, so the test does not depend on how deep it
    // sits below dev/ or on the path form the compiler recorded.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string header = read_source(engine / "experts" / "cpu_experts.hpp");
    const std::string cpp = read_source(engine / "experts" / "cpu_experts.cpp");
    const std::string load = read_source(engine / "runtime" / "engine" / "load.cpp");
    const std::string main_cpp = read_source(engine / "runtime" / "cli" / "main.cpp");
    const std::string defaults = read_source(engine / "runtime" / "cli" / "defaults.hpp");
    check(!header.empty() && !cpp.empty() && !load.empty() && !main_cpp.empty() && !defaults.empty(),
          "source: the pool, its header, the load path, the command line and the defaults exist");

    // The reservation is gone: the rule is cpu_pool::workers_for, and the old narrow-mask give-back is not
    // named anywhere on the CPU expert path.
    check_has(header, "inline int workers_for(int mask_cores, int wanted) noexcept",
              "source: one pool-size rule, the mask as the ceiling");
    check_has(cpp, "cpu_pool::workers_for((int) cores.size(), threads)",
              "source: the pool is sized from every core in the mask");
    check_has(load, "cpu_pool::workers_for((int) groups.size(), (int) groups.size())",
              "source: the default thread count is every physical core in the mask");
    check_eq((long long) count_of(header, "cpu_narrow"), 0, "source: no narrow-mask reservation in the header");
    check_eq((long long) count_of(cpp, "cpu_narrow"), 0, "source: no narrow-mask reservation in the pool");
    check_eq((long long) count_of(load, "cpu_narrow"), 0, "source: no narrow-mask reservation in the load path");
    // The caller is pinned to a core of the mask, as before, and the improved spin is kept.
    check_eq((long long) count_of(cpp, "pin_this_thread(cores.front())"), 1,
             "source: the calling thread is pinned to a core of the mask");
    check_has(cpp, "cpu_spin::idle_step(++idle, kSpinsBeforeSleep, kYieldsBeforeSleep)",
              "source: the relax -> yield -> block spin is kept");

    // A layer's regions: three, not five.  Gate's and up's activations are one region, the gate/up products
    // carry the activation and hq, and the down products are the third.  The posted job's chain is the same.
    // The barrier arm (`if (!counted)`) is a conditional fourth stage, not a region: it exists only for a
    // shape whose counters are not one a run, so it is named apart and never counted as a region.
    check_has(cpp, "workers.run(rows,", "regions: region one is the activation quantise");
    check_has(cpp, "workers.run(first + n_run * gu_tasks,",
              "regions: region two is gate/up with its activation and hq");
    check_has(cpp, "workers.run(d_tasks,", "regions: region three is down and its sums");
    check_eq((long long) count_of(cpp, "workers.run("), 4,
             "regions: three regions and the one conditional barrier arm, and no more");
    check_has(cpp, "steps.push_back({rows,", "regions: the posted first stage is the activation quantise");
    check_has(cpp, "steps.push_back({n_run * gu_tasks,",
              "regions: the posted second stage is gate/up with hq");
    check_has(cpp, "steps.push_back({d_tasks,", "regions: the posted third stage is down and its sums");
    check_eq((long long) count_of(cpp, "steps.push_back("), 4,
             "regions: three chained stages and the one conditional barrier stage, and no more");
    check_has(cpp, "cpu_run_tile::finishes_last(run_done, run_done_ints, u, gu_tasks)",
              "regions: hq is quantized by the last gate/up tile of its expert's run");
    check_has(cpp, "cpu_run_tile::finishes_last(s->run_done, u, gu_tasks)",
              "regions: the posted job quantizes hq the same way");

    // The bench: armed by the command line, never by a serve run, and its row is printed by the binary.
    check_has(header, "void cpu_expert_bench(const char* threads);", "bench: the engine declares the bench entry");
    check_has(cpp, "void cpu_expert_bench(const char* threads)", "bench: the bench is implemented");
    check_has(cpp, "GFLOP/s", "bench: it prints GFLOP/s for the thread count it ran");
    check_has(main_cpp, "HYPER_QWEN4_CPU_BENCH", "bench: the command line reads the arm");
    check_has(main_cpp, "bench && bench[0] != '\\0' && !a.want_serve", "bench: a serve run never arms it");
    check_has(main_cpp, "hyper::cpu_expert_bench(bench);", "bench: the command line runs the bench");
    check_has(main_cpp, "HYPER_QWEN4_CPU_SPIN        on: =0 keeps the full-quantum spin",
              "flags: --help names the spin arm and its default");
    check_has(defaults, "{\"cpu-spin\", default_cpu_spin,", "flags: --defaults has the spin row");

    return hyper::test::report("cpu_pool_budget_test");
}
