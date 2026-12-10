// tests/engines/qwen4/host/cpu_spin_placement_test.cpp - the three-step idle rule in the CPU expert pool
// (experts/cpu_experts.cpp).
//
// The owner pins the engine himself, so the mask is the pool's whole budget: every core in it is a worker
// (see cpu_pool_budget_test.cpp for that rule).  This file pins the spin: an idle worker spins on pause
// instructions for a budget, then yields its core, then blocks on the posted counter, and the caller that
// joins or runs does the same instead of holding a core for its quantum.  HYPER_QWEN4_CPU_SPIN defaults on;
// =0 restores the full-quantum spin of 2026-12-09 byte for byte.
//
// Host only: the pure rules are called directly, the wiring in cpu_experts.cpp is read as source.  No card,
// no model, no thread is started.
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
    using hyper::cpu_spin::Idle;
    using hyper::cpu_spin::idle_step;

    // The idle sequence: relax in the budget, then yield, then block.  A worker that finds work on any of those
    // turns takes it before the next step, so the wake latency is the posted_ notify's own.
    const int spins = 20000, yields = 64;
    check(idle_step(1, spins, yields) == Idle::relax, "spin: the first turn relaxes");
    check(idle_step(spins, spins, yields) == Idle::relax, "spin: the budget's last turn still relaxes");
    check(idle_step(spins + 1, spins, yields) == Idle::yield, "spin: the turn after the budget yields");
    check(idle_step(spins + yields, spins, yields) == Idle::yield, "spin: the last yield turn yields");
    check(idle_step(spins + yields + 1, spins, yields) == Idle::block, "spin: after the yields it blocks");

    // The flag defaults on, and only the named off words turn it off (=0 control included).
    check(hyper::cpu_spin::parse_armed(nullptr), "flag: unset is on");
    check(hyper::cpu_spin::parse_armed(""), "flag: empty is on");
    check(hyper::cpu_spin::parse_armed("1"), "flag: 1 is on");
    check(!hyper::cpu_spin::parse_armed("0"), "flag: 0 is off");
    check(!hyper::cpu_spin::parse_armed("off"), "flag: off is off");
    check(!hyper::cpu_spin::parse_armed("no"), "flag: no is off");
    check(hyper::cpu_spin::armed_with(nullptr, true), "flag: the compiled default decides when unset");
    check(!hyper::cpu_spin::armed_with("0", true), "flag: =0 is the control and keeps the old rule");

    // The source wiring.  Walk up until the engine tree is there, so the test does not depend on how
    // deep it sits below dev/ or on the path form the compiler recorded.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string header = read_source(engine / "experts" / "cpu_experts.hpp");
    const std::string cpp = read_source(engine / "experts" / "cpu_experts.cpp");
    const std::string load = read_source(engine / "runtime" / "engine" / "load.cpp");
    check(!header.empty() && !cpp.empty() && !load.empty(), "source: the pool, its header and the load path exist");

    check_has(header, "inline constexpr bool kEnvCpuSpinDefault = true;",
              "source: the compiled default is one constant in the header, on");
    check_has(header, "HYPER_QWEN4_CPU_SPIN", "source: the arm is named HYPER_QWEN4_CPU_SPIN");
    check_has(cpp, "spin_ = cpu_spin::enabled(cpu_spin::kEnvCpuSpinDefault);",
              "source: the pool reads the flag once, from that one constant");
    check_eq((long long) count_of(cpp, "pin_this_thread(cores.front())"), 1,
             "source: the calling thread is pinned to a core of the mask");
    check_has(cpp, "cpu_pool::workers_for((int) cores.size(), threads)",
              "source: the pool is sized by the mask, with no core given back");
    check_has(load, "cpu_pool::workers_for((int) groups.size(), (int) groups.size())",
              "source: the default thread count follows the same rule");

    // The three-step idle rule is in loop(): relax budget, then yield, then the blocking wait on posted_.
    const std::size_t loop_at = cpp.find("void Workers::loop() {");
    const std::size_t step_at = cpp.find("cpu_spin::idle_step(++idle, kSpinsBeforeSleep, kYieldsBeforeSleep)");
    const std::size_t yield_at = cpp.find("std::this_thread::yield();", step_at);
    const std::size_t block_at = cpp.find("posted_.wait(seen);", yield_at);
    check(loop_at != std::string::npos && step_at != std::string::npos && step_at > loop_at,
          "source: the idle step is in the worker loop");
    check(yield_at != std::string::npos && block_at != std::string::npos && yield_at < block_at,
          "source: the yield comes before the blocking wait");
    check_has(cpp, "constexpr int kYieldsBeforeSleep = 64;", "source: the yield budget is its own constant");

    // =0 restores today's spin and placement byte for byte: the old full-budget spin stays as the other arm, and
    // the join and run waits keep their busy loops there.
    check_has(cpp, "} else if (++idle < kSpinsBeforeSleep) {", "source: the off arm keeps the old idle spin");
    check_has(cpp, "while (!w.done.load(std::memory_order_acquire)) hyper::platform::cpu_relax();",
              "source: the off arm keeps join's busy wait");
    check_has(cpp, "while (users_.load() != 0) hyper::platform::cpu_relax();",
              "source: the off arm keeps the busy wait on users_");
    check_has(cpp, "while (!w.done.load(std::memory_order_acquire)) w.done.wait(false, std::memory_order_acquire);",
              "source: the on arm blocks on the done condition, not the quantum");
    check_has(cpp, "if (spin_) w.done.notify_all();", "source: the done store wakes the blocked join");

    return hyper::test::report("cpu_spin_placement_test");
}
