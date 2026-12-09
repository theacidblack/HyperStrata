// tests/engines/qwen4/host/workers_test.cpp - Workers: every task of a batch runs once, and a task that shares out work of its
// own comes back.  The rest of cpu_experts.cpp needs ggml, so CMake builds this: hyper_workers_test.
//
// B3's posting contract lives here too, because it is the same pool: HYPER_QWEN4_CPU_POST is on unless
// its value is 0/off/no, a decode call defers the post for moe_add() to join, and moe.cpp posts the arm's
// job before the split lane and the cached launches.  Reverting B3 fails the cpu_post checks.
#include "experts/cpu_experts.hpp"
#include "runtime/engine/experts/cpu_post.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>

using hyper::Workers;

namespace {

int cpu_post_failures = 0;
void check_post(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL cpu_post: %s\n", what.c_str());
        ++cpu_post_failures;
    }
}

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The flag, the plan, and the wiring in moe.cpp.  Host only: no card, no model.
void cpu_post_checks() {
    using namespace hyper::cpu_post;

    // The early post is the default.  Unset, empty and a word that is not an off word arm the move; only
    // "0", "off" and "no" keep the deferred path where it is.
    check_post(parse_armed("1"), "1 arms the early post");
    check_post(parse_armed(nullptr), "unset arms: the fast path is the default");
    check_post(parse_armed(""), "empty arms: the fast path is the default");
    check_post(!parse_armed("0"), "0 is off");
    check_post(!parse_armed("off"), "off is off");
    check_post(!parse_armed("no"), "no is off");
    check_post(parse_armed("2"), "a value that is not an off word arms");
    check_post(parse_armed("10"), "a value that is not an off word arms");
    check_post(parse_armed(" 1"), "a leading space is not an off word: the load reads the value literally");

    // defer is the existing deferred path; early is only when the arm is on.
    const Plan off = plan(true, false, false, 1, 8, false, false);
    check_post(off.defer && !off.early, "arm off: defer, post after the launches as today");
    const Plan on = plan(true, false, false, 1, 8, false, true);
    check_post(on.defer && on.early, "arm on: defer, post before the split lane");
    const Plan prompt = plan(true, false, false, 9, 8, false, true);
    check_post(!prompt.defer && !prompt.early, "a call above the CPU rows keeps the blocking path");
    const Plan block = plan(true, true, false, 1, 8, false, true);
    check_post(!block.defer && !block.early, "a block pass keeps the blocking path");
    const Plan first = plan(true, false, true, 1, 8, false, true);
    check_post(!first.defer && !first.early, "a first hook keeps the blocking path");
    const Plan halves = plan(true, false, false, 1, 8, true, true);
    check_post(!halves.defer && !halves.early, "a window's two halves keep the blocking path");
    const Plan pipeless = plan(false, false, false, 1, 8, false, true);
    check_post(!pipeless.defer && !pipeless.early, "no pipeline, no post: the arm alone never turns it on");

    // The source wiring, by file: dev/ is four parents up from tests/engines/qwen4/host.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev =
        here.parent_path().parent_path().parent_path().parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string header = read_source(engine / "runtime" / "engine" / "experts" / "cpu_post.hpp");
    const std::string moe = read_source(engine / "runtime" / "engine" / "experts" / "moe.cpp");
    check_post(!header.empty(), "source: cpu_post.hpp exists");
    check_post(header.find("HYPER_QWEN4_CPU_POST") != std::string::npos,
               "source: the arm's name is HYPER_QWEN4_CPU_POST");
    check_post(header.find("value[0] == '1' && value[1] == '\\0'") != std::string::npos,
               "source: only exactly 1 arms it, so unset is today's order");
    check_post(moe.find("#include \"runtime/engine/experts/cpu_post.hpp\"") != std::string::npos,
               "source: moe.cpp reads the plan");
    check_post(moe.find("const bool pipe = post_plan.defer;") != std::string::npos,
               "source: unset keeps the old deferred gate unchanged");
    check_post(moe.find("[[maybe_unused]] const bool kCpuPostRead = cpu_post::enabled();") != std::string::npos,
               "source: the arm is read once at load, not in the token loop");

    const std::size_t early = moe.find("if (early_post && n_host > 0) do_post(prepare(), Clock::now());");
    const std::size_t split = moe.find("if (n_split > 0) {");
    const std::size_t launch = moe.find("if (pipe && n_cached > 0) launch();");
    check_post(early != std::string::npos, "source: the early arm posts the job");
    check_post(split != std::string::npos && early < split, "source: the early post is ahead of the split lane");
    check_post(launch != std::string::npos && early < launch, "source: the early post is ahead of the cached launches");

    const std::size_t add = moe.find("void Engine::moe_add(int n) {");
    const std::size_t join = moe.find("cpu_experts_join(*workers_, pipe_job_);");
    check_post(add != std::string::npos, "source: moe_add() is where the token waits");
    check_post(join != std::string::npos && join > add, "source: the deferred join lives in moe_add()");
}

}  // namespace

int main() {
    cpu_post_checks();

    // a pool that waits for itself never comes back: the test says so instead of standing still
    std::atomic<bool> done{false};
    std::thread watch([&] {
        for (int i = 0; i < 300 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!done.load()) {
            std::fprintf(stderr, "FAIL: the pool did not come back in 30 s\n");
            std::_Exit(1);
        }
    });
    Workers pool(8);
    int checks = 0;
    for (int round = 0; round < 2000; ++round) {
        std::atomic<int> outer{0}, inner{0};
        pool.run(16, [&](int) {
            outer.fetch_add(1);
            pool.run(4, [&](int) { inner.fetch_add(1); });
        });
        if (outer.load() != 16 || inner.load() != 64) {
            std::fprintf(stderr, "FAIL: round %d ran %d of 16 tasks and %d of 64 of theirs\n", round, outer.load(),
                         inner.load());
            done.store(true);
            watch.join();
            return 1;
        }
        checks += 2;
    }
    done.store(true);
    watch.join();
    if (cpu_post_failures != 0) {
        std::fprintf(stderr, "FAIL: %d cpu_post checks\n", cpu_post_failures);
        return 1;
    }
    std::printf("workers_test: %d checks passed, cpu_post passed\n", checks);
    return 0;
}
