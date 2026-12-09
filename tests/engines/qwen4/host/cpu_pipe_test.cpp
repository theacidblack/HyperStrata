// tests/engines/qwen4/host/cpu_pipe_test.cpp - HYPER_QWEN4_CPU_PIPE: the posted CPU experts' sum has two host
// slots, a job alternating, so the cudaMemcpyAsync moe_add() queued for the layer before never reads a buffer the
// next layer's workers are writing.  The flag's compiled default is on, and =0 keeps one buffer.
//
// Host only: the parse and the slot rule are called directly, and the wiring in moe.cpp, defaults.hpp and main.cpp
// is read as source.  No card, no model, no environment.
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
using hyper::test::check_lacks;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using namespace hyper::cpu_pipe;

    // The arm is on unless the value is an explicit off word.  Unset, empty and every other word arm it; only
    // "0", "off" and "no" keep today's single buffer.
    check(parse_armed(nullptr), "unset is on: the piped buffer is the default");
    check(parse_armed(""), "empty is on");
    check(parse_armed("1"), "1 is on");
    check(parse_armed("2"), "a value that is not an off word is on");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("off"), "off is off");
    check(!parse_armed("no"), "no is off");
    check(!enabled() || parse_armed(nullptr), "enabled() with no variable set is the compiled default, on");

    // Two slots, alternating.  The job after a job never writes the buffer the one before wrote, so a copy queued
    // from that buffer is never read while these workers write it.
    check_eq(next_slot(0), 1, "a job after slot 0 writes slot 1");
    check_eq(next_slot(1), 0, "a job after slot 1 writes slot 0");
    int prev = 0;
    for (int i = 0; i < 8; ++i) {
        const int now = next_slot(prev);
        check(now != prev, "two jobs in a row never share a slot");
        prev = now;
    }

    // pick() names the two distinct buffers, and a missing second buffer is slot 0 and never a null.
    float a[16] = {}, b[16] = {};
    check(pick(0, a, b) == a, "slot 0 is the engine's own buffer");
    check(pick(1, a, b) == b, "slot 1 is the pipe's second buffer");
    check(pick(0, a, b) != pick(1, a, b), "the two slots are distinct buffers");
    check(pick(1, a, nullptr) == a, "no second buffer keeps the one, never a null");

    // The source wiring, by file.  dev/ is found by walking up until the engine tree is there, so the
    // test does not depend on how many folders it sits below dev/.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string header = read_source(engine / "experts" / "cpu_experts.hpp");
    const std::string moe = read_source(engine / "runtime" / "engine" / "experts" / "moe.cpp");
    const std::string defaults = read_source(engine / "runtime" / "cli" / "defaults.hpp");
    const std::string main = read_source(engine / "runtime" / "cli" / "main.cpp");
    check(!header.empty() && !moe.empty() && !defaults.empty() && !main.empty(), "source: every file is there");

    check_has(header, "HYPER_QWEN4_CPU_PIPE", "header: the arm is named HYPER_QWEN4_CPU_PIPE");
    check_has(header, "next_slot", "header: the slot rule is the header's, not a copy in the layer loop");
    check_has(moe, "const bool kCpuPipeRead = cpu_pipe::enabled();", "moe.cpp: the arm is read once, off the token loop");
    check_has(moe, "const int slot = cpu_pipe::next_slot(g_pipe_sums.slot);",
              "moe.cpp: a posted job takes the other slot");
    check_has(moe, "cpu_pipe::pick(slot, h_cpu_, g_pipe_sums.second)",
              "moe.cpp: the job writes one of the two buffers");
    check_has(moe, "pipe_out_ = out;", "moe.cpp: the join reads the slot this job wrote");

    // The sum of a layer is consumed by that layer's tail, so the join stays in moe_add(); the pipe arm only
    // moves which buffer the next post may touch.  Reverting either half fails here.
    const std::size_t add = moe.find("void Engine::moe_add(int n) {");
    const std::size_t join = moe.find("cpu_experts_join(*workers_, pipe_job_);");
    check(add != std::string::npos && join != std::string::npos && join > add,
          "moe.cpp: the join sits where the sum is consumed, in moe_add()");
    const std::size_t post = moe.find("const auto do_post = [&]");
    check(post != std::string::npos && post < add, "moe.cpp: the job is posted by moe(), before the consumer joins it");

    check_has(defaults, "{\"cpu-pipe\", default_cpu_pipe", "defaults: the flag has a --defaults row");
    check_has(main, "HYPER_QWEN4_CPU_PIPE", "main.cpp: --help names the arm");
    check_lacks(defaults, "cpu-pipe\", default_cpu_pipe, \"environment arm: HYPER_QWEN4_CPU_PIPE=1",
                "defaults: the row prints the compiled default, not a literal");

    return hyper::test::report("cpu_pipe_test");
}
