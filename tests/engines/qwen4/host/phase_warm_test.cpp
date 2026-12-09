// tests/engines/qwen4/host/phase_warm_test.cpp - the warm-phase rule for a request's start.
//
// The owner's log of 2026-12-09 shows the cost of a request's start is per request, not per token:
// 389 rows read in 4633 ms and 517 in 5843 ms at 106k context, against 16,384 fresh rows at 532
// t/s.  A read below kPhaseWarmRows must not swap the expert cache out; a fresh long prompt still
// takes the swap, and HYPER_QWEN4_PHASE_WARM=0 runs every swap as before.  Host only: the rule and
// its named constant live in begin_prefill_phase(), so this pins them in that source.  It fails when
// the skip, its default, or the threshold is reverted.
#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::report;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The named row threshold out of the source, so the test pins the constant the engine runs, not a
// copy of it.  Returns -1 when the line is gone.
long long named_rows(const std::string& src) {
    const std::string key = "constexpr int kPhaseWarmRows = ";
    const size_t at = src.find(key);
    if (at == std::string::npos) return -1;
    size_t i = at + key.size();
    long long v = 0;
    bool any = false;
    while (i < src.size() && src[i] >= '0' && src[i] <= '9') {
        v = v * 10 + (src[i] - '0');
        any = true;
        ++i;
    }
    return any ? v : -1;
}

}  // namespace

int main() {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::string prompt =
        read_source(dev / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "engine" / "prompt.cpp");
    check(!prompt.empty(), "source: prompt.cpp is readable");

    const long long rows = named_rows(prompt);
    check(rows > 0, "source: kPhaseWarmRows is named");
    check_eq(rows, 8192, "kPhaseWarmRows is 8192 rows");

    // The rule as the engine states it: a read below the line keeps the cache, above it swaps, and
    // the flag's default is on with 0 the control arm that restores today's 2,048-row floor.
    check_has(prompt, "HYPER_QWEN4_PHASE_WARM", "the flag is read");
    check_has(prompt, "cli::kEnvPhaseWarmDefault", "the flag defaults on and 0 turns it off");
    check_has(prompt, "warm_on ? kPhaseWarmRows : 2048", "=0 keeps today's 2,048-row floor");
    check_has(prompt, "n < swap_from", "a read below the line is skipped whole");

    // The swap itself must survive for the prompt that needs the room, or the fix would be a
    // removal: begin_prefill_phase() still calls shrink_cache().
    const size_t at = prompt.find("void Engine::begin_prefill_phase");
    const size_t end = prompt.find("void Engine::grow_after_read", at == std::string::npos ? 0 : at);
    check(at != std::string::npos, "begin_prefill_phase is present");
    check(end != std::string::npos && end > at, "the function body is bounded");
    const std::string body = at != std::string::npos && end > at ? prompt.substr(at, end - at) : std::string();
    check_has(body, "shrink_cache(", "a big prompt still takes the swap");
    check_has(body, "phase swap skipped", "a skip prints one line");
    check_has(body, "phase swap taken", "a taken swap prints one line");
    check_has(body, "MiB moved", "the line names the bytes moved");

    // The four arms, read through the rule the source states.
    const auto takes = [&](long long n, bool warm) { return n >= (warm ? rows : 2048LL); };
    check(!takes(389, true), "small-read arm skips the swap");
    check(!takes(517, true), "a 517-row read skips the swap");
    check(!takes(2145, true), "a 2,145-row incremental read skips the swap");
    check(!takes(6846, true), "the logged 6,846-row incremental read skips the swap");
    check(takes(16384, true), "the 16,384-row fresh prompt takes the swap");
    check(takes(2048, false), "flag off takes today's swap at 2,048 rows");
    check(!takes(2047, false), "flag off keeps today's skip below 2,048 rows");

    return report("phase_warm_test");
}
