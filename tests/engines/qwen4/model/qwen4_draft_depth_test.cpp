// tests/engines/qwen4/model/qwen4_draft_depth_test.cpp - the Qwen4 draft controller's laws.
//
// The adaptive MTP draft window must be reactive and bounded: the windowed acceptance rate over the last few
// passes moves the depth one step a pass, a pass of a single row still counts (the case the old `proposed < 2`
// return dropped, which trapped the depth at 1), and a mixed workload stays inside [1, 3].  Host only: the
// decision is a pure function, so the test drives it with scripted histories instead of an engine.
#include "runtime/engine.hpp"

#include "../../../lib/check.hpp"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::string read_source(const char* name) {
    // tests/engines/qwen4/model -> dev, then the engine's own root.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dir = here.parent_path().parent_path().parent_path().parent_path().parent_path() /
                                      "src" / "hyper" / "arch" / "qwen4";
    std::ifstream in((dir / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "qwen4_draft_depth_test: cannot open %s\n", (dir / name).string().c_str());
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// One pass's rows: what its window proposed and what it kept.
struct Pass {
    int proposed, accepted;
};

// The pure decision over a short scripted history, exactly as the engine hands it the ring.
int step(int depth, int max_depth, const std::vector<Pass>& history) {
    std::vector<int> proposed, accepted;
    for (const Pass& p : history) {
        proposed.push_back(p.proposed);
        accepted.push_back(p.accepted);
    }
    return hyper::qwen4_next_depth(depth, max_depth, proposed.data(), accepted.data(), (int) proposed.size());
}

}  // namespace

int main() {
    using hyper::test::check;
    using hyper::test::check_eq;

    // (a) All-accepted passes climb 1 -> 2 -> 3 and then hold, never above the default ceiling.
    {
        const std::vector<Pass> perfect(8, Pass{2, 2});
        int d = 1;
        d = step(d, 3, perfect);
        check_eq(d, 2, "all-accepted passes drive 1 -> 2");
        d = step(d, 3, perfect);
        check_eq(d, 3, "all-accepted passes drive 2 -> 3");
        for (int i = 0; i < 6; ++i) {
            d = step(d, 3, perfect);
            check_eq(d, 3, "all-accepted passes hold at the ceiling, never above");
        }
    }

    // (b) Mostly-rejected passes fall 3 -> 2 -> 1 and hold, never below the floor.
    {
        const std::vector<Pass> poor(8, Pass{2, 0});
        int d = 3;
        d = step(d, 3, poor);
        check_eq(d, 2, "mostly-rejected passes drive 3 -> 2");
        d = step(d, 3, poor);
        check_eq(d, 1, "mostly-rejected passes drive 2 -> 1");
        for (int i = 0; i < 6; ++i) {
            d = step(d, 3, poor);
            check_eq(d, 1, "mostly-rejected passes hold at the floor, never below");
        }
    }

    // (c) A single-row pass is recorded.  Enough accepted one-row passes lift the depth off 1: this is the case
    //     the old `proposed < 2` early return skipped, so the controller could never climb back.
    {
        const std::vector<Pass> ones(8, Pass{1, 1});
        int d = 1;
        d = step(d, 3, ones);
        check_eq(d, 2, "accepted single-row passes lift the depth off 1");
        d = step(d, 3, ones);
        check_eq(d, 3, "and go on to the ceiling");
        // A window of single-row passes that keeps none falls: a skipped one-row pass would hold at 3 instead.
        const std::vector<Pass> miss(8, Pass{1, 0});
        check_eq(step(3, 3, miss), 2, "one-row misses are counted and fall");
    }

    // (d) The owner's mixed pattern, reproduced by the outcomes that imply each step: rise on a kept pass, fall
    //     on a missed one, hold inside the hysteresis band.  The depth never leaves [1, 3].
    {
        const int pattern[] = {1, 2, 1, 2, 3, 2, 3, 3, 2, 1, 2, 2, 2, 2, 1, 1, 1,
                               1, 1, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 1, 1, 2, 2};
        int d = pattern[0];
        for (std::size_t i = 1; i < sizeof(pattern) / sizeof(pattern[0]); ++i) {
            const int want = pattern[i];
            std::vector<Pass> history;
            if (want > d) history.push_back(Pass{2, 2});          // a kept pass: rise by one
            else if (want < d) history.push_back(Pass{2, 0});     // a missed pass: fall by one
            else history.push_back(Pass{3, 2});                   // 0.667: inside the band, hold
            d = step(d, 3, history);
            check_eq(d, want, "the mixed workload reproduces the next depth");
            check(d >= 1 && d <= 3, "the mixed workload never leaves [1, 3]");
        }
    }

    // The experiment ceiling and the floor: a depth already at or above the ceiling is clamped to it, and the
    // floor of 1 always holds.
    check_eq(step(3, 2, std::vector<Pass>(4, Pass{2, 2})), 2, "a depth above the ceiling is clamped to it");
    check_eq(step(1, 8, std::vector<Pass>(4, Pass{2, 0})), 1, "the floor of 1 always holds");

    // The engine records one-row passes: the old guard is gone and the pure decision is the one it calls.
    const std::string decode = read_source("runtime/engine/decode.cpp");
    check(!decode.empty(), "the draft controller source is readable");
    check(!has(decode, "proposed < 2"), "note_pass_rows no longer skips a one-row pass");
    check(has(decode, "qwen4_next_depth("), "note_pass_rows asks the pure decision");
    check(has(decode, "HYPER_QWEN4_DRAFT_MAX"), "the experiment ceiling is read from its own variable");

    return hyper::test::report("qwen4_draft_depth_test");
}
