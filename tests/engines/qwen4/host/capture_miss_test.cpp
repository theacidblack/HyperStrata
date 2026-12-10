// tests/engines/qwen4/host/capture_miss_test.cpp - what a decode guess waits, and why a miss withholds the capture.
//
// Two audit findings, one test.  A decode step's launches are submitted one by one because a whole-pass recording is
// withheld whenever an expert is not resident, and every draft guess takes full stream drains around its pick.
//
// The first is a real dependency, not an admission rule: a layer's experts are routed on the card only when every
// one of its experts has a VRAM slot (card_route_layer()), because the card picks the top 8 itself and reads each
// pick out of its slot table; a layer one expert short falls back to moe(), which copies the routing ids to the
// host and waits for them and computes the missing experts on the CPU, and no captured graph can hold that.  So
// the whole-pass condition must still carry the residency test (graphs.cpp:644-647 today).
//
// The HYPER_QWEN4_CAPTURE_MISS report arm is gone from graphs.cpp (removed by 2026-12-10).  Its report-only role
// is now the HYPER_QWEN4_GRAPH_SPLIT block at graphs.cpp:649-677, whose comment (line 669) names the CAPTURE_MISS
// precedent: it can only narrow `whole` to the single capture (line 667), and plan() returns kSingle on every
// branch today (graph_split.hpp:74-109).
//
// The second is a wait: the pick writes h_guess_ on the compute stream and the host reads it, so the guess is
// waited on the whole stream.  The qwen4_mark_guess/qwen4_wait_guess event helpers are gone; draft()
// (decode.cpp:1173-1205 today) drains before draft_step() under a guard rule and again after the pick.
//
// Host only: the engine sources are read as text.  No card, no driver, no model.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

// The body of a function, from its definition to `end`; empty when either marker is missing.
std::string body(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

int count_of(const std::string& text, const std::string& what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

// `after` appears somewhere past `before` in `text`.
bool ordered(const std::string& text, const std::string& before, const std::string& after) {
    const size_t a = text.find(before);
    if (a == std::string::npos) return false;
    return text.find(after, a + before.size()) != std::string::npos;
}

}  // namespace

int main() {
    std::printf("capture_miss_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path engine = dev / "src/hyper/arch/qwen4/runtime/engine";

    std::string decode, graphs, defaults, graph_split;
    check(read_file(engine / "decode.cpp", decode), "decode.cpp is readable");
    check(read_file(engine / "graphs.cpp", graphs), "graphs.cpp is readable");
    check(read_file(engine / "graph_split.hpp", graph_split), "graph_split.hpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/runtime/cli/defaults.hpp", defaults), "defaults.hpp is readable");
    if (decode.empty() || graphs.empty() || defaults.empty() || graph_split.empty()) {
        std::printf("capture_miss_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // The old flag is gone (2026-12-10): graphs.cpp no longer contains capture_miss_on(), its env name, or the
    // shared default's return.  Its report-only successor is the graph-split arm: one bool constant, compiled
    // off, one cached environment read, and the off spellings, all in graph_split.hpp today.
    check(has(graph_split, "inline constexpr bool kGraphSplitDefault = false;"),
          "kGraphSplitDefault is one bool constant, off, in runtime/engine/graph_split.hpp");
    check(has(graphs, "if (qwen4::graph_split::armed()) {"),
          "graphs.cpp asks the graph-split arm at the whole-pass decision");
    check(has(graph_split, "HYPER_QWEN4_GRAPH_SPLIT"), "the successor arm reads HYPER_QWEN4_GRAPH_SPLIT");
    check(has(graph_split, "\"0\"") && has(graph_split, "\"off\"") && has(graph_split, "\"no\""),
          "=0 (and off/no) disarms the successor arm");
    check(has(graph_split, "inline bool armed()"), "the successor arm is read once through one function");
    check(!has(graphs, "bool capture_miss_on()") && !has(graphs, "HYPER_QWEN4_CAPTURE_MISS"),
          "capture_miss_on() and HYPER_QWEN4_CAPTURE_MISS are gone from graphs.cpp");
    check(!has(graphs, "return cli::kEnvCaptureMissDefault;"),
          "graphs.cpp no longer takes the capture-miss compiled default");

    // The whole pass still requires every MoE layer to have routed on the card, which is residency: the card picks
    // its own experts and reads them out of their slots, so a missing one cannot be chosen there.
    check(has(graphs, "bool whole = card && replay && !looped && !card_learn_now_;"),
          "the whole-pass condition is the one the audit found");
    check(has(graphs, "whole = L.fixed && (!L.moe || L.card == 1);"),
          "the whole-pass loop still tests each layer's card routing (residency)");
    check(has(graphs, "L.card == 1"), "the residency test is the real dependency and is not removed");

    // The successor arm cannot lift it either: it only narrows `whole` to the single capture (graphs.cpp:667
    // today), and reports the blocker once a thread when it has one (graphs.cpp:670-674).  The whole-pass
    // assignment above is unchanged, with no arm in it.
    check(has(graphs, "whole = whole && split.cut == qwen4::graph_split::Cut::kSingle;"),
          "the arm only narrows whole to the single capture, it never enables one");
    check(has(graphs, "if (split.blocker[0] !=") && has(graphs, "hyper: qwen4 graph split: single, blocker: %s"),
          "the arm reports a still-single pass once, naming its blocker");

    // The guess's wait today (2026-12-10): the mark/wait event helpers are gone from decode.cpp, and draft()
    // takes two full drains a guess (decode.cpp:1191-1192 and 1198 today).  The pre-step drain is the guarded
    // one: draft_pre_drain_skippable (runtime/draft_sync.hpp:20-24) skips it only when the guard is armed,
    // cover() moved nothing, and no read is in flight.  The post-pick drain is unconditional.
    // The markers sit inside lines, so a CRLF source and an LF source both find them.
    const std::string draft = body(decode, "int32_t Engine::draft(int32_t token", "}  // namespace hyper");
    check(!draft.empty(), "draft() is found");
    check(has(draft, "if (!draft_pre_drain_skippable(draft_sync_guard_, cover_moved_, read_active_))"),
          "the pre-guess drain runs unless the guard rule skips it");
    check(count_of(draft, "cudaStreamSynchronize(cs(st_)), \"draft\"") == 2,
          "two full drains a guess: the guarded pre-step one and the post-pick one");
    check(ordered(draft, "if (!draft_pre_drain_skippable(draft_sync_guard_, cover_moved_, read_active_))",
                         "draft_step(token, i);"),
          "the guarded drain orders cover() before the guess's step");
    check(ordered(draft, "qwen4::mtp_draft_pick(", "ck(cudaStreamSynchronize(cs(st_)), \"draft\");"),
          "the host drains the pick's stream before it reads h_guess_");
    check(ordered(draft, "qwen4::mtp_draft_pick(", "*prob = h_guess_->prob;"),
          "the probability is read after the pick");
    check(has(draft, "*prob = h_guess_->prob;"), "the host still reads the guess the card wrote");
    check(!has(decode, "qwen4_mark_guess") && !has(decode, "qwen4_wait_guess"),
          "the guess event helpers are gone from decode.cpp");

    // No event helper remains to pin: the two drains above are the whole wait, so there is no marker body
    // to keep drain-free and no event wait to keep card-local.

    std::printf("capture_miss_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
