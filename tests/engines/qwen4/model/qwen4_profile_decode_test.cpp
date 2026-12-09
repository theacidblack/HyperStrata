// tests/engines/qwen4/model/qwen4_profile_decode_test.cpp - the Qwen4 decode profile's laws.
//
// Decode had no per-stage clock: the prompt profile only arms n >= 32.  This suite pins the one arming rule that
// adds 1..8-row calls, the bounded window's parser, the decode report line, and the wiring that keeps a graph
// capture off the stream while the window is armed (an event inside a capture is illegal).  Host-only: no card,
// no model.  Reverting the decode mode fails here, not only at a run.
#include "model/qwen4_profile.hpp"

#include "../../../lib/check.hpp"

#include <algorithm>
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
        std::fprintf(stderr, "qwen4_profile_decode_test: cannot open %s\n", (dir / name).string().c_str());
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

}  // namespace

int main() {
    using namespace hyper::qwen4;
    using hyper::test::check;
    using hyper::test::check_near;

    // 1. The gate.  "decode" is a non-zero value, so the existing gate arms it; "0" and a missing value do not.
    check(!profile_gate(nullptr) && !profile_gate("") && !profile_gate("0"), "decode is never armed by default");
    check(profile_gate("decode"), "HYPER_QWEN4_PROFILE=decode arms the profile");

    // 2. The one arming rule.  Prompt mode keeps exactly the old rule (n >= kProfileRows); decode mode adds the
    //    1..8-row call and nothing else; a spent window arms nothing.
    check(!profile_wants(false, false, false, false, 1), "off arms no call");
    check(!profile_wants(false, true, true, false, 1), "off arms no call even in all or decode mode");
    check(profile_wants(true, false, false, false, 31) == false, "prompt mode leaves a short call alone");
    check(profile_wants(true, false, false, false, 32), "prompt mode arms a prompt call");
    check(profile_wants(true, true, false, false, 1), "all mode arms every call");
    check(profile_wants(true, false, true, false, 1), "decode mode arms a one-row call");
    check(profile_wants(true, false, true, false, kDecodeRows), "decode mode arms the widest decode call");
    check(!profile_wants(true, false, true, false, kDecodeRows + 1), "decode mode leaves a wider call alone");
    check(!profile_wants(true, false, true, false, kProfileRows), "decode mode does not sample a prompt twice");
    check(!profile_wants(true, false, true, true, 1), "a spent decode window arms nothing");

    // 3. The bounded window.  A missing, empty, zero or non-numeric value keeps the default; a huge one is
    //    clamped, so a mistyped run cannot hold an unbounded sample count.
    check(decode_step_limit(nullptr) == kDecodeSteps, "an unset step count keeps the default");
    check(decode_step_limit("") == kDecodeSteps, "an empty step count keeps the default");
    check(decode_step_limit("0") == kDecodeSteps, "a zero step count keeps the default");
    check(decode_step_limit("many") == kDecodeSteps, "a non-numeric step count keeps the default");
    check(decode_step_limit("24x") == kDecodeSteps, "a trailing letter keeps the default");
    check(decode_step_limit("1") == 1, "one call is a legal window");
    check(decode_step_limit("64") == 64, "a step count is read");
    check(decode_step_limit("999999") == kDecodeStepsMax, "the window is clamped to its cap");

    // 4. The per-stage arithmetic.  Nearest rank over a sorted window; the total is the sum of the samples.
    std::vector<double> w{1.0, 4.0, 2.0, 3.0};
    std::sort(w.begin(), w.end());
    check_near(decode_percentile(w, 0.5), 2.0, 1e-12, "the middle is a sample the card took");
    check_near(decode_percentile(w, 0.9), 4.0, 1e-12, "the p90 is the window's own rank");
    check_near(decode_percentile({}, 0.5), 0.0, 1e-12, "an empty window has no middle");
    DecodeStage st;
    decode_summarize(w, st);
    check(st.n == 4, "the count is the calls that measured the stage");
    check_near(st.total_ms, 10.0, 1e-12, "the total is the sum of the samples");
    check_near(st.median_ms, 2.0, 1e-12, "the summarized middle matches");
    decode_summarize({}, st);
    check(st.n == 0 && st.total_ms == 0.0 && st.median_ms == 0.0, "an unmeasured stage stays zero");

    // 5. The report line.  Same PROFILE prefix and one line a stage as the prompt report, with a count, a
    //    middle, a p90 and a total, then the top-level sum against the observed wall.
    DecodeTally d;
    d.calls = 2;
    d.steps = kDecodeSteps;
    d.rows = 1;
    d.top_med_ms = 3.5;
    d.wall_med_ms = 5.25;
    decode_summarize({1.0, 2.0}, d.stages[stage_index(Stage::Gdn)]);
    decode_summarize({0.5, 0.75}, d.stages[stage_index(Stage::Idx)]);
    const std::string text = format_decode_report(d);
    check(has(text, "PROFILE decode calls=2 steps=24 rows=1"), "the report names the window");
    check(has(text, "gdn") && has(text, "n=2 median=1.000ms p90=2.000ms total=3.00ms"),
          "a stage line carries count, median, p90 and total");
    check(has(text, "idx"), "a nested bucket reports beside its parent");
    check(has(text, "sum") && has(text, "top=3.500ms/call") && has(text, "wall=5.250ms/call"),
          "the last line pairs the top-level sum with the wall per call");
    check(has(text, "PROFILE end"), "the report ends with its own marker");

    // 6. The wiring.  The engine drops graph capture while the window is armed, and the window's bound comes
    //    from its own variable; removing either must fail here as well as at a run.
    //    The engine split (2026-12-09): graph capture lives in runtime/engine/graphs.cpp.
    const std::string engine = read_source("runtime/engine/graphs.cpp");
    const std::string impl = read_source("model/qwen4_profile.cpp");
    check(!engine.empty() && !impl.empty(), "the profile wiring is readable");
    check(has(engine, "decode_armed()"), "the engine asks the profile before it records a graph");
    check(has(engine, "opt_.graphs && !prof_decode"), "the layer groups skip capture while the window is armed");
    check(has(impl, "HYPER_QWEN4_PROFILE_STEPS") && has(impl, "decode_step_limit("),
          "the window's bound is read from its own variable");
    check(has(impl, "decode_close_frame()") && has(impl, "flush_decode()"),
          "a decode call closes into the window and the window prints once");
    check(!has(impl, "on_ = true"), "the implementation never arms itself");

    return hyper::test::report("qwen4_profile_decode_test");
}
