// tests/speed/qwen4_profile_test.cpp - the Qwen4 prefill profile's laws.
//
// The profile must never arm by itself, must measure only a prompt call, and must report the device time of
// each top-level stage so that one batch can rank the stages.  This suite is host-only: no card, no model.
// The last section reads the split model sources (block.cpp, qwen4.cpp) and qwen4_profile.cpp, so the
// wiring cannot silently disappear while the arithmetic here still passes.
#include "model/qwen4_profile.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

std::string read_source(const char* name) {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dir = here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4";
    std::ifstream in((dir / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "qwen4_profile_test: cannot open %s\n", (dir / name).string().c_str());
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

    // 1. The gate.  Unset, empty and "0" are off; any other value is on.  The profile never arms itself.
    check(!profile_gate(nullptr), "a missing HYPER_QWEN4_PROFILE is off");
    check(!profile_gate(""), "an empty HYPER_QWEN4_PROFILE is off");
    check(!profile_gate("0"), "HYPER_QWEN4_PROFILE=0 is off");
    check(profile_gate("1"), "HYPER_QWEN4_PROFILE=1 is on");
    check(profile_gate("all"), "HYPER_QWEN4_PROFILE=all is on");

    // 2. Every bucket has a name, and the names are unique: a report line can be read without a key.
    for (int i = 0; i < kStageCount; ++i) {
        const char* n = stage_name(static_cast<Stage>(i));
        check(n != nullptr && n[0] != '\0' && n[0] != '?', "every stage has a name");
        for (int j = 0; j < i; ++j)
            check(std::string(n) != stage_name(static_cast<Stage>(j)), "stage names are unique");
    }

    // 3. The top-level set.  The nested indexer, store, sparse and gate buckets are not top level, and the
    //    host-only PLE wall is not either: only the per-token kernels are the card's time.
    check(stage_top_level(Stage::HcAttn) && stage_top_level(Stage::Gdn) && stage_top_level(Stage::Attn),
          "the per-layer branches are top level");
    check(stage_top_level(Stage::PleKernels), "the PLE per-token kernels are top level");
    check(stage_top_level(Stage::ExpertGap) && stage_top_level(Stage::Tail), "the expert gap and tail are top level");
    check(!stage_top_level(Stage::Ple), "the PLE host wall is not the card's time");
    check(!stage_top_level(Stage::PleGather), "the gather is not top level");
    check(!stage_top_level(Stage::Idx) && !stage_top_level(Stage::Sparse) && !stage_top_level(Stage::Gate),
          "the buckets inside attention are not top level");

    // 4. The arithmetic.  A frame of known numbers must report the same numbers, and the idle gap is the
    //    device span minus the top-level stages, never negative.
    BatchTally b;
    b.rows = 1024;
    b.pos = 4096;
    b.wall_ms = 1250.0;
    b.dev_span_ms = 1200.0;
    b.stages[stage_index(Stage::Gdn)].add_dev(600.0);
    b.stages[stage_index(Stage::Attn)].add_dev(300.0);
    b.stages[stage_index(Stage::PleKernels)].add_dev(100.0);
    b.stages[stage_index(Stage::ExpertGap)].add_dev(200.0);
    b.stages[stage_index(Stage::Ple)].add_cpu(250.0);
    b.stages[stage_index(Stage::PleGather)].add_cpu(200.0);
    b.cached_rows = 470;
    b.staged_rows = 3350;
    b.staged_bytes = 3 << 20;
    b.ple_bytes = 45056;
    b.ple_pages = 11;
    check(b.dev_busy_ms() == 1200.0, "the top-level stages sum to the busy time");
    b.idle_ms = b.dev_span_ms > b.dev_busy_ms() ? b.dev_span_ms - b.dev_busy_ms() : 0.0;
    check(b.idle_ms == 0.0, "a fully busy span has no idle gap");
    check(b.pct_of_dev(600.0) == 50.0, "a stage's share is of the device span");
    check(b.pct_of_wall(250.0) == 20.0, "a host stage's share is of the wall");
    check_near(b.tokens_per_s(), 819.2, 1e-9, "tokens a second is rows over wall");

    const std::string text = format_report(b);
    check(has(text, "rows=1024") && has(text, "pos=4096"), "the report names the call");
    check(has(text, "tps=819.2"), "the report carries the rate");
    check(has(text, "gdn") && has(text, "50.0%"), "the report carries a stage and its device share");
    check(has(text, "ple_gather") && has(text, "20.0%"), "the report carries a host-only stage and its wall share");
    check(has(text, "cached_rows=470") && has(text, "staged_rows=3350") && has(text, "bytes=3145728"),
          "the report carries the expert counters");
    check(has(text, "bytes=45056") && has(text, "pages=11"), "the report carries the PLE counters");
    check(has(text, "PROFILE end"), "the report ends with its own marker");

    // 5. reset() clears every field, so two calls never merge.
    b.reset();
    check(b.rows == 0 && b.dev_span_ms == 0.0 && b.dev_busy_ms() == 0.0, "reset clears the frame");
    check(b.stages[stage_index(Stage::Gdn)].dev_ms == 0.0 && b.ple_bytes == 0, "reset clears the counters");

    // 6. The wiring.  Removing the scopes, the frame or the gate must fail here as well as at the link.
    // The model split (2026-12-09): the block forward scopes moved to model/block.cpp; the PLE scopes stay
    // in model/qwen4.cpp.
    const std::string trunk = read_source("model/block.cpp");
    const std::string unit = read_source("model/qwen4.cpp");
    const std::string impl = read_source("model/qwen4_profile.cpp");
    check(!trunk.empty() && !unit.empty() && !impl.empty(), "the profile sources are readable");
    check(has(trunk, "prof.add_call_rows(") && has(trunk, "prof.end_call("), "the unit opens and extends a frame");
    check(has(trunk, "Stage::Gdn") && has(trunk, "Stage::Attn") && has(trunk, "prof.head_done(") &&
              has(trunk, "prof.tail_begin("),
          "the unit scopes the branch and marks the expert gap");
    check(has(unit, "Stage::PleGather") && has(unit, "Stage::PleKernels"), "the unit scopes the PLE halves");
    check(has(trunk, "prof.set_experts(") && has(unit, "prof.add_ple("), "the unit hands the counters in");
    check(has(impl, "HYPER_QWEN4_PROFILE") && has(impl, "profile_gate("), "the implementation reads the gate");
    check(!has(impl, "on_ = true"), "the implementation never arms itself");
    check(has(impl, "wants(n)") || has(impl, "p.wants(n)"), "a scope asks the gate before it records");

    return hyper::test::report("qwen4_profile_test");
}
