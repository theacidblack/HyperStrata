// tests/engines/qwen4/host/stage_chunk_plan_test.cpp - the prompt chunk's staging plan.
//
// The owner's log of 2026-12-09 puts a fresh 16,384-row prompt at 532 t/s against the 2,000 bar: 16,384
// rows in 30,800 ms.  The chunk's expert set does not change inside a chunk, because the expert cache
// is frozen for the whole read, so HYPER_QWEN4_PREFILL_STAGE builds every layer's misses once, before
// the chunk runs its first row, and each layer's copy comes out of that plan (stage_read_start() in
// runtime/engine/stage.cpp) instead of a per-layer ask/copy/join.  It moves the same experts, the
// same bytes, through the same stage() call.  =0 restores today's per-layer plan_ahead() byte for
// byte.  Host only: the rule lives in stage.cpp and the call order in prompt.cpp, so this pins both
// in the source, and fails when the plan, its call site, or its control arm is reverted.
#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_has;
using hyper::test::report;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The body of a member function, from its definition to the next top-level definition.
std::string body_of(const std::string& src, const std::string& head, const std::string& next) {
    const size_t at = src.find(head);
    if (at == std::string::npos) return {};
    const size_t end = src.find(next, at + head.size());
    return end == std::string::npos ? std::string() : src.substr(at, end - at);
}

}  // namespace

int main() {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "engine";
    const std::string stage = read_source(engine / "stage.cpp");
    const std::string prompt = read_source(engine / "prompt.cpp");
    check(!stage.empty(), "source: stage.cpp is readable");
    check(!prompt.empty(), "source: prompt.cpp is readable");

    // The flag: read once (a function-local static), on by default, 0 the control arm.
    check_has(stage, "HYPER_QWEN4_PREFILL_STAGE", "the flag is read");
    check_has(stage, "static const bool on", "the flag is read once");
    check_has(stage, "cli::kEnvPrefillStageDefault", "default on, 0 turns it off");

    // The plan is built in stage_read_start(), before the chunk's first copy is queued.
    const std::string start = body_of(stage, "void Engine::stage_read_start", "void Engine::stage_read_next");
    check(!start.empty(), "source: stage_read_start() is present");
    check_has(start, "t_chunk_plan.first = il", "the plan starts at the chunk's first layer");
    check_has(start, "t_chunk_plan.last = std::min(hi_,", "the plan covers every layer the read runs");
    check_has(start, "plan_ahead(P, jl);", "every layer's misses are computed in the plan");
    check_has(start, "set.assign(P.ahead.begin(), P.ahead.end());", "the plan holds each layer's set");
    // The plan is a loop over the layers, and it stands before this chunk's first queue.
    const size_t built = start.find("for (size_t j = 0; j < count; ++j)");
    const size_t queued = start.find("stage_read_queue(il, stage_layer(il), n);");
    check(built != std::string::npos, "the plan walks the chunk's layers");
    check(queued != std::string::npos, "the first copy is queued after the plan");
    check(built < queued, "the plan is issued before the chunk's first copy");

    // A layer's copy is taken from the plan, not recomputed; arm 0 keeps today's plan_ahead().
    const std::string queue = body_of(stage, "void Engine::stage_read_queue", "// The read's first layer");
    check_has(queue, "if (plan_has(t_chunk_plan, il)) L.ahead = t_chunk_plan.sets[",
              "a planned layer takes its misses from the plan");
    check_has(queue, "else plan_ahead(L, il);", "a layer outside the plan, or arm 0, recomputes as before");
    check_has(queue, "stage(layers_[(size_t) il], ids.data(),", "the copy still moves the layer's own set");
    check_has(queue, "std::vector<int32_t> ids(L.ahead.begin(), L.ahead.end());",
              "the same experts travel, whatever filled L.ahead");

    // Arm 0 leaves no plan behind: stage_read_start's else branch clears it.
    check_has(start, "t_chunk_plan.first = -1;", "arm 0 clears the plan");

    // The plan is built before the layer loop runs the chunk's first row: prompt.cpp hands the plan
    // to stage_read_start() at the group's start, above the turn loop that runs layer().
    const size_t grouped = prompt.find("if (grouped_read) {");
    check(grouped != std::string::npos, "source: the grouped read is present");
    const size_t plan_at = prompt.find("stage_read_start(lo_,", grouped == std::string::npos ? 0 : grouped);
    const size_t layer_at = prompt.find("layer(il, call.m);", grouped == std::string::npos ? 0 : grouped);
    check(plan_at != std::string::npos, "prompt.cpp calls stage_read_start() for the chunk");
    check(layer_at != std::string::npos, "prompt.cpp runs the chunk's layers");
    check(plan_at < layer_at, "the chunk's plan is issued before the layer's first product");

    return report("stage_chunk_plan_test");
}
