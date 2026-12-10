// tests/engines/qwen4/host/step_drain_test.cpp - the decode step's three drains.
//
// The measured decode step was 30 ms and 41.4 t/s.  An audit found three waits that drained work the
// next stage does not need: draft_rows_of() waited the previous host embed copy, step() re-drained what
// draft_many() had just drained, and keep_step() drained its own copies before follow().  The arm
// HYPER_QWEN4_STEP_DRAIN replaces each with an event or a buffer of its own; =0 restores today's three
// full drains byte for byte.  This test fails when the arm is removed, when a replacement wait is
// dropped, or when the default stops being on.
//
// Host only: the two engine sources are read as text.  No card, no driver, no model.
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

}  // namespace

int main() {
    std::printf("step_drain_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path engine = dev / "src/hyper/arch/qwen4/runtime/engine";

    std::string decode, graphs, defaults;
    check(read_file(engine / "decode.cpp", decode), "decode.cpp is readable");
    check(read_file(engine / "graphs.cpp", graphs), "graphs.cpp is readable");
    check(read_file(dev / "src/hyper/arch/qwen4/runtime/cli/defaults.hpp", defaults), "defaults.hpp is readable");
    if (decode.empty() || graphs.empty() || defaults.empty()) {
        std::printf("step_drain_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // The arm: one compiled constant, default on, one environment read, and the =0 control.
    check(has(defaults, "kEnvStepDrainDefault = true;"),
          "kEnvStepDrainDefault is one bool constant, on, in runtime/cli/defaults.hpp");
    check(has(decode, "return cli::kEnvStepDrainDefault;"), "decode.cpp takes the shared compiled default");
    check(has(decode, "HYPER_QWEN4_STEP_DRAIN"), "the arm reads HYPER_QWEN4_STEP_DRAIN");
    check(has(decode, "\"0\"") && has(decode, "\"off\"") && has(decode, "\"no\""),
          "=0 (and off/no) restores the old drains");
    check(has(decode, "bool qwen4_step_drain_on()"), "the arm is read once through one function");

    // 1. draft_rows_of(): its own doubled host rows, each with an event, not ev_hr_.
    const std::string draft = body(decode, "void Engine::draft_rows_of(", "void Engine::draft_many(");
    check(!draft.empty(), "draft_rows_of() is found");
    check(has(draft, "DraftHostRows& host = draft_host_rows();"),
          "draft rows use the doubled host buffer");
    check(has(draft, "ck(cudaEventSynchronize(host.ev[slot]), \"embed\");"),
          "a call waits only its own buffer's event");
    check(has(draft, "ck(cudaEventRecord(rows_ev, cs(st_)), \"embed\");"),
          "the buffer's event is recorded after its copy");
    check(has(draft, "if (step_drain)") && has(draft, "} else if (!ev_hr_)"),
          "the control arm keeps h_r_ and ev_hr_");

    // 2. step(): the entry drain is an event wait when a draft block's drain went before it.
    const std::string step = body(graphs, "void Engine::step(const int* seqs", "void Engine::eval(");
    check(!step.empty(), "step() is found");
    check(has(step, "if (!qwen4_step_drain_on() || !guesses || !qwen4_wait_drained())"),
          "the step entry sync is guarded by the arm and the completion event");
    check(has(step, "ck(cudaStreamSynchronize(cs(st_)), \"step\");"),
          "the full step drain still exists as the fallback");
    check(has(step, "qwen4_mark_drained(cs(st_));"), "a finished step marks its completion");

    // 3. keep_step(): follow() is ordered by an event, and the copies are behind it.
    const std::string keep = body(decode, "void Engine::keep_step(", "// The draft block over rows");
    check(!keep.empty(), "keep_step() is found");
    check(has(keep, "qwen4_wait_drained()"), "keep_step waits the completion event");
    check(has(keep, "qwen4_mark_drained(cs(st_));"), "keep_step marks its copies for the next step");
    check(has(keep, "else ck(cudaStreamSynchronize(cs(st_)), \"keep_step\");"),
          "the full keep_step drain stays as the control fallback");

    std::printf("step_drain_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
