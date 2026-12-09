// tests/core/read_policy_test.cpp - how a prompt read keeps its residual rows.
//
// A four-stream family (Qwen4's hyper-connections) used to take the two-call host path for any read
// longer than two calls: 32.2 GB of PCIe for a 12k prompt against about 8 GB for one stream.  The
// grouped path keeps a group's rows on the card.  This pins the rule, including the control arm.
#include "runtime/read_policy.hpp"

#include "../lib/check.hpp"

#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::prefill_uses_groups;

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    // 1. A multi-stream family with more calls than the ring holds takes the grouped path.
    check(prefill_uses_groups(0, 4, 12, false), "four streams, twelve calls: grouped");
    check(prefill_uses_groups(0, 4, 3, false), "four streams, three calls: grouped");
    check(!prefill_uses_groups(0, 4, 2, false), "four streams, two calls: the ring holds them");
    check(!prefill_uses_groups(0, 4, 1, false), "one call: the ring holds it");

    // 2. One stream keeps the read it had, so every other family is unchanged.
    check(!prefill_uses_groups(0, 1, 12, false), "one stream, twelve calls: unchanged");
    check(!prefill_uses_groups(0, 1, 100, false), "one stream, a long read: unchanged");

    // 3. A family with carry rows always grouped, and still does.
    check(prefill_uses_groups(1, 1, 12, false), "carry rows: grouped");
    check(prefill_uses_groups(1, 4, 12, false), "carry rows and streams: grouped");

    // 4. The control arm wins over every case, so a same-binary A/B can force the old host path.
    check(!prefill_uses_groups(0, 4, 12, true), "the control arm forces the host path");
    check(!prefill_uses_groups(1, 1, 12, true), "the control arm forces it even with carry rows");

    // 5. The engine asks this rule, and the arm's name is the one the log documents.
    // The prompt read moved to runtime/engine/prompt.cpp when runtime/engine.cpp was split (2026-12-09).
    const std::string engine = read_file(HYPER_SOURCE_DIR "/src/hyper/arch/qwen4/runtime/engine/prompt.cpp");
    check(!engine.empty(), "engine/prompt.cpp is readable");
    check(engine.find("prefill_uses_groups(carry_rows(), streams(), n_calls, forced_host)") != std::string::npos,
          "engine/prompt.cpp asks prefill_uses_groups");
    check(engine.find("HYPER_PREFILL_HOST_RESIDUAL") != std::string::npos,
          "engine/prompt.cpp names the control arm");

    return hyper::test::report("read_policy_test");
}
