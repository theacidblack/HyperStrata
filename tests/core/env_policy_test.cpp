// tests/core/env_policy_test.cpp - the default-on arms and their off switch.
//
// The router fence polls its event by default (a blocking wait that is not ready costs a scheduler
// quantum on Windows, once a layer).  The control arm is an explicit false value.  The same rule
// serves every default-on switch, so it is pinned here once.
#include "runtime/env_policy.hpp"

#include "../lib/check.hpp"

#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::flag_on_by_default;

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    check(flag_on_by_default(nullptr), "unset is on");
    check(flag_on_by_default(""), "an empty value is on");
    check(flag_on_by_default("1"), "=1 is on");
    check(flag_on_by_default("on"), "=on is on");
    check(flag_on_by_default("TRUE"), "=TRUE is on");
    check(flag_on_by_default("yes"), "an unexpected value is on");
    check(!flag_on_by_default("0"), "=0 is off");
    check(!flag_on_by_default("off"), "=off is off");
    check(!flag_on_by_default("False"), "=False is off");
    check(!flag_on_by_default("no"), "=no is off");

    // The fence asks this rule.  A revert to getenv() != nullptr would make =0 turn the spin on.
    // The router fence moved to runtime/engine/experts/moe.cpp when runtime/engine.cpp was split (2026-12-09).
    const std::string engine = read_file(HYPER_SOURCE_DIR "/src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp");
    check(!engine.empty(), "engine/experts/moe.cpp is readable");
    check(engine.find("static const bool router_spin = hyper::flag_on_by_default(std::getenv(\"HYPER_ROUTER_SPIN\"));") !=
              std::string::npos,
          "the router fence defaults the spin on");

    return hyper::test::report("env_policy_test");
}
