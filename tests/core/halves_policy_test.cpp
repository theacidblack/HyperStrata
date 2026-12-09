// tests/core/halves_policy_test.cpp - when the window's two halves may run.
//
// The env arm HYPER_WINDOW_HALVES used to be read by presence, so "=0" turned the halves on.  The
// halves write their gated delta state in enqueue order, so on Qwen4 a greedy answer repeated.
// The law now: the value decides, and an arch that refuses (window_halves() == false) is never
// forced into the halves.  A revert to getenv() != nullptr fails here.
#include "runtime/halves_policy.hpp"

#include "../lib/check.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::env_flag_on;
using hyper::halves_forced;

void set_var(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

void clear_var(const char* key) {
#if defined(_WIN32)
    _putenv_s(key, "");   // an empty value removes the variable on Windows
#else
    unsetenv(key);
#endif
}

// The call site is part of the law: the engine must ask the policy, not the environment.
std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    const char* arm = "HYPER_WINDOW_HALVES";
    clear_var(arm);

    // 1. The value, not presence.  Every spelling the engine documents, and the traps around it.
    check(!env_flag_on(arm), "an unset arm is off");
    set_var(arm, "");
    check(!env_flag_on(arm), "an empty arm is off");
    set_var(arm, "0");
    check(!env_flag_on(arm), "=0 is off");
    set_var(arm, "false");
    check(!env_flag_on(arm), "=false is off");
    set_var(arm, "no");
    check(!env_flag_on(arm), "=no is off");
    set_var(arm, "1");
    check(env_flag_on(arm), "=1 is on");
    set_var(arm, "ON");
    check(env_flag_on(arm), "=ON is on");
    set_var(arm, "True");
    check(env_flag_on(arm), "=True is on");
    set_var(arm, "1 ");
    check(!env_flag_on(arm), "trailing garbage is not a true value");

    // 2. The arch's refusal is final.  Qwen4 answers false, so no arm value brings the halves back.
    set_var(arm, "1");
    check(halves_forced(true), "an arch that allows the halves takes =1");
    check(!halves_forced(false), "an arch that refuses is not forced by =1");
    set_var(arm, "0");
    check(!halves_forced(true), "=0 leaves an allowing arch whole");
    check(!halves_forced(false), "=0 leaves a refusing arch whole");
    clear_var(arm);
    check(!halves_forced(true), "unset leaves an allowing arch whole");

    // 3. The engine asks this policy.  A return to the presence check is the bug, not a style change.
    // The decode call site moved to runtime/engine/decode.cpp when runtime/engine.cpp was split (2026-12-09).
    const std::string engine = read_file(HYPER_SOURCE_DIR "/src/hyper/arch/qwen4/runtime/engine/decode.cpp");
    check(!engine.empty(), "engine/decode.cpp is readable");
    check(engine.find("halves_forced(window_halves())") != std::string::npos,
          "engine/decode.cpp asks halves_forced(window_halves())");
    check(engine.find("getenv(\"HYPER_WINDOW_HALVES\")") == std::string::npos,
          "engine/decode.cpp no longer reads HYPER_WINDOW_HALVES itself");

    clear_var(arm);
    return hyper::test::report("halves_policy_test");
}
