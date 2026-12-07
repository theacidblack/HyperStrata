// src/hyper/shell/dispatch_test.cpp - the shell's one table: every GGUF architecture
// string and every --arch name reaches exactly one container, and an unknown string
// reaches none. Header-only; no card and no model file.

#include "dispatch.hpp"

#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

void expect(const char* arch, const char* want) {
    const char* got = strata::shell::family_for(arch);
    const bool ok = want == nullptr ? got == nullptr : (got != nullptr && std::strcmp(got, want) == 0);
    if (!ok) {
        std::fprintf(stderr, "dispatch: '%s' -> '%s', wanted '%s'\n", arch, got ? got : "(null)",
                     want ? want : "(null)");
        ++failures;
    }
}

}  // namespace

int main() {
    // Qwen3.6: the file strings and the container name.
    expect("qwen35moe", "qwen35");
    expect("clover_moe", "qwen35");
    expect("tiel36", "qwen35");
    expect("qwen36", "qwen35");
    expect("qwen35", "qwen35");
    // Flint.
    expect("flint", "flint");
    // Inkling 2: both file layouts.
    expect("inkling2", "inkling2");
    expect("inkling2_loop", "inkling2");
    // Qwen4.
    expect("qwen4exp", "qwen4");
    expect("qwen4", "qwen4");
    // Nothing else is claimed.
    expect("", nullptr);
    expect("llama", nullptr);
    expect("qwen2", nullptr);
    expect("flint2", nullptr);
    expect("inkling3", nullptr);

    if (failures != 0) {
        std::fprintf(stderr, "dispatch_test: %d failure(s)\n", failures);
        return 1;
    }
    return 0;
}
