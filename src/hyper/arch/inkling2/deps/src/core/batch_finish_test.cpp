// src/core/batch_finish_test.cpp - a batch slot's finish reason, with a non-finite row ahead of every other.
#include "strata/core/batch_finish.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "batch_finish_test: %s\n", what);
        std::exit(1);
    }
}

bool is(const char* got, const char* want) {
    return want == nullptr ? got == nullptr : got != nullptr && std::strcmp(got, want) == 0;
}
}  // namespace

int main() {
    using strata::core::batch_finish;
    // A non-finite row wins over every clean reason: the answer did not end, it failed, and its state is dropped.
    check(is(batch_finish(true, true, true, 99, 99, false), "nonfinite"), "nonfinite wins over eos, cancel and length");
    check(is(batch_finish(true, false, false, 0, 99, true), "nonfinite"), "nonfinite alone ends the slot");
    // The ordinary order.
    check(is(batch_finish(false, true, false, 1, 99, true), "stop"), "an eos ends as stop");
    check(is(batch_finish(false, false, true, 1, 99, true), "cancel"), "a stop request ends as cancel");
    check(is(batch_finish(false, false, false, 99, 99, true), "length"), "the length bar ends as length");
    check(is(batch_finish(false, false, false, 1, 99, false), "length"), "no room for the next token ends as length");
    check(is(batch_finish(false, false, false, 1, 99, true), nullptr), "a slot with room goes on");
    std::puts("batch_finish_test: passed");
    return 0;
}
