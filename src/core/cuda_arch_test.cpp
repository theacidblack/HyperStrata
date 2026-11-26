// src/core/cuda_arch_test.cpp - the CUDA architecture rule (cuda_arch_runs), header-only, no GPU.
#include "strata/core/device.hpp"

#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void expect(bool got, bool want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "cuda_arch_test: FAIL %s: got %s, want %s\n", what, got ? "runs" : "no",
                 want ? "runs" : "no");
    ++failures;
}

bool runs(int card, std::vector<int> sass, std::vector<int> ptx) {
    return strata::core::cuda_arch_runs(card, sass, ptx);
}

}  // namespace

int main() {
    // SASS is compatible within one major version only, upward in the minor: sm_86 code runs on 8.6 and 8.9.
    expect(runs(86, {86}, {}), true, "sass 86 on 86");
    expect(runs(89, {86}, {}), true, "sass 86 on 89");
    expect(runs(86, {89}, {}), false, "sass 89 on 86");
    // A different major version is not compatible in either direction.  "75 on 86" means a 7.5 card against SASS
    // built for 86: CUDA's rule says no (same major only), so the expectation is false and the rule is not bent.
    expect(runs(75, {86}, {}), false, "sass 86 on 75");
    expect(runs(86, {61}, {}), false, "sass 61 on 86");
    expect(runs(86, {80}, {}), true, "sass 80 on 86");
    expect(runs(89, {120}, {}), false, "sass 120 on 89");
    // PTX is JIT-compiled by the driver, so any card at least as new can run it.
    expect(runs(120, {}, {86}), true, "ptx 86 on 120");
    expect(runs(86, {}, {90}), false, "ptx 90 on 86");
    // An empty build list is unknown, never "no".
    expect(runs(86, {}, {}), false, "empty lists");
    // A bare number reaches both lists; either one is enough.
    expect(runs(120, {86}, {86}), true, "sass+ptx 86 on 120");

    if (failures != 0) {
        std::fprintf(stderr, "cuda_arch_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("cuda_arch_test: all checks passed\n");
    return 0;
}
