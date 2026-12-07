// src/core/logit_guard_test.cpp - a non-finite logits row must be refused, and a finite token left behind.
#include "strata/core/logit_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "logit_guard_test: %s\n", what);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using namespace strata::core;

    // Poison is NaN or +inf.  -inf is a banned token, and a finite value is ordinary.
    check(logit_unusable(kNaN), "NaN is poison");
    check(logit_unusable(kInf), "+inf is poison");
    check(!logit_unusable(-kInf), "-inf is a banned token, not poison");
    check(!logit_unusable(0.0f) && !logit_unusable(-3.5f), "finite values are ordinary");

    // A list is unusable when it is empty, its head is not finite, or a NaN/+inf hides anywhere in it.
    const float normal[] = {3.0f, 2.0f, 1.0f};
    const float banned_tail[] = {3.0f, 1.0f, -kInf};
    const float nan_head[] = {kNaN, 2.0f, 1.0f};
    const float inf_tail[] = {3.0f, kInf, 1.0f};
    const float all_banned[] = {-kInf, -kInf};
    check(!list_unusable(normal, 3), "a finite list is usable");
    check(!list_unusable(banned_tail, 3), "a -inf below a finite head is usable");
    check(list_unusable(nan_head, 3), "a NaN head is unusable");
    check(list_unusable(inf_tail, 3), "a +inf in the list is unusable");
    check(list_unusable(all_banned, 2), "an all -inf list is unusable");
    check(list_unusable(normal, 0) && list_unusable(nullptr, 3), "an empty list is unusable");

    // A very small temperature can turn a finite logit into +inf after the list was checked.  The scaled list is
    // the one the normaliser sees, and it must be refused too (main.cpp checks it a second time after scaling).
    volatile float tiny = 1e-8f;   // volatile: not folded into a build-time divide
    float scaled_overflow[] = {1e38f / tiny, 0.0f};
    check(std::isinf(scaled_overflow[0]) && list_unusable(scaled_overflow, 2),
          "a finite logit that overflows the temperature scale is unusable");

    // The fallback is the lowest-index finite maximum, and 0 only when nothing is finite.
    const float a[] = {1.0f, 3.0f, 3.0f};
    check(finite_argmax(a, 3) == 1, "ties keep the lower index");
    const float b[] = {1.0f, kNaN, 3.0f};
    check(finite_argmax(b, 3) == 2, "a NaN is skipped");
    const float c[] = {kNaN, kInf};
    check(finite_argmax(c, 2) == 0, "no finite value reads as 0");
    const float d[] = {-kInf, -kInf};
    check(finite_argmax(d, 2) == 0, "all -inf reads as 0");

    std::puts("logit_guard_test: passed");
    return 0;
}
