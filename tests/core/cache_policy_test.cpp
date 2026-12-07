// tests/core/cache_policy_test.cpp - the conversation cache's answer-end checkpoint defaults on.
//
// The checkpoint is what lets the next turn resume from the answer it just received.  Off, every
// turn re-reads the previous answer: 0.6 s per 500 tokens at 835 t/s.  The default is on, and only
// an explicit false value turns it off for a same-binary A/B.
#include "cache/cache_policy.hpp"

#include "../lib/check.hpp"

namespace {

using strata::test::check;
using strata::poly::cache_after_answer_enabled;

}  // namespace

int main() {
    check(cache_after_answer_enabled(nullptr), "unset is on");
    check(cache_after_answer_enabled(""), "an empty value is on");
    check(cache_after_answer_enabled("1"), "=1 is on");
    check(cache_after_answer_enabled("on"), "=on is on");
    check(cache_after_answer_enabled("TRUE"), "=TRUE is on");
    check(!cache_after_answer_enabled("0"), "=0 is off");
    check(!cache_after_answer_enabled("off"), "=off is off");
    check(!cache_after_answer_enabled("False"), "=False is off");
    check(!cache_after_answer_enabled("no"), "=no is off");
    return strata::test::report("cache_policy_test");
}
