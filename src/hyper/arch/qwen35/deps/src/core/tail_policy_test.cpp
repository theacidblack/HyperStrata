// src/core/tail_policy_test.cpp - the rule `--tail-skip auto` follows, pinned with no GPU.
//
// Reverting the policy to "drop at the configured place in every call" fails the prompt-read case and the heavy-weight
// case below.
#include "strata/core/tail_policy.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "tail_policy_test: %s\n", what);
        ++failures;
    }
}

strata::core::TailDrop call(bool auto_mode, int rows, int place, float share, int requested = 0) {
    strata::core::TailDrop d;
    d.auto_mode = auto_mode;
    d.rows = rows;
    d.place = place;
    d.share = share;
    d.requested = requested;
    return d;
}

}  // namespace

int main() {
    using strata::core::tail_drops;

    // Off: nothing is dropped, whatever the place.
    check(!tail_drops(call(false, 1, 7, 0.5f, 0)), "off must keep every expert");

    // A number is a place cap in every call, as before.
    check(tail_drops(call(false, 1, 2, 0.9f, 2)), "an explicit 2 drops place 2 in decode");
    check(tail_drops(call(false, 4096, 5, 0.9f, 2)), "an explicit 2 drops place 5 in a read too");
    check(!tail_drops(call(false, 1, 1, 0.9f, 2)), "an explicit 2 keeps place 1");

    // Auto: a prompt read is exact.
    check(!tail_drops(call(true, 4096, 7, 0.01f)), "auto must not drop in a prompt read");
    check(!tail_drops(call(true, 9, 7, 0.01f)), "auto must not drop in a call of 9 rows");

    // Auto: the router's first two choices always run, and a heavy weight is fetched.
    check(!tail_drops(call(true, 1, 0, 0.02f)), "auto must keep place 0");
    check(!tail_drops(call(true, 1, 1, 0.02f)), "auto must keep place 1");
    check(!tail_drops(call(true, 1, 3, 0.20f)), "auto must fetch an expert the router weighs");

    // Auto: a low place with a small share may go.
    check(tail_drops(call(true, 1, 2, 0.01f)), "auto may drop a light place-2 expert");
    check(tail_drops(call(true, 8, 7, 0.059f)), "auto may drop a light last place in a window");

    // The boundary is the declared share, not a guess.
    check(tail_drops(call(true, 1, 2, 0.0599f)), "under the share is droppable");
    check(!tail_drops(call(true, 1, 2, 0.06f)), "at the share is fetched");

    // An explicit cap still holds in auto mode (a run may ask for 2 even in a window).
    check(!tail_drops(call(true, 1, 1, 0.001f, 3)), "auto with a cap of 3 keeps place 1");
    check(tail_drops(call(true, 1, 3, 0.001f, 2)), "auto with a cap of 2 drops place 3");

    // One expert seen by several tokens: one token that keeps it keeps it for the call.  Both modes.
    {
        const int place[3] = {5, 0, 4};
        const float share[3] = {0.01f, 0.01f, 0.01f};
        const auto entry = [&](int i, int& p, float& s) { p = place[i]; s = share[i]; return true; };
        check(!strata::core::tail_drops_all(call(false, 1, 0, 0.f, 2), 3, entry),
              "a token at place 0 keeps the expert for the call");
        check(!strata::core::tail_drops_all(call(true, 1, 0, 0.f), 3, entry),
              "auto: a token at place 0 keeps the expert for the call");
    }
    {
        const int place[3] = {4, 5, 6};
        const float share[3] = {0.01f, 0.01f, 0.01f};
        const auto entry = [&](int i, int& p, float& s) { p = place[i]; s = share[i]; return true; };
        check(strata::core::tail_drops_all(call(false, 1, 0, 0.f, 2), 3, entry),
              "every token at place 2 or later drops the expert");
        check(strata::core::tail_drops_all(call(true, 1, 0, 0.f), 3, entry),
              "auto: every token light and low drops the expert");
    }
    {
        const int place[2] = {5, 5};
        const float share[2] = {0.02f, 0.20f};
        const auto entry = [&](int i, int& p, float& s) { p = place[i]; s = share[i]; return true; };
        check(!strata::core::tail_drops_all(call(true, 1, 0, 0.f), 2, entry),
              "auto: a token that weighs the expert high keeps it for the call");
    }
    {
        // Entries of other experts are skipped: this expert has none here, so nothing makes the call drop it.
        const auto entry = [](int, int&, float&) { return false; };
        check(!strata::core::tail_drops_all(call(false, 1, 0, 0.f, 2), 4, entry),
              "an expert with no entry in the call is not dropped");
    }

    if (failures == 0) std::printf("tail_policy_test: ok\n");
    return failures == 0 ? 0 : 1;
}
