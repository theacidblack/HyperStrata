// tests/engines/qwen4/host/activation_matrix_test.cpp - the conductor's activation wiring, on plain data.
//
// The expert brain's matrices are pure arithmetic and are already pinned on their own (tests/core/
// activation_test.cpp).  This file pins the wiring conductor.cpp puts around them:
//
//   1. one activation_pass_end() per token group: a group of N observations builds exactly one signature,
//      and it is the pass that pushes, not the layer;
//   2. a repeated pass fires is_loop() once: the conductor sets loop_cut() and prints the loop line once,
//      never a line a layer, and stays cut for the rest of the request;
//   3. HYPER_QWEN4_ACTIVATION=0 is the control arm: no signature, no loop, no line;
//   4. a finished request's fingerprint seeds the next request's preload depth, clamped to 1..4, for the
//      first pass only.
//
// What is not reachable here: Engine::propose_window() reads loop_cut() and returns 1, but it lives in
// runtime/engine/decode.cpp behind the whole Engine unit (model, KV, CUDA).  A host test cannot link it.
// This file pins the conductor's loop_cut() (the only input to that branch); the "returns 1" mapping is
// left to a live run.
#include "experts/brain/conductor.hpp"

#include "../../../lib/check.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

using hyper::expert_brain::Action;
using hyper::expert_brain::Conductor;
using hyper::expert_brain::Tick;

using hyper::test::check;
using hyper::test::check_eq;

int fd_of(std::FILE* f) {
#if defined(_WIN32)
    return _fileno(f);
#else
    return fileno(f);
#endif
}

// Redirect stderr for the scope, then read back whatever was printed.  The system temp file keeps the
// capture inside the session; nothing is written to the source tree.
struct StderrCapture {
    std::FILE* file = nullptr;
    int saved = -1;

    void begin() {
        std::fflush(stderr);
        file = std::tmpfile();
        if (!file) return;
        saved = fd_of(stderr);
#if defined(_WIN32)
        saved = _dup(saved);
        if (saved < 0) { std::fclose(file); file = nullptr; return; }
        _dup2(_fileno(file), _fileno(stderr));
#else
        saved = dup(saved);
        if (saved < 0) { std::fclose(file); file = nullptr; return; }
        dup2(fileno(file), fileno(stderr));
#endif
    }

    std::string end() {
        std::string out;
        if (!file || saved < 0) return out;
        std::fflush(stderr);
#if defined(_WIN32)
        _dup2(saved, _fileno(stderr));
        _close(saved);
#else
        dup2(saved, fileno(stderr));
        close(saved);
#endif
        saved = -1;
        std::rewind(file);
        char buf[512];
        std::size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, file)) > 0) out.append(buf, n);
        std::fclose(file);
        file = nullptr;
        return out;
    }
};

int count_of(const std::string& text, const std::string& part) {
    int n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

// HYPER_QWEN4_ACTIVATION is read once, in the Conductor constructor.  Set it before building the object.
void set_activation(const char* value) {
#if defined(_MSC_VER)
    _putenv_s("HYPER_QWEN4_ACTIVATION", value);
#else
    if (value && *value) setenv("HYPER_QWEN4_ACTIVATION", value, 1);
    else unsetenv("HYPER_QWEN4_ACTIVATION");
#endif
}

// One routed-layer decision point.  No views: the depth stays out of the way and the planner issues
// nothing, so only the activation branch moves.
int run_step(Conductor& c, const int* ids, int layer = 0, int n_views = 4) {
    Tick t;
    t.layer = layer;
    t.rows = 1;
    t.ids = ids;
    t.per_row = 2;
    t.views = nullptr;
    t.n_views = n_views;
    t.copy_ms = 0.146;
    t.layer_ms = 0.250;
    t.n_expert = 16;
    t.n_layer = 8;
    Action out[32];
    return c.step(t, out, 32);
}

// 1 + 2. One push a pass, one loop line a request.  A group of 4 observations ends one pass; the pass
// after it carries an identical signature, which is a loop at cosine 1.0.
void test_one_push_per_pass_and_one_line() {
    set_activation("");
    const int ids[] = {3, 7};

    Conductor c(8, 16);
    check(c.activation(), "activation is on when the flag is unset");

    StderrCapture cap;
    cap.begin();
    c.set_layer_cadence(4, 1);

    // Three observations do not make a token group, so no pass has ended and no signature exists.
    for (int i = 0; i < 3; ++i) run_step(c, ids);
    check_near(c.request_signature().norm(), 0.0, 0.0, "no signature before the group's last observation");

    // The fourth observation ends pass one: exactly one push, and one signature is now visible.
    run_step(c, ids);
    check(c.request_signature().norm() > 0.f, "the group's end builds one signature");
    check(!c.loop_cut(), "one push cannot be a loop");

    // Pass two is identical, so is_loop() fires: the conductor cuts and prints the line once.
    for (int i = 0; i < 4; ++i) run_step(c, ids);
    check(c.loop_cut(), "a repeated pass cuts the window");
    check(c.loop_risk() >= 0.995f, "the repeat score clears the loop threshold");

    // Two more identical passes: still cut, still one line, never a line a layer.
    for (int i = 0; i < 8; ++i) run_step(c, ids);
    const std::string printed = cap.end();

    check_eq(count_of(printed, "hyper: qwen4 loop risk"), 1, "the loop line prints once a request");
    check(c.loop_cut(), "the cut holds for the rest of the request");

    // The request boundary clears the cut and the signature.
    c.activation_request_end(0.9f, 2);
    check(!c.loop_cut(), "the request end clears the cut");
    check_near(c.request_signature().norm(), 0.0, 0.0, "the request end clears the signature");
}

// 3. The control arm: nothing built, nothing pushed, nothing printed.
void test_control_arm() {
    set_activation("0");
    Conductor c(8, 16);
    check(!c.activation(), "HYPER_QWEN4_ACTIVATION=0 turns the matrices off");

    const int ids[] = {5, 9};
    StderrCapture cap;
    cap.begin();
    c.set_layer_cadence(1, 1);
    for (int i = 0; i < 16; ++i) run_step(c, ids);
    const std::string printed = cap.end();

    check_near(c.request_signature().norm(), 0.0, 0.0, "the off arm builds no signature");
    check(!c.loop_cut(), "the off arm never cuts");
    check_eq(count_of(printed, "hyper: qwen4 loop risk"), 0, "the off arm prints no loop line");

    // off is read from three spellings; "1" and unset are on.
    set_activation("off");
    Conductor off(8, 16);
    check(!off.activation(), "HYPER_QWEN4_ACTIVATION=off is off");
    set_activation("1");
    Conductor on(8, 16);
    check(on.activation(), "HYPER_QWEN4_ACTIVATION=1 is on");
    set_activation("");
}

// 4. A finished request's fingerprint seeds the next request's depth, 1..4, first pass only.
void test_depth_seed() {
    set_activation("");
    const int ids[] = {2, 11};

    // copy 0.146 / layer 0.250 gives preload_depth 2 with no memory.
    Conductor fresh(8, 16);
    run_step(fresh, ids);
    check_eq(fresh.last_depth(), 2, "no memory: the depth comes from the hardware plan");

    Conductor c(8, 16);
    run_step(c, ids);
    check_eq(c.last_depth(), 2, "first request starts at the plan's depth");
    // The pass ended and the signature is stored, so the request can be remembered.
    check(c.request_signature().norm() > 0.f, "the pass left a fingerprint to remember");
    c.activation_request_end(0.9f, 4);

    // The next request's first pass matches the stored fingerprint and starts at its depth.
    run_step(c, ids);
    check_eq(c.last_depth(), 4, "a remembered request seeds the next request's depth");
    check(c.last_depth() >= 1 && c.last_depth() <= 4, "a seeded depth is inside 1..4");

    // Only the first pass is seeded: the second pass is back on the hardware plan.
    run_step(c, ids);
    check_eq(c.last_depth(), 2, "the seed applies to the first pass only");

    // A remembered depth of 0 is "unknown" and moves nothing.
    c.activation_request_end(0.9f, 0);
    run_step(c, ids);
    check_eq(c.last_depth(), 2, "a zero outcome depth seeds nothing");

    // An out-of-range depth is clamped into 1..4.
    Conductor hi(8, 16);
    run_step(hi, ids);
    check_eq(hi.last_depth(), 2, "control: plan depth before the clamp check");
    hi.activation_request_end(0.9f, 9);
    run_step(hi, ids);
    check_eq(hi.last_depth(), 4, "a stored depth above 4 clamps to 4");

    Conductor lo(8, 16);
    run_step(lo, ids);
    lo.activation_request_end(0.9f, -3);
    run_step(lo, ids);
    check_eq(lo.last_depth(), 2, "a negative stored depth is unknown and seeds nothing");
}

}  // namespace

int main() {
    test_one_push_per_pass_and_one_line();
    test_control_arm();
    test_depth_seed();
    return hyper::test::report("activation_matrix_test");
}
