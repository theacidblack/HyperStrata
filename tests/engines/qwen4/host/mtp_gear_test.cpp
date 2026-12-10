// tests/engines/qwen4/host/mtp_gear_test.cpp - the Qwen4 draft gearbox and the drafter's own sampler.
//
// Two laws.  (1) The adaptive draft depth is a gearbox on a 2-second clock (owner decision 2026-12-09, extended
// 2026-12-10): 1 -> 2 when the window's kept share says guessing pays, every step above 2 only when that share is
// high and the measured decode rate did not fall, one step down otherwise, ceiling 8 rows (the verify window).
// (2) The draft sampler uses the drafter's own
// min-p, top-p and temperature over the draft logits, never the target's sampling, and a draft under its min-p is
// dropped.  Host only: both rules are pure functions, and the engine's wiring is read as source.
#include "drafter/guesses.hpp"
#include "drafter/qwen4_mtp.hpp"

#include "../../../lib/check.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_has;
using hyper::test::check_eq;
using hyper::test::check_near;

std::string read_source(const char* name) {
    // host -> qwen4 -> engines -> tests -> dev, then the engine's own root.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev = here.parent_path().parent_path().parent_path().parent_path().parent_path();
    std::ifstream in((dev / "src" / "hyper" / "arch" / "qwen4" / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "mtp_gear_test: cannot open %s\n", name);
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::spec::draft_gear_tick;
    using hyper::qwen4::mtp_draft_pick_ref;

    // (a) The 1 -> 2 climb: a window that kept most of its rows earns the second gear.
    check_eq(draft_gear_tick(1, 3, 0.90, 50.0, 0.0), 2, "a paying window drives 1 -> 2");
    check_eq(draft_gear_tick(1, 3, 0.74, 50.0, 0.0), 1, "a window under the rise threshold holds at 1");

    // (b) 2 -> 3 is the rare upside gear: it needs a high kept share AND a rate that did not fall.
    check_eq(draft_gear_tick(2, 3, 0.90, 50.0, 49.0), 3, "a high share at a steady rate drives 2 -> 3");
    check_eq(draft_gear_tick(2, 3, 0.80, 50.0, 49.0), 2, "a share between rise and high holds at 2");
    check_eq(draft_gear_tick(2, 3, 0.90, 40.0, 50.0), 2, "a fall in decode rate blocks the 2 -> 3 climb");

    // (c) A gear steps down one at a time: acceptance that stopped paying, or a rate that fell under the upside gear.
    check_eq(draft_gear_tick(3, 3, 0.90, 40.0, 50.0), 2, "a rate fall drops 3 -> 2 the moment it is seen");
    check_eq(draft_gear_tick(3, 3, 0.50, 50.0, 50.0), 2, "poor acceptance drops 3 -> 2");
    check_eq(draft_gear_tick(2, 3, 0.50, 50.0, 50.0), 1, "poor acceptance drops 2 -> 1");
    check_eq(draft_gear_tick(1, 3, 0.00, 50.0, 50.0), 1, "the floor is 1");

    // (d) The ceiling and the climb above 2: the gear earns one step a period only on high share at a steady
    // rate, steps down one on a fall, and the window cap (8) binds every gear.
    check_eq(draft_gear_tick(3, 8, 0.99, 60.0, 50.0), 4, "a steady high window climbs 3 -> 4, one step");
    check_eq(draft_gear_tick(3, 8, 0.99, 40.0, 50.0), 2, "a rate fall steps 3 down to 2, never holds");
    check_eq(draft_gear_tick(4, 8, 0.80, 60.0, 50.0), 4, "a share between rise and high holds at 4");
    check_eq(draft_gear_tick(7, 8, 0.99, 60.0, 50.0), 8, "the climb reaches the window cap");
    check_eq(draft_gear_tick(8, 8, 0.99, 60.0, 50.0), 8, "depth 8 never climbs past the window");
    check_eq(draft_gear_tick(3, 1, 0.99, 60.0, 50.0), 1, "a ceiling of 1 clamps the gear to 1");
    check_eq(draft_gear_tick(5, 3, 0.99, 60.0, 50.0), 3, "a depth above the ceiling is clamped to it");
    check_eq(draft_gear_tick(3, 3, 0.99, 60.0, 50.0), 3, "a ceiling of 3 still binds above 2");
    check_eq(draft_gear_tick(3, 9, 0.99, 60.0, 50.0), 4, "a ceiling above 8 is clamped to the window, and the gear climbs one step");

    // (e) The sampler: the same pick for every setting, only the confidence and the min-p gate move.
    {
        const std::vector<float> logits = {4.0f, 1.0f, 0.0f, -1.0f, -2.0f};
        const int n = (int) logits.size();
        // Unset-equivalent (temperature 1, top-p 1, min-p 0) is today's draft sample: the top token and its plain
        // softmax probability.
        const auto today = mtp_draft_pick_ref(logits.data(), n, 1.f, 1.f, 0.f);
        double z = 0.0;
        for (float l : logits) z += std::exp((double) (l - 4.0f));
        check_eq(today.token, 0, "the draft is the most likely token");
        check_near(today.prob, 1.0 / z, 1e-5, "the unset sampler reports the plain softmax probability");

        // Temperature under 1 sharpens a guess and raises its confidence; it never moves the pick.
        const auto sharp = mtp_draft_pick_ref(logits.data(), n, 0.5f, 1.f, 0.f);
        check_eq(sharp.token, 0, "temperature 0.5 keeps the same draft");
        check(sharp.prob > today.prob, "temperature under 1 sharpens the draft's confidence");

        // Top-p keeps the nucleus: the pick's own probability is taken over it, so a tighter nucleus is a higher
        // confidence, and the token is still the argmax.
        const auto nucleus = mtp_draft_pick_ref(logits.data(), n, 1.f, 0.5f, 0.f);
        check_eq(nucleus.token, 0, "top-p keeps the most likely draft");
        check(nucleus.prob >= today.prob, "a tighter top-p nucleus does not lower the draft's confidence");

        // Min-p is the rejection gate: a distribution the block is unsure of yields a dropped draft (prob 0).
        const std::vector<float> flat = {0.f, 0.f, 0.f, 0.f};
        const auto dropped = mtp_draft_pick_ref(flat.data(), 4, 1.f, 1.f, 0.5f);
        check_near(dropped.prob, 0.0, 0.0, "a draft under its min-p is dropped");
        check_eq(dropped.token, 0, "and the dropped draft is still a well-defined token");
        const auto kept = mtp_draft_pick_ref(flat.data(), 4, 1.f, 1.f, 0.0f);
        check_near(kept.prob, 0.25, 1e-6, "with no min-p the flat draft is kept at its own share");
    }

    // (f) The engine's wiring, read as source: the clock is the decision point, the old per-pass ring is gone, and
    //     the flags exist.  A revert to a per-pass decision fails here.
    {
        const std::string decode = read_source("runtime/engine/decode.cpp");
        check(!decode.empty(), "the draft controller source is readable");
        check_has(decode, "kGearPeriodS", "the gear is decided on the 2-second clock");
        check_has(decode, "draft_gear_tick", "the pure gearbox is what the engine calls");
        check_has(decode, "adapt_win_prop_", "the window's rows are accumulated between ticks");
        check(decode.find("adapt_prop_ring_") == std::string::npos, "the per-pass ring is gone");
        check_has(decode, "mtp_draft_pick(", "the draft sampler is the drafter's own, not likeliest()");
        const std::string guesses = read_source("drafter/guesses.hpp");
        check_has(guesses, "kGearCeil = 8", "the gearbox ceiling is the verify window's row cap");
        const std::string session = read_source("runtime/cli/session.hpp");
        check(session.find("if (use.t == 1)") == std::string::npos,
              "a one-row round takes the window path, so keep() feeds the gear clock");
        check_has(session, "engine.keep(right + 1);", "every round settles through keep()");
        const std::string args = read_source("runtime/cli/args.cpp");
        check_has(args, "--mtp-min-p", "the min-p flag is parsed");
        check_has(args, "--mtp-top-p", "the top-p flag is parsed");
        check_has(args, "--mtp-temperature", "the temperature flag is parsed");
        check_has(args, "--mtp-max-depth", "the max-depth flag is parsed");
    }

    return hyper::test::report("mtp_gear_test");
}
