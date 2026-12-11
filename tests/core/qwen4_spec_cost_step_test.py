"""tests/core/qwen4_spec_cost_step_test.py - N4 SPEC_COST on the step paths.

The single-sequence step (Session::generate()'s decode round, runtime/cli/session.hpp)
feeds the cost window from the round it just ran: spec_cost_round() at the width it
verified and spec_cost_probs() from the drafts' probabilities, both inside the one
`if (engine.spec_cost())` check.  The arm itself is read once, from
spec/cost_window.hpp's rule, into Engine::spec_cost_; neither the session nor the
serve loop opens a second one.

The batched step (runtime/cli/serve.cpp, `const auto step`) now feeds it too, from
the inputs the step already has plus the two the plumbing slice added:

  - probabilities: Engine::draft_many() takes a nullable float* probs out-param
    (runtime/engine.hpp, runtime/engine/decode.cpp's init-to-zero and aligned
    `probs[of[r]] = h_guesses_[r].prob;` beside the token write).  Null discards,
    so the other caller is unchanged.  The serve step passes a buffer only when
    the arm is on and HYPER_QWEN4_HEAD_SUBSET is off: with the subset on the draft
    probs are inflated, so batched probs are fed only when the subset is off.
  - round time: a step-top ternary clock (`spec_cost ? Clock::now() :
    Clock::time_point{}`), so off reads no clock at all.  The slot's request
    start (`sl.t0`) still prices the whole request at BDONE, not the round.

Held is captured from the first pick before emit() can end the slot (`guessed &&
t == guess[i]`), not from kept[i] alone, which misses a guess held by a slot
ending on its first token.  The feed sits after keep_step() succeeds, so a
throwing draft/step/keep feeds nothing.  CostWindow::observe() ignores a
non-positive round_ms and observe_probs() ignores a null p, so a placeholder
cannot stand in for either input.

So this test fails if the out-param, its nullptr guards, the gated clock, the
subset gate, a capture, or the after-keep_step feed order moves, if the
single-sequence observation sites move out of their arm check, if a second arm
reader appears, or if the sibling cost-window test loses the wiring it pins.
Source-shape only (no card, no model).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_spec_cost_step")
    hdr = (SRC / "spec/cost_window.hpp").read_text(encoding="utf-8")
    engine = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")
    serve = (SRC / "runtime/cli/serve.cpp").read_text(encoding="utf-8")
    sibling = (DEV / "tests/core/qwen4_spec_cost_test.py").read_text(encoding="utf-8")

    # --- 1. one arm, read once: the step paths reuse Engine::spec_cost(), they never re-read the env.
    s.has(engine, "bool spec_cost_ = qwen4_spec_cost_arm();", "the arm is read once into the engine")
    s.eq(engine.count("bool spec_cost_ = qwen4_spec_cost_arm();"), 1, "exactly one arm member")
    s.has(engine, "bool spec_cost() const { return spec_cost_; }", "the step paths ask the engine for the arm")
    s.lacks(session, 'getenv("HYPER_QWEN4_SPEC_COST")', "the session opens no second arm reader")
    s.lacks(serve, 'getenv("HYPER_QWEN4_SPEC_COST")', "the serve loop opens no second arm reader")

    # --- 2. the round's observation call sites, in the single-sequence step.
    s.has(session, "const bool cost_chain = engine.spec_cost() && ask && !spec_fixed && !gated_subset;",
          "the chain decision reads the one arm")
    s.has(session, "const double round_ms = count(use.t, right + 1);",
          "the round is timed by the clock the gear already reads")
    s.eq(session.count("engine.spec_cost_round("), 1, "one round-observation site in the session step")
    s.eq(session.count("engine.spec_cost_probs("), 1, "one probability-observation site in the session step")

    # --- 3. the fallback when off is structural: both calls sit inside the one arm check.
    block = (
        "            if (engine.spec_cost()) {\n"
        "                engine.spec_cost_round(use.t, round_ms, engine.pos());\n"
        "                if (!use.lookup && !gated_subset) engine.spec_cost_probs(guesses.probs(), guesses.prob_n(), right);\n"
        "            }"
    )
    s.has(session, block, "the round's observation is inside the one arm check, so off runs no observation")

    # --- 4. the batched step now feeds it: out-param probs, gated clock, captures, feed after keep_step.
    s.has(serve, "    const auto step = [&] {", "the batched step lambda is where it was")
    s.has(serve, "engine.draft_many(seqs.data(), feed.data(), (int) seqs.size(), guess.data(), (spec_cost && subset_off) ? guess_prob.data() : nullptr);",
          "the batched step drafts through draft_many with the gated probs out-param")
    s.has(engine, "void draft_many(const int* seqs, const int32_t* tokens, int n, int32_t* guesses, float* probs = nullptr);",
          "draft_many hands back probabilities through the nullable out-param")
    s.has(decode, "if (probs) probs[i] = 0.f;", "skipped rows get prob 0 at the init loop")
    s.has(decode, "guesses[of[r]] = h_guesses_[r].token;",
          "the token write is unchanged beside the prob write")
    s.has(decode, "if (probs) probs[of[r]] = h_guesses_[r].prob;",
          "the prob write is aligned through of[] and guarded for the nullptr path")
    s.has(engine, "Likeliest* h_guesses_ = nullptr;", "h_guesses_ holds the probabilities but stays private")
    s.has(serve, "sl.t0 = Clock::now();", "the slot's request-start clock is still there (BADM)")
    s.has(serve, "ms_since(sl.t0)", "BDONE reports the slot's total request time, not a round")
    s.has(serve, "const bool spec_cost = engine.spec_cost();", "the serve loop reads the one arm once")
    s.has(serve, "const bool subset_off = !hyper::qwen4::head_subset_enabled();",
          "the subset gate is read once beside the arm")
    s.has(serve, "std::vector<float> guess_prob;", "the probs buffer sits beside guess")
    s.has(serve, "guess_prob.clear();", "the probs buffer is cleared beside guess")
    s.has(serve, "guess_prob.resize(spec_cost && subset_off ? seqs.size() : 0);",
          "the probs buffer is sized only when armed and the subset is off")
    s.has(serve, "const Clock::time_point round_t0 = spec_cost ? Clock::now() : Clock::time_point{};",
          "the round clock is ternary-gated, so off reads no clock")
    s.has(serve, "max_pos = std::max(max_pos, (long long) sl.held.size());",
          "max_pos is the longest slot's held size, taken after its push")
    s.has(serve, "const bool held_i = guessed && t == guess[i];",
          "held is the first pick against the guess, captured before emit ends the slot")
    s.has(serve, "R += guessed ? 1 : 0;", "R counts each guessed slot's extra row")
    s.has(serve, "if (subset_off)", "probs are fed only when the subset is off")
    s.has(serve, "engine.spec_cost_probs(&guess_prob[i], 1, spec_held[i] ? 1 : 0);",
          "each guessed slot feeds its one draft, held or not")
    s.has(serve, "if (R <= hyper::spec::kCostMaxRows)", "a wider-than-window round is not clamped to width 8")
    s.has(serve, "engine.spec_cost_round(R, ms_since(round_t0), max_pos);",
          "one round observation a step, from the gated clock")
    s.check(serve.index("engine.keep_step(kept.data());") < serve.index("engine.spec_cost_probs(&guess_prob[i]"),
            "the probs feed sits after keep_step succeeds")
    s.check(serve.index("engine.spec_cost_probs(&guess_prob[i]") < serve.index("engine.spec_cost_round(R, ms_since(round_t0), max_pos);"),
            "the round feed sits after the probs feed")
    s.check(serve.index("const bool held_i = guessed && t == guess[i];") < serve.index("if (emit(t, false) && guessed && t == guess[i]) {"),
            "held is captured before emit and the second pick")
    s.has(hdr, "if (!(round_ms > 0.0) || !(round_ms < 1e5)) return;",
          "observe() ignores a missing round time, so a placeholder cannot stand in for the clock")
    s.has(hdr, "if (p == nullptr) return;",
          "observe_probs() ignores a null probability, so a placeholder cannot stand in for the drafts")
    s.has(engine, "void spec_cost_round(int rows, double round_ms, long long pos) {",
          "the round entry point requires a measured round time")
    s.has(engine, "void spec_cost_probs(const float* p, int n, int accepted)",
          "the probability entry point requires the drafts' probabilities")

    # --- 5. the sibling test keeps the single-sequence wiring it already pins.
    s.has(sibling, 'std::getenv("HYPER_QWEN4_SPEC_COST")', "the sibling still pins the one arm rule")
    s.has(sibling, "engine.spec_cost_round(use.t, round_ms, engine.pos());",
          "the sibling still pins the round observation site")
    s.has(sibling, "if (!use.lookup && !gated_subset) engine.spec_cost_probs(guesses.probs(), guesses.prob_n(), right);",
          "the sibling still pins the probability observation site")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
