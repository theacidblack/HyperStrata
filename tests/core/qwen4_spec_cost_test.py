"""tests/core/qwen4_spec_cost_test.py - the cost-aware MTP verify window (TODO.md Next-wave N4, SPEC_COST).

A minimal faithful subset of Strata's STRATA_SPEC_COST (RAW/ref/strata-src,
engine/include/strata/spec/draft_policy.hpp:328-345 and window_rule.hpp:73-77),
behind HYPER_QWEN4_SPEC_COST, on by default (only 0/off/no disarm it):

  (a) a per-width round-cost EMA, one table per context bucket (< 6144, < 24576,
      >= 24576 tokens), fed by the round clocks the gear already reads, with a
      round above 3x its width's known cost counting 0.1 of a sample;
  (b) the acceptance-by-probability estimator a(p) over [0,.25,.5,.7,.85,.93,1];
  (c) ChainState and keep_draft(): E_j = 1 + q_0 + .. + q_j, worth E_j / cost(j+2)
      tokens a ms, and the chain goes on only while one or two more drafts could
      beat the best width seen (the cost is not convex).

The fallback is still there: with the variable set to 0/off/no the round keeps the
acceptance-only gate byte for byte, and the window still only chooses which rows
are verified, so the answer is unchanged either way.  Unset and empty stay on.

Source-shape only (no card, no model).  Fails when the arm, the three context
buckets, the robust 0.1 weight, the probability buckets, a(p), the E_j/v1/v2 rule,
the clamp to the drafts actually written, the disarm-byte-for-byte branch, the
--defaults row or the --help line goes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_spec_cost")
    hdr = (SRC / "spec/cost_window.hpp").read_text(encoding="utf-8")
    engine = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")
    guesses = (SRC / "drafter/guesses.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: HYPER_QWEN4_SPEC_COST, on by default (2026-12-10 speed pass); only 0/off/no disarm it.
    s.has(hdr, 'std::getenv("HYPER_QWEN4_SPEC_COST")', "the arm is read from HYPER_QWEN4_SPEC_COST")
    s.has(hdr, 'std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0',
          "only 0/off/no disarm it; 1, on, yes and an unknown value keep the cost-aware window on")
    s.has(hdr, "if (v == nullptr || v[0] == '\\0') return true;", "unset and empty stay on")
    s.has(engine, "bool qwen4_spec_cost_arm();", "the engine declares the one-shot arm reader")
    s.has(decode, "bool qwen4_spec_cost_arm() { return spec::spec_cost_arm(); }",
          "decode.cpp defines it from the header's own rule, read once per engine")
    s.has(engine, "bool spec_cost_ = qwen4_spec_cost_arm();", "the member is the arm, read once")
    s.has(defaults, "inline constexpr bool kEnvSpecCostDefault = true;", "the compiled default is on")

    # --- 2. (a) the per-width round-cost EMA, three context buckets, robust outlier.
    s.has(hdr, "inline constexpr int kCostCtx = 3;", "three context buckets")
    s.has(hdr, "return pos < 6144 ? 0 : pos < 24576 ? 1 : 2;", "the buckets are < 6144, < 24576, longer")
    s.has(hdr, "inline constexpr double kCostAlpha = 0.1;", "one round time moves the EMA by a tenth")
    s.has(hdr, "double& c = cost_[(size_t) bk_][r];", "the EMA is per context bucket and per width")
    s.has(hdr, "c = known ? (1.0 - a) * c + a * round_ms : round_ms;", "a measured width keeps an EMA")
    s.has(hdr, "inline constexpr double kCostRobustFactor = 3.0;", "a round over 3x the known cost is an outlier")
    s.has(hdr, "inline constexpr double kCostRobustWeight = 0.1;", "and it counts a tenth of a sample")
    s.has(hdr, "? kCostRobustWeight : 1.0;", "the robust weight is applied to that round only")
    s.has(hdr, "n_[(size_t) bk_][r] += w;", "the sample count carries the robust weight")
    s.has(hdr, "num += w * cost_[(size_t) bk_][(size_t) u] * kShape[rows] / kShape[u];",
          "a width not measured yet is scaled from the widths that were")
    s.has(hdr, "n_[(size_t) nb][(size_t) r] = 1.0;", "an empty bucket starts from the nearest one that has data")

    # --- 3. (b) the acceptance-by-probability estimator a(p).
    s.has(hdr, "static constexpr double kProbEdge[kProbBuckets + 1] = {0.0, 0.25, 0.5, 0.7, 0.85, 0.93, 1.0};",
          "the probability buckets are [0,.25,.5,.7,.85,.93,1]")
    s.has(hdr, "return (ok_[(size_t) b] + kCostPriorN * centre) / (nprob_[(size_t) b] + kCostPriorN);",
          "a bucket with no data answers the draft's own probability, worth a prior")
    s.has(hdr, "for (int j = 0; j < n && j <= accepted; ++j) {",
          "a draft counts only when the drafts before it held")
    s.has(hdr, "ok_[(size_t) b] = kCostProbDecay * ok_[(size_t) b] + (j < accepted ? 1.0 : 0.0);",
          "a reached draft teaches its bucket, and older counts fade")

    # --- 4. (c) ChainState, and keep_draft's E_j / cost rule.
    s.has(hdr, "struct ChainState {", "ChainState exists")
    s.has(hdr, "double q = 1.0;", "q is the product of the kept drafts' acceptances")
    s.has(hdr, "int best_rows = 1;", "the window kept is 1 + the drafts kept")
    s.has(hdr, "st.q *= a;", "each draft multiplies q by the measured acceptance a(p)")
    s.has(hdr, "st.e += st.q;", "E_j = 1 + q_0 + .. + q_j")
    s.has(hdr, "const double v = st.e / cost_ms(rows);", "a width is worth its expected tokens a ms")
    s.has(hdr, "const double v1 = (st.e + st.q * a) / cost_ms(rows + 1);",
          "one more draft is priced at the width it would make")
    s.has(hdr, "const double v2 = rows + 2 <= cap ? (st.e + st.q * a + st.q * a * a) / cost_ms(rows + 2) : 0.0;",
          "and two more, because a wider window is not assumed dearer")
    s.has(hdr, "return std::max(v1, v2) > st.best_v * (1.0 + kCostMargin / 3.0);",
          "the chain goes on only while a wider window could still beat the best seen")
    s.has(hdr, "st.kept = st.best_rows - 1;", "the kept drafts are the window's rows less one")
    s.has(hdr, "if (rows + 1 > cap) return false;", "no row left past the cap ends the chain")

    # --- 5. the wiring: the hand-rolled confidence gate stays the fallback, one bool arms the cost rule.
    s.has(engine, "bool spec_cost() const { return spec_cost_; }", "the engine exposes the arm")
    s.has(engine, "return cost_window_.keep_draft(st, idx, p, cap);", "Engine::keep_draft is the policy")
    s.has(engine, "void spec_cost_round(int rows, double round_ms, long long pos) {", "the round clock feeds it")
    s.has(session, "const bool cost_chain = engine.spec_cost() && ask && !spec_fixed && !gated_subset;",
          "the cost chain is armed only by the arm, a drafting round, a measured (not fixed) run and no gated subset")
    s.has(session, "if (!engine.keep_draft(chain, n_d, p, block_window)) {",
          "each draft's probability is priced the moment it is known")
    s.has(session, "const bool want = guesses.wants(n_d);", "the drafter's own gate is still evaluated")
    s.has(session, "if (!cost_chain && !want) break;",
          "off, the drafter's gate still stops the chain; armed, the cost rule does")
    s.has(session, "} else if (!taken) {", "off, the acceptance-only gate still decides, unchanged")
    s.lacks(session, "if (!guesses.takes(n_d, p, ms_since(asked_at))) break;",
            "the old unconditional break is gone (it moved behind the branch)")
    s.has(session, "if (cost_chain && !use.lookup)", "a lookup window is untouched: the rule is the MTP chain's")
    s.has(session, "use.t = std::clamp(chain.best_rows, 1, std::min(block_window, n_d + 1));",
          "the width is never wider than the rows the chain wrote, so no uninitialised row is verified")
    s.has(session, "engine.spec_cost_round(use.t, round_ms, engine.pos());",
          "the round's own clock is recorded at the width it used, in the position's bucket")
    s.has(session, "if (!use.lookup && !gated_subset) engine.spec_cost_probs(guesses.probs(), guesses.prob_n(), right);",
          "the drafts' probabilities teach a(p), and a gated subset's prob is not priced")
    s.has(guesses, "const float* probs() const { return p_; }", "the round's draft probabilities are readable")
    s.has(session, "w[0] = t;", "the written token is still the window's first row: output unchanged")

    # --- 6. the defaults row and the --help line: every arm the binary reads is printed.
    s.has(defaults, '{"spec-cost", default_spec_cost,', "the --defaults row exists")
    s.has(defaults, "return default_on_off(hyper::spec::spec_cost_armed(nullptr));",
          "the row prints the header's own rule, not a copy")
    s.has(main_cpp, "  HYPER_QWEN4_SPEC_COST", "the --help line names the arm")
    s.has(main_cpp, "on: prices a verify width by its own measured round time; =0/off/no keeps the acceptance-only gear",
          "the --help line says what the arm does, that it is on, and that 0/off/no disarms it")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
