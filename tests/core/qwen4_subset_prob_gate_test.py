"""tests/core/qwen4_subset_prob_gate_test.py - the head-subset prob gate (TODO.md R8, option (c)).

RAW/ref/qwen4-upstream-2026-12-10/head-subset-prob-design.md section 3 picks option (c):
"Stop feeding subset prob to pricing; keep it for min-p only."  A subset draft's reported
prob is normalised inside <=33 rows, so it is inflated against the full head
(p_S / p_full = 1/M_S, M_S unmeasured).  The arm HYPER_QWEN4_SUBSET_PROB_GATE (exact "1"
only, off by default), gated with the head subset on, keeps that prob off the session
pricing consumers (Guesses::takes confidence, CostWindow::keep_draft pricing, and
CostWindow::observe_probs learning via spec_cost_probs) while the prob-free round timing
and the kernel's within-subset min-p reject stay exactly as they are.

Source-shape only (no card, no model).  Fails when the arm stops being exact-"1" or stops
being read once, when any of the three gated sites (cost_chain, takes, spec_cost_probs)
loses its gate, when the off path's call order moves, when the min-p reject in
qwen4_mtp.cu changes, or when the --defaults row / --help line goes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_subset_prob_gate")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    mtp_hpp = (SRC / "drafter/qwen4_mtp.hpp").read_text(encoding="utf-8")
    mtp_cu = (SRC / "drafter/qwen4_mtp.cu").read_text(encoding="utf-8")
    guesses = (SRC / "drafter/guesses.hpp").read_text(encoding="utf-8")

    # --- 1. the arm: HYPER_QWEN4_SUBSET_PROB_GATE, exact "1" only, read once and cached
    # beside the session.hpp one-read arms (dmtp_enabled).
    s.has(session, "inline bool subset_prob_gate_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }",
          "only the exact word 1 arms the gate; unset, empty and every other word keep today")
    s.has(session, "inline bool subset_prob_gate_enabled() {", "the one-read arm reader exists")
    s.has(session, 'static const bool on = subset_prob_gate_armed(std::getenv("HYPER_QWEN4_SUBSET_PROB_GATE"));',
          "the value is cached in a static, so no hot round calls getenv")
    s.eq(session.count('std::getenv("HYPER_QWEN4_SUBSET_PROB_GATE")'), 1,
         "the gate variable is read once, in the reader")

    # --- 2. the gate condition: arm && subset on, through the existing cached helper.
    # head_subset_enabled() is visible here (qwen4_mtp.hpp is included); its env is never
    # re-read in session.hpp.
    s.has(session, '#include "drafter/qwen4_mtp.hpp"', "the subset helper's header is included")
    s.has(session, "inline bool subset_prob_gated() {", "the combined gate helper exists")
    s.has(session, "return subset_prob_gate_enabled() && hyper::qwen4::head_subset_enabled();",
          "gated is exactly arm && subset_on")
    s.lacks(session, 'std::getenv("HYPER_QWEN4_HEAD_SUBSET")',
          "no duplicate getenv site for the subset arm in session.hpp")
    s.eq(mtp_hpp.count('std::getenv("HYPER_QWEN4_HEAD_SUBSET")'), 1,
         "the subset arm keeps its one read, in head_subset_enabled()")
    s.has(mtp_hpp, 'static const bool on = head_subset_on(std::getenv("HYPER_QWEN4_HEAD_SUBSET"));',
          "the existing cached subset reader is the one the gate asks")

    # --- 3. the three gated sites, per design section 3 (session.hpp:468,524,611 then).
    s.has(session, "const bool gated_subset = subset_prob_gated();",
          "the round computes the combined gate once")
    s.eq(session.count("gated_subset"), 4,
         "gated_subset is defined once and used at exactly the three sites")
    s.has(session, "const bool cost_chain = engine.spec_cost() && ask && !spec_fixed && !gated_subset;",
          "site 1: the cost chain also requires !gated_subset, so keep_draft/a(p) never see a subset prob")
    s.has(session, "const bool taken = guesses.takes(n_d, (gated_subset && p > 0.f) ? 1.0f : p, ms_since(asked_at));",
          "site 2: takes() gets a neutral 1.0f when gated and p > 0; a min-p 0 passes through untouched")
    s.has(session, "if (!use.lookup && !gated_subset) engine.spec_cost_probs(guesses.probs(), guesses.prob_n(), right);",
          "site 3: spec_cost_probs (observe_probs learning) is skipped when gated")
    s.has(session, "engine.spec_cost_round(use.t, round_ms, engine.pos());",
          "site 3 keeps spec_cost_round: the round timing is prob-free and honest as it stands")

    # --- 4. off-path order unchanged: the gate is a suffix on today's predicates and a
    # conditional value on today's calls, so unset / subset-off runs the same statements
    # in the same order (wants -> draft -> prefetch -> takes -> keep_draft, round -> probs).
    s.has(session, "const bool want = guesses.wants(n_d);", "the wants/takes fallback gate is intact")
    s.has(session, "if (!cost_chain && !want) break;", "with the cost chain gated off, wants() stops the chain")
    s.has(session, "d[n_d] = engine.draft(from, n_d, &p);", "each guess still comes from Engine::draft")
    s.has(session, "if (!engine.keep_draft(chain, n_d, p, block_window)) {",
          "keep_draft still prices the raw p, reachable only under cost_chain")
    gated_at = session.find("const bool gated_subset = subset_prob_gated();")
    chain_at = session.find("const bool cost_chain = engine.spec_cost() && ask && !spec_fixed && !gated_subset;")
    draft_at = session.find("d[n_d] = engine.draft(from, n_d, &p);")
    takes_at = session.find("guesses.takes(n_d, (gated_subset && p > 0.f) ? 1.0f : p, ms_since(asked_at))")
    keep_at = session.find("if (!engine.keep_draft(chain, n_d, p, block_window)) {", takes_at)
    s.check(0 < gated_at < chain_at < draft_at < takes_at < keep_at,
            "order kept: gate -> cost_chain -> draft -> takes -> keep_draft")
    s.check(session.find("if (cost_chain) {", takes_at) < keep_at,
            "keep_draft sits inside if (cost_chain), false whenever gated: no subset prob is priced")
    round_at = session.find("engine.spec_cost_round(use.t, round_ms, engine.pos());")
    probs_at = session.find("engine.spec_cost_probs(guesses.probs(), guesses.prob_n(), right);")
    s.check(0 < round_at < probs_at, "order kept: the prob-free round clock still precedes the (gated) probs feed")
    s.has(guesses, "ask_ms_ = fresh(asked_at_) ? ask_ms_ + 0.1 * (std::min(ms, 2.0 * ask_ms_) - ask_ms_) : ms;",
          "takes() still records ask_ms_ from the untouched ms argument when gated")
    s.has(guesses, "sure_ *= p;", "the neutralised 1.0 (or the min-p 0) is what the confidence product eats")

    # --- 5. min-p untouched: the within-subset reject in the kernel is sound and stays.
    # 1/z_S < min_p implies the true full prob is under min_p, so gating must not feed
    # 1.0 to a min-p drop (pinned in site 2 above) and must not touch the reject itself.
    s.eq(mtp_cu.count("reject = (z <= 0.f || !isfinite(z) || (min_p > 0.f && 1.f / z < min_p)) ? 1 : 0;"), 2,
         "both mtp.cu picks keep the exact min-p reject line, unchanged")

    # --- 6. registration: compiled-off default, --defaults row, --help line with the
    # identity note (design section 4: prob reaches admission/learning only, never a sampler).
    s.has(defaults, "inline constexpr bool kEnvSubsetProbGateDefault = false;", "the compiled default is off")
    s.has(defaults, 'static_assert(!kEnvSubsetProbGateDefault, "the subset prob gate is off by default");',
          "the row refuses to print a default the arm does not have")
    s.has(defaults, "inline std::string default_subset_prob_gate(const Args&) {", "the row reader exists")
    s.has(defaults, "    return default_on_off(kEnvSubsetProbGateDefault);",
          "the row prints the compiled default, not the shell's variable")
    s.has(defaults, '{"subset-prob-gate", default_subset_prob_gate,', "the --defaults row exists")
    s.has(defaults, "the prob never reaches a sampler (default off)", "the row states the identity note")
    s.has(main_cpp, "HYPER_QWEN4_SUBSET_PROB_GATE off: =1 keeps a head-subset draft prob out of session",
          "--help prints the arm with its compiled default")
    s.has(main_cpp, "neutral 1.0 for p>0 (a min-p 0 passes through)", "--help states the takes() neutralisation")
    s.has(main_cpp, "Prob never reaches a sampler,", "--help states prob never reaches a sampler, so no token changes")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
