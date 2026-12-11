"""tests/core/qwen4_ple_guess_prefetch_test.py - a draft guess's PLE row is queued while the later guesses run.

A decoded token touches 64 KiB of the PLE table, and a guess window feeds up to four tokens through layer
1 of the trunk.  `Engine::prefetch_token()` queues the sampled token's row before the guessers run; the
guesses themselves are known one at a time as `draft()` returns, so `Engine::prefetch_guess()` queues each
one as it lands.  The row hash takes the guesses' own predecessors, which the position ring does not hold
until the window is verified; a wrong pair only wastes a read.  The arm is advisory and the same
`HYPER_PLE_PREFETCH_DECODE=0` control turns both calls off.

The rest of the verify window is queued by `Engine::prefetch_window()` once the caller has built it: layer 1
hashes every row of the window with its own predecessors, so rows past the sampled token would otherwise
fault in serially, and a lookup-proposed window never calls `draft()` at all.

Source-shape test, no card and no model.  It fails when the call is removed, when the Qwen4 reply is
reverted to the committed ring, or when another arch starts overriding the hook.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def main() -> int:
    s = Suite("qwen4_ple_guess_prefetch")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")
    # The decode loop moved to runtime/cli/session.hpp when runtime/main.cpp was split (2026-12-09).
    main_cpp = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")

    # The interface: an advisory hook, a no-op by default, so the other three arches are unchanged.
    s.check("virtual void prefetch_guess(int32_t token, int32_t prev1, int32_t prev2)" in engine_hpp,
            "the Engine interface offers prefetch_guess(), a no-op by default")
    s.check("void prefetch_guess(int32_t token, int32_t prev1, int32_t prev2) override;" in qwen4_hpp,
            "Qwen4 overrides prefetch_guess()")

    # Qwen4 answers both calls through one tail: the arm, the head count, the row hash, the queue.
    s.check("void Qwen4::prefetch_guess(int32_t tok, int32_t prev1, int32_t prev2)" in qwen4_cpp,
            "the Qwen4 reply has a body")
    s.check("ple_prefetch(tok, prev1, prev2)" in qwen4_cpp,
            "the guess reply hashes the window's own predecessors, not the position ring")
    body_at = qwen4_cpp.index("void Qwen4::ple_prefetch(")
    body = qwen4_cpp[body_at : qwen4_cpp.index("\n}\n", body_at)]
    s.check("rows_for_context(tok, prev1, prev2, rows)" in body and "prefault_async(" in body,
            "the shared tail hashes the row and queues its pages on the pool")
    s.check("HYPER_PLE_PREFETCH_DECODE" in body,
            "the same-binary control arm gates both calls")

    # The decode loop calls it once each guess lands, while the later guesses still run.
    body_at = main_cpp.index("for (int32_t from = t; n_d < block_window - 1")
    loop = main_cpp[body_at : main_cpp.index("if (!spec_fixed) use = policy.choose(1 + n_d", body_at)]
    s.check("engine.prefetch_guess(d[n_d]" in loop,
            "the guess loop queues each guess's PLE row")
    s.check("n_d == 0 ? t : d[n_d - 1]" in loop and "n_d <= 1 ? t : d[n_d - 2]" in loop,
            "the predecessors are the guesses before it, and the chosen token for the first two")
    draft_at = loop.find("engine.draft(from, n_d, &p)")
    call_at = loop.find("engine.prefetch_guess(d[n_d]")
    s.check(0 <= draft_at < call_at, "the queue is issued after the guess is drawn, before the next one")

    # The window's other rows.  Layer 1 hashes every row of the verify window, each with its own two
    # predecessors, and only the sampled token's row was queued at the sample; a lookup window never calls
    # draft() at all.  The caller queues the window it is about to verify, and the unit answers with one
    # pool submission in ple_apply()'s order: row 0 is carried in as the pair for row 1, not queued again,
    # so for a t-row window the queued set is rows 1..t-1 and, with the sample's row, the whole hashed set.
    s.check("virtual void prefetch_window(const int32_t* tokens, int t)" in engine_hpp,
            "the Engine interface offers prefetch_window(), a no-op by default")
    s.check("void prefetch_window(const int32_t* tokens, int t) override;" in qwen4_hpp,
            "Qwen4 overrides prefetch_window()")
    win_at = qwen4_cpp.index("void Qwen4::prefetch_window(")
    win = qwen4_cpp[win_at : qwen4_cpp.index("\n}\n", win_at)]
    s.check("HYPER_PLE_PREFETCH_DECODE" in win,
            "the window queue sits behind the same arm and the same off path")
    s.check("rows_for_context(tokens[r], p1, p2" in win,
            "each queued row is hashed with the window's own predecessors")
    s.check("if (r > 0)" in win and "p2 = p1;" in win and "p1 = tokens[r];" in win,
            "the window is walked in ple_apply()'s order, row 0 carried in without being queued twice")
    s.check("prefault_async(rows, (size_t) (rows_n - 1) * (size_t) nhead)" in win,
            "a 3-row window queues the 2 rows the sample did not; sampled plus queued is the whole hashed set")
    s.check("std::min(t, 8)" in win and "rows_n <= 1" in win,
            "the queue is bounded by the window a caller can build, and does nothing for a one-row window")
    s.check("prefault_wait" not in win, "the queue never waits on the pool")

    # The caller builds the window, then queues it before window() feeds it.  The call is outside the
    # draft-only branch, so a lookup-proposed window gets the same coverage.
    site_at = main_cpp.index("w[0] = t;")
    site = main_cpp[site_at : main_cpp.index("engine.window(w, use.t)", site_at)]
    s.check("engine.prefetch_window(w, use.t)" in site,
            "the decode loop queues the window it is about to verify")
    lookup_at = site.find("if (!use.lookup)")
    window_at = site.find("engine.prefetch_window(w, use.t)")
    s.check(0 <= lookup_at < window_at,
            "the queue is not inside the draft-only branch, so the lookup path queues its window too")

    # No other unit learns the name: their behaviour is the one they had.
    for unit in ("qwen35.hpp", "flint.hpp", "inkling2.hpp"):
        text = (ARCH / unit.split(".")[0] / unit).read_text(encoding="utf-8")
        s.check("prefetch_guess" not in text, f"{unit} keeps the default (no guess prefetch)")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
