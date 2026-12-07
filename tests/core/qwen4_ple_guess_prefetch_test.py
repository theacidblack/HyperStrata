"""tests/core/qwen4_ple_guess_prefetch_test.py - a draft guess's PLE row is queued while the later guesses run.

A decoded token touches 64 KiB of the PLE table, and a guess window feeds up to four tokens through layer
1 of the trunk.  `Engine::prefetch_token()` queues the sampled token's row before the guessers run; the
guesses themselves are known one at a time as `draft()` returns, so `Engine::prefetch_guess()` queues each
one as it lands.  The row hash takes the guesses' own predecessors, which the position ring does not hold
until the window is verified; a wrong pair only wastes a read.  The arm is advisory and the same
`STRATA_PLE_PREFETCH_DECODE=0` control turns both calls off.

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
    main_cpp = (SRC / "runtime/main.cpp").read_text(encoding="utf-8")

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
    body = qwen4_cpp[body_at : qwen4_cpp.index("}", body_at)]
    s.check("rows_for_context(tok, prev1, prev2, rows)" in body and "prefault_async(" in body,
            "the shared tail hashes the row and queues its pages on the pool")
    s.check("STRATA_PLE_PREFETCH_DECODE" in body,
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

    # No other unit learns the name: their behaviour is the one they had.
    for unit in ("qwen35.hpp", "flint.hpp", "inkling2.hpp"):
        text = (ARCH / unit.split(".")[0] / unit).read_text(encoding="utf-8")
        s.check("prefetch_guess" not in text, f"{unit} keeps the default (no guess prefetch)")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
