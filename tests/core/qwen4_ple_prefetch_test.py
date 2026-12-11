"""tests/core/qwen4_ple_prefetch_test.py - the sampled token's PLE rows are queued before the guessers run.

A decoded token touches 64 KiB of the PLE table, about five pages from disk, and the gather pays the
demand faults on the compute thread (2.0 ms a token, 10-11% of wall at 54 t/s).  The token is known
before the block's guesses, so `Engine::prefetch_token()` gives the unit that moment to queue the
read; the guess covers it.  The arm is advisory and `HYPER_PLE_PREFETCH_DECODE=0` is the control.

Source-shape test, no card and no model.  It fails when the call is removed, when the Qwen4 reply is
reverted, or when another arch starts overriding the hook.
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
    s = Suite("qwen4_ple_prefetch")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")
    # The decode loop moved to runtime/cli/session.hpp when runtime/main.cpp was split (2026-12-09).
    main_cpp = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")

    # The interface: an advisory hook, a no-op by default, so the other three arches are unchanged.
    s.check("virtual void prefetch_token(int32_t token) { (void) token; }" in engine_hpp,
            "the Engine interface offers prefetch_token(), a no-op by default")

    # Qwen4 answers it through the PLE table's existing async pool.
    s.check("void prefetch_token(int32_t token) override;" in qwen4_hpp,
            "Qwen4 overrides prefetch_token()")
    s.check("void Qwen4::prefetch_token(int32_t tok)" in qwen4_cpp,
            "the Qwen4 reply has a body")
    s.check("ple_.prefault_async(" in qwen4_cpp,
            "the reply queues the row's pages on the pool")
    s.check("ring_tok(p0 - 1)" in qwen4_cpp and "ring_tok(p0 - 2)" in qwen4_cpp,
            "the row hash uses the position ring's two predecessors")
    s.check("HYPER_PLE_PREFETCH_DECODE" in qwen4_cpp,
            "the same-binary control arm exists and is opt-in")

    # The decode loop calls it once the token is chosen and before the guessers run.
    body_at = main_cpp.index("while (std::strcmp(r.finish, \"nonfinite\") != 0 && show(t) && context_guard())")
    body = main_cpp[body_at : main_cpp.index("if (use.t > cap) use.t = cap;", body_at)]
    call = body.find("engine.prefetch_token(t)")
    draft = body.find("engine.draft(from, n_d, &p)")
    s.check(call >= 0, "the decode loop calls prefetch_token() with the chosen token")
    s.check(draft >= 0, "the loose guess loop is still there")
    s.check(0 <= call < draft, "the prefetch is issued before the block's guesses")

    # The rest of the verify window is queued by the same interface and the same pool; the order and the
    # bounds are pinned in qwen4_ple_guess_prefetch_test.py.
    s.check("virtual void prefetch_window(const int32_t* tokens, int t)" in engine_hpp,
            "the interface covers the whole verify window, a no-op by default")
    s.check("engine.prefetch_window(w, use.t)" in main_cpp,
            "the decode loop queues the window before window() feeds it")

    # No other unit learns the name: their behaviour is the one they had.
    for unit in ("qwen35.hpp", "flint.hpp", "inkling2.hpp"):
        text = (ARCH / unit.split(".")[0] / unit).read_text(encoding="utf-8")
        s.check("prefetch_token" not in text, f"{unit} keeps the default (no prefetch)")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
