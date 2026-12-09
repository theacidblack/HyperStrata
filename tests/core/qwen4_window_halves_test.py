"""tests/core/qwen4_window_halves_test.py - a Qwen4 window goes through the layers together, never in halves.

`Engine::window()` may take a window's two halves through the layers from two host threads at once
(`halves_`).  On Qwen4 a guess window's kept gated delta state then depends on the order the launches
reach the stream, and the next token repeats a word: greedy decode gave "one one short paragraph" and
"three three sentences" while the same binary with the whole path answered correctly.  The halves are
a speed arm, so the unit says no through `window_halves()`.

Source-shape test, no card and no model.  It fails when the Qwen4 reply is reverted, when the engine
stops asking the unit, or when the choice is made before the unit is consulted.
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
    s = Suite("qwen4_window_halves")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    # window() moved to runtime/engine/decode.cpp when runtime/engine.cpp was split (2026-12-09).
    engine_cpp = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")

    # The interface: a unit may refuse the halves, and the default leaves the other three arches as they were.
    s.check("virtual bool window_halves() const { return true; }" in engine_hpp,
            "the Engine interface offers window_halves(), true by default")

    # Qwen4 refuses it, with the measured reason beside it.
    s.check("bool window_halves() const override { return false; }" in qwen4_hpp,
            "Qwen4 refuses the halves path")
    s.check("gated delta" in qwen4_hpp or "state" in qwen4_hpp,
            "the refusal names the recurrent state it protects")

    # No other unit learns the name: their behaviour is the one they had.
    for unit in ("qwen35.hpp", "flint.hpp", "inkling2.hpp"):
        text = (ARCH / unit.split(".")[0] / unit).read_text(encoding="utf-8")
        s.check("window_halves" not in text, f"{unit} keeps the default (halves allowed)")

    # window() asks the unit, and only then may pick_way() set the halves.
    start = engine_cpp.index("void Engine::window(const int32_t* tokens, int t)")
    body = engine_cpp[start : engine_cpp.index("\n}\n", start)]
    asked = body.find("window_halves()")
    picked = body.find("pick_way(t)")
    s.check(asked >= 0, "window() asks the unit whether halves are allowed")
    s.check(picked >= 0, "window() still measures the two ways")
    s.check(0 <= asked < picked, "the unit is asked before the way is picked")
    s.check("halves_ = false;" in body, "a refusal turns the halves off")
    s.check("HYPER_WINDOW_HALVES" in body, "the forced-halves A/B arm exists and is opt-in")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
