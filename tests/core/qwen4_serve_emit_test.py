"""tests/core/qwen4_serve_emit_test.py - the per-token emit is one fd write, not printf+fflush.

The serve callback fires once a token.  The old shape (std::printf("T %d\\n") + std::fflush(stdout))
paid CRT FILE locking and formatting machinery per token before the same write syscall.  The fused
lane (2026-12-10 token race-track trace) formats the line by hand into a stack buffer and issues
one _write/write to fd 1: same write-through discipline (one token, one write, nothing held), no
CRT machinery on the hot path.

Source-shape test, no card and no model.  It fails when the callback goes back to printf+fflush,
when the direct write is removed, or when another arch's serve loop answers the Qwen4 arm.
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
    s = Suite("qwen4_serve_emit")
    serve = (SRC / "runtime/cli/serve.cpp").read_text(encoding="utf-8")

    s.has(serve, "inline void emit_token_line(int32_t id)", "the per-token emit is one named helper")
    s.has(serve, "_write(1, buf,", "Windows: one fd write to stdout")
    s.has(serve, "write(1, buf,", "Linux: one fd write to stdout")
    s.has(serve, "emit_token_line(t);", "the generate callback emits through the helper")
    s.lacks(serve, 'std::printf("T %d\\n", (int) t);', "no printf on the per-token path")
    s.lacks(serve, "std::fflush(stdout);\n                    // The fair turn:",
          "no fflush rides the token callback")

    # Ordering guard: every other stdout writer in this file fflushes after its line, so the fd
    # write cannot overtake buffered output.
    s.check(serve.count("std::fflush(stdout);") >= 3,
            "the line writers still flush: the fd emit cannot reorder protocol lines")

    # --- the other three units learn nothing yet: Qwen4 fortress first (owner order 2026-12-10).
    for unit in ("qwen35", "flint", "inkling2"):
        hits = [p for p in (ARCH / unit).rglob("*.cpp") if "emit_token_line" in p.read_text(encoding="utf-8")]
        s.check(not hits, f"{unit} keeps its own serve emit for now")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
