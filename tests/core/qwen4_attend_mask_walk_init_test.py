"""tests/core/qwen4_attend_mask_walk_init_test.py - AttendMaskWalk::init reads the selection once.

init() used to scan sel[] twice per (row, head) warp: a count loop (`while (n_sel < stride &&
sel[n_sel] >= 0) ++n_sel;`) and then a separate ascending loop (`for (int i = 1; i < n_sel; ++i)`
comparing sel[i] with sel[i - 1]), plus a reload of sel[n_sel - 1] for the tail test.  The fused form
counts and compares in the one pass, so a 512-entry selection costs one scan of up to 512 entries
instead of two, on every warp of every row.  Nothing else moves: the count is the same run (until the
first negative entry or the stride), the comparisons are the same adjacent pairs, prev is sel[n_sel-1]
when n_sel > 0, and dense/walk plus next()'s emit order are unchanged - the C++ walk gate
(qwen4_attend_mask_walk_test, 149,218 host checks) pins the positions and is not edited here.

Fails when the two-pass form returns (the second loop, or the sel[n_sel - 1] reload, reappears),
when the fused loop breaks early on a non-ascending pair (n_sel would stop counting at the first
inversion), or when the fallback scan in next() is touched.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
MASK_HPP = DEV / "src/hyper/arch/qwen4/attention/qwen4_attend_mask.hpp"
MASK_CU = DEV / "src/hyper/arch/qwen4/attention/qwen4_attend_mask.cu"


def slice_fn(text: str, start: int, close: str = "\n    }\n") -> str:
    return text[start:text.index(close, start)]


def main() -> int:
    s = Suite("qwen4_attend_mask_walk_init")
    hpp = MASK_HPP.read_text(encoding="utf-8")
    cu = MASK_CU.read_text(encoding="utf-8")

    istart = hpp.index("QWEN4_MASK_HD void init(")
    init = slice_fn(hpp, istart)

    # --- the fused pass: one loop loads each entry once, counts it, and compares it with its predecessor.
    s.has(init, "while (n_sel < stride) {", "init counts the selection in one loop")
    s.has(init, "const int32_t v = sel[n_sel];", "the fused loop loads each entry once")
    s.has(init, "if (v < 0) break;", "the fused loop stops at the same first negative entry as the count loop")
    s.has(init, "if (n_sel > 0 && v <= prev) ascending = false;",
          "the fused loop compares the same adjacent pairs as the ascending loop did")
    s.has(init, "prev = v;", "prev tracks the last counted entry")
    s.eq(init.count("sel[n_sel]"), 1, "init loads sel[n_sel] in exactly one place (the fused loop)")

    # --- the two-pass form is gone: no second scan, no reload for the tail test.
    s.lacks(init, "for (int i = 1; i < n_sel; ++i)", "the separate ascending loop is gone")
    s.lacks(init, "sel[i - 1]", "no second-pass predecessor load remains")
    s.lacks(init, "sel[n_sel - 1]", "the tail test reads prev, not a reload of the last entry")
    s.lacks(init, "sel[n_sel] >= 0", "the old count condition is gone")

    # --- same answers: dense and walk are computed from the fused pass exactly as before.
    s.has(init, "dense = n_sel == 0;", "dense still means an empty selection")
    s.has(init, "tail_first > (int64_t) prev * 4 + 3", "the tail test uses prev, sel[n_sel - 1]'s value")
    s.has(init, "walk = ascending && tail_after;", "walk still needs ascending and a trailing tail")
    s.check("if (v <= prev) break" not in init and "ascending = false;\n                    break;" not in init,
            "the fused loop never breaks on an inversion: n_sel counts the whole run")

    # --- next() and its fallback are untouched: same emit order, same prefix scan when the walk cannot run.
    nstart = hpp.index("QWEN4_MASK_HD bool next(")
    nxt = slice_fn(hpp, nstart)
    s.has(nxt, "attend_mask_block_selected(sel, n_sel, (int32_t) (q >> 2))",
          "the fallback scan still binary-searches the same selection")
    s.has(nxt, "if (next_block < n_sel) {", "the walk path still emits selected blocks in order")

    # --- the kernel still drives the walk the same way.
    s.has(cu, "walk.init(sel, sel_stride, here, t_first, t_last);",
          "attend_mask_kernel still inits the walk from the row's selection and tail")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
