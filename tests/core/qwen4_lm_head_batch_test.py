"""tests/core/qwen4_lm_head_batch_test.py - the LM head reads output.weight once for a verify window.

The question this file answers: at a verify window of t rows (1..8), does the 540 MB Q8_0 output
matrix get read once for all t rows, or once a row?  The reference single-pass head (verify.cpp:3963,
"read output_hc & output.weight ONCE for all T rows") is the port target, so the fact must be pinned
before anything is ported.

The answer, already true on this tree, row by row:

  decode.cpp:894-896   window() runs output_rows() and ONE lin(output_, h, wlogits_, t) for the
                       whole window.  There is no per-row head call anywhere in the window.
  engine.cpp:544-559   lin_raw() quantizes all n rows in one launch, then walks the rows in groups
                       of 8 and calls native_mmvq with ncols = min(8, n - at) - one launch, every
                       column of the window in it.  A window is <= 8 rows (load.cpp:594 refuses a
                       wider --window), so it is exactly one launch.
  native_mmvq.cu:2256  ncols > 1 takes launch_multi (Q8_0: native_q8_0_mmvq -> small_mmvq).
  native_mmvq.cu:1406  the multi-column kernel loads a weight block ONCE per (row, block) and then
                       applies it per column, so the matrix is read once a launch.
  kernels.cu:3376      the tree states the same fact: "the multi-column native_mmvq path also reads
                       it once".
  block.cpp:331-339    the graph tail's output_lin() quantizes all n rows once and takes the tiled
                       head for the whole window (graphs.cpp:914 passes R rows in one call), whose
                       kernel reads the weight row block outside the token loop (kernels.cu:3410).

So no HYPER_QWEN4_LM_HEAD_BATCH arm was added: the batched form is the only form, and an arm with a
per-row control would be a slower path nothing measured.  This file fails if the window head goes
back to a row at a time, if the row grouping stops taking the whole window, if Q8_0 leaves the
multi-column launch, or if either kernel starts reading the weight block inside the column loop.

Greedy argmax equivalence: by construction, not by tolerance.  Inside the window path t = 1 and
t = 8 enter the same lin() door and the same native_mmvq family, and that family's multi-column
layout is pinned to the single-column kernel's bits (native_mmvq.cu:974-977, "every column is
BITWISE equal to a single-column call"), with g_multi_exact the default (native_mmvq.cu:1342).  The
graph tail's tiled head, which a one-row sample takes instead, is itself pinned to native_mmvq's
one-row sum (block.cpp:328-330).  Both laws are checked here, as source facts; nothing is measured.

Source-shape test, no card and no model.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_lm_head_batch")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    engine = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    runtime_hpp = (SRC / "runtime/runtime.hpp").read_text(encoding="utf-8")
    load = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    block = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    mmvq = (SRC / "kernels/native/native_mmvq.cu").read_text(encoding="utf-8")
    misc = (SRC / "kernels/misc/kernels.cu").read_text(encoding="utf-8")

    # --- 1. window(): one head product for the whole window, never a row at a time.
    wstart = decode.index("void Engine::window(const int32_t* tokens, int t)")
    window = decode[wstart:decode.index("void Engine::keep(int n)", wstart)]
    s.eq(window.count("lin(output_"), 1, "the window issues one output product")
    s.has(window, "lin(output_, h, wlogits_, t);",
          "the one product is the whole window's t rows")
    s.lacks(window, "lin(output_, h + (size_t) r * n_embd_",
            "no per-row output product (that offset is the reverted shape)")
    s.lacks(window, "wlogits_ + (size_t) r * n_vocab_",
            "the logits are written as t contiguous rows, not one row a call")
    s.has(window, "output_rows(0, t, h);",
          "the final mixer covers the window's rows too")

    # The window bound is what makes one launch enough: 1..opt_.window, and --window is capped at 8.
    s.has(decode, "if (t < 1 || t > opt_.window) throw", "a window takes 1 to opt_.window rows")
    s.has(load, "opt_.window > 8", "the window is refused above 8 rows (the widest native_mmvq launch)")

    # --- 2. lin_raw(): the rows quantize once and go out as one multi-column launch for n <= 8.
    s.has(engine, "kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);",
          "all n rows share one quantization pass")
    s.has(engine, "for (int at = 0; at < n; at += 8)", "rows go out in groups of 8, not of 1")
    s.has(engine, "w.n_in, w.n_out, std::min(8, n - at), st_);",
          "each launch takes the window's whole column count as ncols")
    s.has(engine, "if (mmq_ && n >= kStageRows && Mmq::admits(",
          "the matrix-matrix path stays above the window's row range")
    s.has(runtime_hpp, "constexpr int kStageRows = 32;",
          "kStageRows is 32, so a 1..8-row window never leaves the native_mmvq launch")

    # --- 3. Q8_0 takes the multi-column kernel, and that kernel reads the block once.
    s.has(mmvq, "case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;",
          "Q8_0 is dispatched with its column count")
    s.has(mmvq, "small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);",
          "Q8_0 runs the small-block MMVQ family")
    s.has(mmvq, "launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);",
          "ncols > 1 takes the multi-column launch")
    s.has(mmvq, "const typename F::W wv = F::load(w + block, kqs);",
          "the multi-column kernel loads a weight block once per row and block")
    s.has(mmvq, "// then per column",
          "that one load is then applied to every column of the window")
    s.has(mmvq, "every column is BITWISE equal to a single-column call",
          "the multi-column layout is pinned to the one-column bits")
    s.has(mmvq, "bool g_multi_exact = true;",
          "the bitwise layout is the default, not an arm")
    s.has(misc, "the multi-column native_mmvq path also reads it once",
          "the tree records the same fact beside the head tile")

    # --- 4. The graph tail's head (graph replay and the non-replay tail) is batched the same way.
    s.has(graphs, "Qwen4::output_head(*this, output_, xn_, wlogits_, R, false);",
          "the tail head takes the window's R rows in one call")
    s.has(block, "kernels::native_quantize_q8_1(x, xq_, n_embd_ * n, 1, st_);",
          "output_lin quantizes all n rows once")
    s.has(block, "lin_head(w, x, y, n, xq_);",
          "output_lin hands the tiled head every row, not one")
    s.has(misc, "const HeadQ80Block* wr = w + std::size_t(row0 + i) * bpr + kbx;",
          "the tiled head's weight read sits outside the token loop")
    s.has(misc, "const HeadQ81Block* xb = x + std::size_t(t) * bpr + kbx;",
          "the tiled head picks the token's activation block, not its weight block")
    s.has(block, "one-column tile is recorded as reproducing native_mmvq's sum exactly",
          "the tiled head's one-row case is pinned to native_mmvq's bits, so the sample is unchanged")

    # --- 5. No arm was added: the batched form is the default and the only arm.
    s.lacks(engine, "HYPER_QWEN4_LM_HEAD_BATCH", "no per-row control arm was bolted onto lin_raw")
    s.lacks(decode, "HYPER_QWEN4_LM_HEAD_BATCH", "no per-row control arm was bolted onto the window")
    s.lacks(block, "HYPER_QWEN4_LM_HEAD_BATCH", "no per-row control arm was bolted onto output_lin")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
