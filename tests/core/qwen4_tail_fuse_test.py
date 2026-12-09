"""tests/core/qwen4_tail_fuse_test.py - the layer tail's write-back and the next block's norm share one launch.

Before this, layer_tail() ran hc_combine (the write-back) and the next layer's layer_head() ran the
grouped RMS as its hc_mix() norm: two launches a block, 40 a pass.  The fused twin already existed
two calls away (hc_combine_norm_q8, used at layer_head's own attention write-back), and its kernel is
hc_combine then hc_norm_q8 in their order, so r, xh and the Q8_1 image are those two launches' bytes
bit for bit.  layer_tail now takes it and leaves a flag layer_head reads to skip its norm launch;
HYPER_QWEN4_TAIL_FUSE=0 restores the pair.

The bit-for-bit law (fused vs the two calls at 1 and 8 rows) is proven on the card by
tests/core/qwen4_hc_fused_test.cu, which already compares hc_combine_norm_q8 against hc_combine +
hc_norm + native_quantize_q8_1 at rows 1, 2, 3 and 8.  This file is the source-shape guard: it fails
if the tail stops fusing, if the head stops consuming the fused image, or if the arm is lost.

Source-shape test, no card and no model.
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
    s = Suite("qwen4_tail_fuse")
    block = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    header = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    fused_test = (DEV / "tests/core/qwen4_hc_fused_test.cu").read_text(encoding="utf-8")

    # The arm: read once, default on, only an explicit 0 turns it off.
    s.check('std::getenv("HYPER_QWEN4_TAIL_FUSE")' in block, "the tail fuse is an env arm")
    s.check("return v == nullptr || !(v[0] == '0' && v[1] == '\\0');" in block,
            "the default is the fused tail, only an explicit 0 restores the pair")

    # layer_tail: the fused twin runs the write-back and the next layer's norm in one launch, and the
    # plain hc_combine is kept only as the fallback the arm and a refused shape take.
    start = block.index("void Qwen4::layer_tail(")
    tail = block[start:block.index("\n}\n", start)]
    s.check("hc_combine_norm_q8(r_, fo_, hc_b_ffn_" in tail,
            "the tail write-back and the next norm are one launch")
    s.check("layers_[(size_t) il + 1].attn_norm" in tail,
            "the fused tail normalizes against the next layer's own norm weight")
    s.check("qwen4::hc_combine(r_, fo_, hc_b_ffn_" in tail,
            "the plain write-back survives as the unfused arm")
    s.check("hc_tail_il_ = fused ? il + 1 : -1;" in tail,
            "the tail names the next layer only when the fusion launched")

    # layer_head: the flag is consumed to skip the norm, and never for block 1 with the PLE (which
    # rewrites r_ before the read) or the call's first layer (whose tail did not run in this call).
    hstart = block.index("void Qwen4::layer_head(")
    head = block[hstart:block.index("int Qwen4::head_key(", hstart)]
    s.check("const bool tail_norm = hc_tail_il_ == il && hc_tail_rows_ == n" in head,
            "the head takes the fused norm only for the named layer and row count")
    s.check("n <= qwen4::kHcFastRows" in head and "n <= qwen4::kHcFastRows" in tail,
            "the fusion is a decode-row path (n <= kHcFastRows) on both sides, so a layer-major prompt read "
            "never consumes another call's flag")
    s.check("!(il == 1 && ple_on_)" in head,
            "block 1 with the PLE still runs its own norm")
    s.check("hc_mix(r_, L.attn_norm, B.hc_attn_down_inject, B.hc_attn_up, hc_b_attn_, xn_, n, xq_," in head,
            "the attention read still hands h0 its Q8_1 image")
    s.check("tail_norm ? hc_xh_ : nullptr" in head,
            "the fused xh is handed to the read as its already-computed norm")

    # The header declares the flag the two functions share.
    s.check("int hc_tail_il_ = -1, hc_tail_rows_ = 0;" in header,
            "the fused-tail flag is one field the head and tail share")

    # The bit-for-bit law lives on the card, at 1 and 8 rows, in the fused-launch test.
    s.check("const int row_cases[] = {1, 2, 3, 8};" in fused_test,
            "the card test compares at 1 and 8 rows and the bands between")
    s.check("q4::hc_combine(r_old_d, h_d, b_d, hc, e, rows, (void*) stream);" in fused_test and
            "q4::hc_norm(r_old_d, gamma_d, xh_old_d, hc, e, rows, eps, (void*) stream);" in fused_test,
            "the card test composes the unfused pair as its control arm")
    s.check("hc_combine_norm_q8: xh is hc_norm's bytes" in fused_test,
            "the card test holds the fused norm to the unfused norm bit for bit")

    # No other engine learned the arm.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("TAIL_FUSE" not in text and "hc_tail_il_" not in text,
                f"{unit} keeps its own tail")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
