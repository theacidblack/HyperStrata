"""tests/core/qwen4_gdn_step_grid_test.py - REFUSED: split the fused GDN step launch.

Refusal name: GDN_STEP_SPLIT_REFUSED_OUTPUT_RMS (2026-12-11).

The proposal was to restructure gdn/qwen4_gdn.cu's step launches from one block a
value head (32 blocks x 1024 threads at n_head=32) to one column slice a block
(128 blocks x 256 threads), on the premise that the q/k RMS is the only shared
value and is already computed per block.  From source that premise is false:

  * q/k RMS (both kernels): pq[g]/pk[g] are warp_sum()s over shared quarters,
    qs/ks combined as ((p0+p1)+p2)+p3.  Warp-local: any warp computes it to the
    bit, so this reduction alone would survive a block split.
  * per-column delta rule (both kernels): the k-loop is serial per lane and
    sk/o close with warp_sum inside the owning warp.  Also warp-local.
  * output RMS (both kernels): po[g] is a warp_sum over sho[32*g+lane], then
    os = ((po[0]+po[1])+po[2])+po[3] feeds every output of the head.  sho holds
    all 128 columns of the head in ONE block's shared memory (written by lane 0
    of all 32 warps), so os is a head-wide value a column-slice block cannot
    form inside one launch without a cross-block reduction - a different
    reduction structure, hence not bit-identical by construction.  The same
    split also quadruples the writes today's dedup guards exactly once: the
    conv tail (past) and conv snapshots for q/k channels shared by two heads.

Exact parity gate for any future two-phase attempt (split step + separate
head epilogue, or equivalent): po[g] still formed by one warp a quarter with
lane reading global column 32*g+lane; os still ((po[0]+po[1])+po[2])+po[3];
the epilogue expression (o_norm, the silu(1) divide-out, sigmoid(z)) unchanged;
past/conv_snap writes still deduped to today's owner; scratch preallocated so
a CUDA-graph capture bakes no allocation.  Then qwen4_gdn_test must pass at
0 ULP (its check_steps exact-zero law and the exact rows=8/16 shapes), plus a
marked-binary-vs-prior A/B on the lab clock (or, per this file's convention, a
HYPER_QWEN4_GDN_* read-once arm whose =0 arm is today's launch byte for byte).

This test pins today's grid and the head-wide reduction text in both kernel
bodies, so a naive split fails here instead of shipping fluent wrong text.
No kernel change lands with this test; traits 1 (sigmoid(z)) and 2 (ssm_a
already -exp(A_log), multiplied once) are pinned untouched.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
CU = DEV / "src/hyper/arch/qwen4/gdn/qwen4_gdn.cu"


def body(cu: str, start: str, end: str) -> str:
    a = cu.index(start)
    b = cu.index(end, a)
    return cu[a:b]


def main() -> int:
    s = Suite("qwen4_gdn_step_grid")
    cu = CU.read_text(encoding="utf-8")
    fused = body(cu, "gdn_fused_kernel(", "gdn_1row_kernel(")
    onerow = body(cu, "gdn_1row_kernel(", "struct TileQ80Block")

    # --- today's grid: one block a head, 32 warps x 4 columns, at every launch site.
    s.has(cu, "constexpr int kWarps = 32;", "32 warps cover the head's 128 columns")
    s.has(cu, "constexpr int kCols = kDim / kWarps;", "a warp owns kCols columns")
    s.has(cu, "constexpr int kThreads = kWarps * 32;", "the block is 1024 threads")
    s.eq(cu.count("<<<n_head, kThreads,"), 4,
         "all four step launches (row-loop and one-row, plain and tab) are n_head blocks x kThreads")
    s.lacks(cu, "<<<n_head * 4,", "no 128-block split launch")
    s.lacks(cu, "<<<n_head *", "no launch scales the head count into column-slice blocks")

    # --- the head-wide output RMS each body must keep: sho[128] in shared, four
    # quarter warp_sums, partials combined in order, then the gated epilogue.
    for name, b, tile in (("row-loop", fused, "sho[pp]"), ("one-row", onerow, "sho")):
        s.has(b, f"po[g] = warp_sum({tile}[32 * g + lane] * {tile}[32 * g + lane]);",
              f"{name}: output partials are the four quarter warp_sums")
        s.has(b, "const float os = ((po[0] + po[1]) + po[2]) + po[3];",
              f"{name}: os combines the partials in order - the head-wide value a split cannot form in-block")
    s.eq(cu.count("const float os = ((po[0] + po[1]) + po[2]) + po[3];"), 2,
         "exactly one head-wide output RMS a body: no third, split form exists")
    s.has(fused, "if (lane == 0) sho[pp][j0 + q] = o;", "row-loop: every warp fills the shared head tile")
    s.has(onerow, "if (lane == 0) sho[j0 + q] = o;", "one-row: every warp fills the shared head tile")
    s.has(cu, "v * sigmoid(shg[pp][t])", "row-loop epilogue keeps sigmoid(z), trait 1")
    s.has(cu, "v * sigmoid(shg[t])", "one-row epilogue keeps sigmoid(z), trait 1")

    # --- the warp-local reductions a split WOULD have kept, pinned so a future
    # two-phase design is held to reusing them verbatim, not re-deriving them.
    for name, b in (("row-loop", fused), ("one-row", onerow)):
        s.has(b, "sk = warp_sum(sk);", f"{name}: delta-rule k.S closes inside the owning warp")
        s.has(b, "o = warp_sum(o);", f"{name}: column output closes inside the owning warp")
        s.has(b, "const float qs = ((pq[0] + pq[1]) + pq[2]) + pq[3];",
              f"{name}: q RMS partials combine in order")
        s.has(b, "const float ks = ((pk[0] + pk[1]) + pk[2]) + pk[3];",
              f"{name}: k RMS partials combine in order")

    # --- per-column walk shape: six kCols loops (load, delta, store) a body pair-set.
    s.eq(cu.count("for (int q = 0; q < kCols; ++q)"), 6,
         "load/delta/store column walks, three a body, unchanged")

    # --- trait 2 untouched in both bodies: decay multiplies the stored a[h] once.
    s.has(cu, "decay_s[pp] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);",
          "row-loop decay: softplus times stored a[h], once")
    s.has(cu, "decay_s = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);",
          "one-row decay: softplus times stored a[h], once")
    s.lacks(cu, "-ah", "the stored decay value is never negated")
    s.lacks(cu, "expf(ah", "the stored decay value is never exponentiated again")

    # --- the dedup writes a column split would have to restructure, pinned today.
    s.has(cu, "if (which == 2 || h < k_heads)", "conv tail/snapshot writes stay deduped to today's owner")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
