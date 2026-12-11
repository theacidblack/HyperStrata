"""tests/core/qwen4_gdn_step_grid_test.py - the fused GDN step grid and its two-phase split.

One-launch column split: REFUSED (GDN_STEP_SPLIT_REFUSED_OUTPUT_RMS, 2026-12-11).
The output RMS os is head-wide: sho[128] is filled by lane 0 of all 32 warps of
the one block a head, po[g] is a warp_sum over sho[32*g+lane], and os combines
((po[0]+po[1])+po[2])+po[3].  A column-slice block cannot form that value in one
launch from its own columns, so the split below is two launches: a column-sliced
phase 1 that writes each column's output to global scratch, then a head
epilogue (phase 2) that forms each po[g] with one warp reading that scratch.

The split is behind HYPER_QWEN4_GDN_STEP_SPLIT (exact "1" only, default OFF,
read once).  Arm off, today's four one-launch sites stand byte for byte; the
row-loop body also stands alone in gdn_fused_generic(), whatever the arm says,
so it stays the control for the device gate.

Elements refused by name (the call keeps today's launch, before any launch):
  GDN_STEP_SPLIT_ROWS_REFUSED            rows outside 1..kGdnFusedMaxRows
  GDN_STEP_SPLIT_SCRATCH_REFUSED_CAPTURE first allocation inside a capture
  GDN_STEP_SPLIT_SCRATCH_REFUSED_CAPACITY a later n_head the fixed buffer cannot hold
  GDN_STEP_SPLIT_SCRATCH_REFUSED_ALLOC   the allocation itself failed
The convolution tail is not in phase 1 at all: slice blocks are not co-resident,
so a slice-0 tail write would race later slices still reading `past`.  Phase 2
writes it after the kernel boundary, by today's owner, with today's recomputation.

Device gate PENDING owner build: qwen4_gdn_test at 0 ULP (its exact rows=8/16
shapes and the exact one-row-vs-row-loop steps law) with the arm at "1", plus a
same-binary A/B on the lab clock.  Not run here; this file is source-shape only.

Traits 1 (sigmoid(z), never the product form) and 2 (ssm_a already -exp(A_log),
multiplied once) are pinned untouched in every body.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
CU = DEV / "src/hyper/arch/qwen4/gdn/qwen4_gdn.cu"
HPP = DEV / "src/hyper/arch/qwen4/gdn/qwen4_gdn.hpp"


def body(cu: str, start: str, end: str) -> str:
    a = cu.index(start)
    b = cu.index(end, a)
    return cu[a:b]


def main() -> int:
    s = Suite("qwen4_gdn_step_grid")
    cu = CU.read_text(encoding="utf-8")
    hpp = HPP.read_text(encoding="utf-8")
    fused = body(cu, "gdn_fused_kernel(", "gdn_1row_kernel(")
    onerow = body(cu, "gdn_1row_kernel(", "gdn_step_split_phase1_kernel(")
    phase1 = body(cu, "gdn_step_split_phase1_kernel(", "gdn_step_split_epilogue_kernel(")
    phase2 = body(cu, "gdn_step_split_epilogue_kernel(", "struct TileQ80Block")
    scratch = body(cu, "bool step_split_scratch_for(", "bool gdn_step_split_launch(")
    dispatch = body(cu, "bool gdn_step_split_launch(", "void check_shape(")
    generic = body(cu, "void gdn_fused_generic(", "void gdn_fused(const float* proj")
    fused_entry = body(cu, "void gdn_fused(const float* proj", "// S4c:")
    tab_entry = body(cu, "void gdn_fused_tab(", "bool gdn_slots_on()")
    split_cfg = body(cu, "bool step_split_config()", "struct StepSplitScratch")

    # --- today's bodies stand, and arm-off launches are today's launches.
    s.has(cu, "constexpr int kWarps = 32;", "32 warps cover the head's 128 columns")
    s.has(cu, "constexpr int kCols = kDim / kWarps;", "a warp owns kCols columns")
    s.has(cu, "constexpr int kThreads = kWarps * 32;", "the block is 1024 threads")
    s.eq(cu.count("<<<n_head, kThreads,"), 4,
         "all four step launches (row-loop and one-row, plain and tab) are n_head blocks x kThreads")
    s.lacks(cu, "<<<n_head * 4,", "no unnamed 128-block split launch")
    s.eq(cu.count("<<<n_head *"), 1, "the only scaled-head launch is the named phase-1 slice launch")
    s.eq(cu.count("gdn_step_split_phase1_kernel<<<n_head * kGdnStepSplitSlices, kGdnStepSplitThreads,"), 1,
         "phase 1: slices x heads blocks of kGdnStepSplitThreads")
    s.eq(cu.count("gdn_step_split_epilogue_kernel<<<rows * n_head, kDim,"), 1,
         "phase 2: one kDim-thread block a (row, head)")
    s.lacks(generic, "gdn_step_split_launch", "gdn_fused_generic never splits: it stays the row-loop control")
    s.eq(cu.count("gdn_step_split_launch(proj"), 2, "only gdn_fused and gdn_fused_tab may take the split")

    # --- the head-wide output RMS each one-launch body must keep, and phase 2's copy of it.
    for name, b, tile in (("row-loop", fused, "sho[pp]"), ("one-row", onerow, "sho")):
        s.has(b, f"po[g] = warp_sum({tile}[32 * g + lane] * {tile}[32 * g + lane]);",
              f"{name}: output partials are the four quarter warp_sums")
        s.has(b, "const float os = ((po[0] + po[1]) + po[2]) + po[3];",
              f"{name}: os combines the partials in order - the head-wide value a split cannot form in-block")
    s.eq(cu.count("const float os = ((po[0] + po[1]) + po[2]) + po[3];"), 3,
         "two one-launch bodies and phase 2: three head-wide output RMS forms, no fourth")

    # --- phase 2: one warp forms each po[g] from global columns, in today's order.
    s.has(phase2, "const float* sho = o_scratch + (size_t(row) * n_head + h) * kDim;",
          "phase 2 reads the head's global column scratch")
    s.has(phase2, "po[g] = warp_sum(sho[32 * g + lane] * sho[32 * g + lane]);",
          "phase 2: po[g] is one warp_sum over global columns 32*g+lane")
    s.has(phase2, "const float os = ((po[0] + po[1]) + po[2]) + po[3];",
          "phase 2: os combines the partials byte-identically")
    s.check(phase2.index("if (warp == 0)") < phase2.index("po[g] = warp_sum(sho[32 * g + lane]"),
            "phase 2: warp 0 alone forms the partials")
    s.has(phase2, "if (lane == 0) os_s = os;", "phase 2: warp 0 publishes os once")
    s.has(phase2, "const float os = os_s;", "phase 2: every output thread reads the same os bits")
    s.has(phase2, "sho[t] / sqrtf(os / float(kDim) + norm_eps) * o_norm[t] * (1.0f * sigmoid(1.0f))",
          "phase 2: the normed, weighted output expression is unchanged")
    s.has(phase2, "v = v * (1.0f / kSiluOne);", "phase 2: silu(1) is still divided out")
    s.has(phase2, "v * sigmoid(z[size_t(row) * d_inner + h * kDim + t])",
          "phase 2: the gate is sigmoid(z), trait 1, read from z itself")
    s.lacks(phase2, "expf((g > 20.0f", "phase 2 never recomputes the decay: a[h] enters once, in phase 1")

    # --- phase 1: the row-loop body column-sliced, warp-local reductions verbatim.
    s.has(phase1, "const int slice = int(blockIdx.x) % kGdnStepSplitSlices;", "phase 1: slice from the block index")
    s.has(phase1, "const int h = int(blockIdx.x) / kGdnStepSplitSlices;", "phase 1: head from the block index")
    s.has(phase1, "const int j0 = slice * kSplitCols + warp * kCols;",
          "phase 1: a warp keeps its four-column map, offset by its slice")
    s.has(phase1, "c[q][k] = s[(size_t(h) * kDim + j0 + q) * kDim + lane + 32 * k];",
          "phase 1: state load keeps today's lane-to-element map")
    s.has(phase1, "for (int base = 0; base < 3 * kDim; base += kGdnStepSplitThreads) {",
          "phase 1: the 384 convolution channels are walked by 256-thread blocks")
    s.has(phase1, "const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];",
          "phase 1: the four-tap convolution sum is unchanged")
    s.has(phase1, "if (lane == 0) o_scratch[(size_t(row) * n_head + h) * kDim + j0 + q] = o;",
          "phase 1: lane 0 writes each column output to global scratch, as it wrote sho[]")
    s.lacks(phase1, "sho[pp][", "phase 1 has no shared head tile: the output RMS lives in phase 2")
    s.lacks(phase1, "st[0] =", "phase 1 writes no convolution tail (later slices still read past)")
    for name, b in (("row-loop", fused), ("one-row", onerow), ("phase 1", phase1)):
        s.has(b, "sk = warp_sum(sk);", f"{name}: delta-rule k.S closes inside the owning warp")
        s.has(b, "o = warp_sum(o);", f"{name}: column output closes inside the owning warp")
        s.has(b, "const float qs = ((pq[0] + pq[1]) + pq[2]) + pq[3];",
              f"{name}: q RMS partials combine in order")
        s.has(b, "const float ks = ((pk[0] + pk[1]) + pk[2]) + pk[3];",
              f"{name}: k RMS partials combine in order")
    s.has(phase1, "for (int k = 0; k < kPer; ++k) sk = __fmaf_rn(__fmul_rn(decay, c[q][k]), ka[k], sk);",
          "phase 1: the k.S accumulation is the row loop's, term for term")
    s.has(phase1, "const float d = __fmul_rn(__fsub_rn(v, sk), share);", "phase 1: the delta share is unchanged")
    s.has(phase1, "const float n = __fmaf_rn(decay, c[q][k], __fmul_rn(ka[k], d));",
          "phase 1: the state update is unchanged")
    s.has(phase1, "o = __fmaf_rn(n, qa[k], o);", "phase 1: the column output accumulation is unchanged")

    # --- per-column walk shape: load/delta/store a body, plus phase 1's three.
    s.eq(cu.count("for (int q = 0; q < kCols; ++q)"), 9,
         "load/delta/store column walks, three a body including phase 1, unchanged")

    # --- dedup: conv snapshots to slice 0 in phase 1; the tail to phase 2's owner.
    s.has(phase1, "conv_snap && slice == 0 && (which == 2 || h < k_heads)",
          "phase 1 conv snapshots: slice 0 only, and q/k only below k_heads, as today")
    s.has(phase2, "for (int tc = t; tc < 3 * kDim; tc += kDim) {", "phase 2 walks the head's 384 channels for the tail")
    s.has(phase2, "st[0] = a0;", "phase 2: the convolution tail is written by its owner, one channel a thread")
    s.eq(cu.count("(which == 2 || h < k_heads)"), 6,
         "every dedup guard: conv snapshots and tails in both old bodies, phase 1 snapshot, phase 2 tail")
    s.has(cu, "if (which == 2 || h < k_heads)", "conv tail writes stay deduped to today's owner")

    # --- trait 1 in the old bodies, and trait 2 in every body that decays.
    s.has(fused, "v * sigmoid(shg[pp][t])", "row-loop epilogue keeps sigmoid(z), trait 1")
    s.has(onerow, "v * sigmoid(shg[t])", "one-row epilogue keeps sigmoid(z), trait 1")
    s.has(cu, "decay_s[pp] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);",
          "row-loop and phase-1 decay: softplus times stored a[h], once")
    s.has(cu, "decay_s = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);",
          "one-row decay: softplus times stored a[h], once")
    s.eq(cu.count("decay_s[pp] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * ah);"), 2,
         "exactly the row-loop and phase-1 decay lines carry the stored value, once each")
    s.lacks(cu, "-ah", "the stored decay value is never negated")
    s.lacks(cu, "expf(ah", "the stored decay value is never exponentiated again")

    # --- the arm: exact "1", read once, default off.
    s.has(hpp, "inline constexpr int kGdnStepSplitSlices = 4;", "four column slices a head")
    s.has(hpp, "inline constexpr int kGdnStepSplitThreads = 256;", "256 threads a phase-1 block")
    s.has(hpp, "inline constexpr int kGdnStepSplitMaxRows = kGdnFusedMaxRows;", "the split ceiling is the fused ceiling")
    s.has(hpp, "return value != nullptr && value[0] == '1' && value[1] == '\\0';",
          "exact \"1\" only arms the split; unset is off")
    s.eq(cu.count('std::getenv("HYPER_QWEN4_GDN_STEP_SPLIT")'), 1, "the arm is read once, in this file")
    s.has(cu, "return gdn_step_split_arm_on(std::getenv(\"HYPER_QWEN4_GDN_STEP_SPLIT\"))",
          "the read-once switch is the header's exact-1 rule")
    s.lacks(split_cfg, "atoi", "the split arm is never atoi != 0: only exact \"1\" arms it")
    s.has(dispatch, "if (!gdn_step_split_on()) return false;", "dispatch declines before anything when the arm is off")
    s.has(dispatch, "if (!gdn_step_split_use(rows)) return false;", "rows outside the fused ceiling refuse the split")

    # --- scratch: preallocated outside capture, allocated once, never moved or released.
    s.has(cu, "static thread_local StepSplitScratch s;", "the scratch is owned thread-locally in the gdn file")
    s.eq(cu.count("cudaMalloc"), 1, "the only allocation in the file is the split scratch")
    s.lacks(cu, "cudaFree", "the scratch is never released or regrown: a captured graph may bake its address")
    s.has(scratch, "size_t(kGdnStepSplitMaxRows) * size_t(n_head) * size_t(kDim)",
          "the scratch is sized once for the widest fused call of its n_head")
    s.check(scratch.index("cudaStreamIsCapturing") < scratch.index("cudaMalloc("),
            "no allocation inside a capture: the capture check precedes the only cudaMalloc")
    s.has(scratch, "GDN_STEP_SPLIT_SCRATCH_REFUSED_CAPTURE", "capture refusal is named")
    s.has(scratch, "GDN_STEP_SPLIT_SCRATCH_REFUSED_CAPACITY", "capacity refusal is named")
    s.has(scratch, "GDN_STEP_SPLIT_SCRATCH_REFUSED_ALLOC", "allocation refusal is named")
    s.has(dispatch, "GDN_STEP_SPLIT_ROWS_REFUSED", "row-count refusal is named")
    s.check(dispatch.index("if (!gdn_step_split_use(rows))") < dispatch.index("gdn_step_split_phase1_kernel<<<"),
            "the row refusal precedes every launch")
    s.check(dispatch.index("gdn_step_split_phase1_kernel<<<") < dispatch.index("gdn_step_split_epilogue_kernel<<<"),
            "phase 1 is enqueued before phase 2 on the caller's stream")

    # --- arm-off identity: the split is attempted first and declines, today's launches stand.
    s.check(fused_entry.index("gdn_step_split_launch(proj") < fused_entry.index("gdn_fused_generic(proj"),
            "gdn_fused: the split attempt precedes the generic launch it may replace")
    s.check(fused_entry.index("gdn_step_split_launch(proj") < fused_entry.index("gdn_1row_kernel<<<"),
            "gdn_fused: the split attempt precedes the one-row launch it may replace")
    s.check(tab_entry.index("gdn_step_split_launch(proj") < tab_entry.index("gdn_fused_kernel<<<"),
            "gdn_fused_tab: the split attempt precedes the launches it may replace")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
