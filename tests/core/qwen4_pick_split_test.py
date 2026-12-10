"""tests/core/qwen4_pick_split_test.py - the fused decode pick split across blocks, ticket-merged.

The one-block pick (kernels/misc/kernels.cu, fused_pick_kernel) runs one 1024-thread block a row: on a
1-row verify window that is one SM of 46 walking the vocabulary in four passes (max, tie-min, histogram,
chunk sums).  The split arm (HYPER_QWEN4_PICK_SPLIT, on unless =0, N1/S7 in the engine TODO) hands the max and
tie-min passes to several blocks of the row, one (value, index) partial each, and the block that draws the
row's last ticket merges them in id order - the larger value, and on equality the lower index, which is the
serial scan's own rule, so a tie still goes to the lowest id.  The histogram, the top-k/top-p cut and the
draw stay in the one block: this change parallelises the argmax reduction and nothing else.

Source-shape test, no card and no model.  It fails when the split kernel, its ticket merge, the id-order
tie rule, the fallback, the arm, or the help/defaults rows go away.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_pick_split")
    kernels_hpp = (SRC / "kernels/misc/kernels.hpp").read_text(encoding="utf-8")
    kernels_cu = (SRC / "kernels/misc/kernels.cu").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the arm, declared where the dispatch and --defaults can both ask it.
    s.has(kernels_hpp, "inline bool pick_split_parse(const char* value) {", "the arm's rule is in the header")
    s.has(kernels_hpp, "bool pick_split_enabled();", "the arm's read is declared")
    s.has(kernels_cu, 'std::getenv("HYPER_QWEN4_PICK_SPLIT")', "the arm is read by its own name")
    s.has(kernels_hpp, "if (value == nullptr || value[0] == '\\0') return true;",
          "unset or empty is ON, so the default path runs the split")
    s.has(kernels_hpp, "return !(value[0] == '0' && value[1] == '\\0');",
          "only the exact word 0 disarms it; any other word stays on")

    # --- the split kernel: a slice a block, an id band so slice order is id order, a ticket merge.
    split_at = kernels_cu.index("__global__ void fused_pick_split_kernel(")
    split = kernels_cu[split_at:kernels_cu.index("\n}\n", split_at)]
    s.has(split, "const int row = int(blockIdx.x) / per_row;", "a block is one slice of one row")
    s.has(split, "const int lo = int((long long) slice * n / per_row);", "a slice is a band of ids")
    s.has(kernels_cu, "if (ov > bv || (ov == bv && oi < bi))", "the tie goes to the lower index, as the serial scan")
    s.has(split, "pick_take(((volatile const float*) g_pick_split.v[row])[k],", "the merge compares by that rule")
    s.has(split, "for (int k = 0; k < per_row; ++k)", "the last ticket merges every slice's partial")
    s.has(split, "atomicAdd(&g_pick_split.tickets[row], 1u) == unsigned(per_row - 1)",
          "the merge is drawn by the row's last ticket")
    s.has(split, "g_pick_split.tickets[row] = 0;", "the ticket is left clean for the next window")
    s.has(split, "(volatile const float*) g_pick_split.v[row]", "the merge reads the partials past the fence")
    s.has(split, "g_pick_split.v[row][slice] = v;", "a slice leaves the value it found")
    s.has(split, "g_pick_split.i[row][slice] = at;", "a slice leaves the lowest id that holds it")

    # --- the sampler is not split: histogram, top-k/top-p cut and the cumulative draw stay one block's.
    s.has(split, "atomicAdd(&shist[b], q);", "the histogram stays in the one block")
    s.has(split, "atomicAdd(&icount[b], 1);", "the top-k count stays in the one block")
    s.has(split, "const float need = fminf(fmaxf(top_p, 0.f), 1.f) * zmass;", "the top-p cut is today's")
    s.has(split, "if (chunk_pref[k] <= target) { pick_chunk = k; break; }", "the draw walks chunks in id order")
    s.has(split, "ids[row] = got >= 0 ? got : (last >= 0 ? last : top);",
          "a rounded-up uniform still falls to the last kept id")
    s.has(split, "ids[row] = top < n ? top : 0, row_max[row] = m;", "greedy is the merged argmax")
    s.has(split, "if (tid == 0) ids[row] = 0, row_max[row] = NAN;", "a poisoned row still reports nonfinite")
    s.has(split, "atomicOr(&g_pick_split.dead[row], 1u);", "the poison flag crosses the slices")

    # --- the grid is the card's, never a constant, and a refused shape keeps today's kernel.
    s.has(kernels_cu, "hyper::core::device_lane_facts(hyper::core::primary_device(), cc, smem, n)",
          "the slice count is sized from the card's SM count through the resolver")
    s.has(kernels_cu, "const int cap = std::min(kPickSplitMaxBlocks, std::max(1, sms * 2 / rows));",
          "a full window still spreads")
    s.has(kernels_cu, "if (sms <= 0 || rows <= 0) return 1;", "a card the runtime cannot describe keeps today's kernel")
    s.has(kernels_cu, "fused_pick_split_kernel<<<unsigned(rows * per_row), kPickSplitThreads, 0, cs(stream)>>>",
          "the split arm launches one block a slice")
    s.has(kernels_cu, "if (pick_split_enabled() && rows <= kPickSplitMaxRows) {",
          "the arm is gated and a row count past a window is refused")
    s.has(kernels_cu, "if (per_row > 1 && per_row <= n) {", "a row too short to slice keeps the one-block kernel")
    s.has(kernels_cu, "fused_pick_kernel<<<unsigned(rows), 1024, 0, cs(stream)>>>",
          "the fallback is today's launch, byte for byte")

    # --- the default path is still today's kernel: one block a row, indexed by blockIdx.x.
    one_at = kernels_cu.index("__global__ void fused_pick_kernel(")
    one = kernels_cu[one_at:kernels_cu.index("\n}\n", one_at)]
    s.has(one, "const float* x = logits + size_t(blockIdx.x) * n;", "the one-block pick still owns one row a block")
    s.has(one, "ids[blockIdx.x] = got >= 0 ? got : (last >= 0 ? last : top);",
          "the default draw is untouched by the split arm")
    s.check(one_at < split_at, "the split kernel is an addition, not a rewrite of the default one")
    s.check(split_at < kernels_cu.index("void fused_pick_rows("), "the split kernel is defined before its dispatch")

    # --- the arm is registered where every arm must be.
    s.has(defaults, '{"pick-split", default_pick_split,', "the arm has a --defaults row")
    s.has(defaults, "hyper::pick_split_parse(nullptr)", "the printed default is the dispatch's own answer")
    s.has(main_cpp, "HYPER_QWEN4_PICK_SPLIT", "the arm has a --help line")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
