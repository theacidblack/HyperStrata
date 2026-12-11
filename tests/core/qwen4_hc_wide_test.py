"""tests/core/qwen4_hc_wide_test.py - the decode-window widening of the small hyper-connection kernels.

At one decode row the shipped path's small kernels sit on a handful of SMs: hc_pre_q8 is one block, the
gated mean is eight, the folded up mean is sixteen, and the float4 tail write is two, against 46 SMs.
Inside the decode window (rows <= kHcFastRows) those launches now use smaller blocks - pre: one warp a
32-block, mean/up/combine: 64 threads - so one row spreads over more SMs.  Every per-row walk is unchanged:
a channel's stream fold still walks s = 0..hc-1 through hc_gate_mean_add, a 32-block's Q8_1 quantizer
still maps lane to the same element, and a down row's dot still walks its blocks on one warp.  Past the
window every launch keeps its old 256-thread block.

Refused by name, and pinned unchanged here: widening hc_norm, hc_norm_q8, hc_combine_norm,
hc_combine_norm_q8 or hc_merge_inject_norm across blocks.  Splitting their grouped RMS sum would add
per-block partials in a different tree than the pinned 256-partial pairwise order, and the fused
write-backs read and write the same stream in place, so a channel-sliced tile could read a neighbour
tile's written values for its sum.  The HYPER_QWEN4_HC_FUSED / TWO_LAUNCH / RPW1 arms are untouched.

Source-shape plus the header's own grid formulas evaluated at the shipped shape: no card, no model,
no build.  A revert of the block sizes or the launch threads fails the arithmetic checks below.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def slice_fn(text: str, start_at: str, end_at: str) -> str:
    """The source between two markers; a missing marker raises rather than pinning nothing."""
    start = text.index(start_at)
    return text[start:text.index(end_at, start)]


def const_int(text: str, name: str) -> int:
    m = re.search(rf"constexpr int {name} = (\d+);", text)
    if m is None:
        raise AssertionError(f"missing constexpr int {name}")
    return int(m.group(1))


def main() -> int:
    s = Suite("qwen4_hc_wide")
    hpp = (SRC / "hyper_connections/qwen4_hc.hpp").read_text(encoding="utf-8")
    cu = (SRC / "hyper_connections/qwen4_hc.cu").read_text(encoding="utf-8")

    # --- the geometry constants and selectors live in the header, host-readable.
    fast_rows = const_int(hpp, "kHcFastRows")
    wide_pre = const_int(hpp, "kHcWidePreThreads")
    wide_mean = const_int(hpp, "kHcWideMeanThreads")
    wide_comb = const_int(hpp, "kHcWideCombineThreads")
    up_threads = const_int(hpp, "kHcReadUpThreads")
    down_warps = const_int(hpp, "kHcReadDownWarps")
    s.eq(fast_rows, 8, "the decode window is 8 rows")
    s.eq(wide_pre, 32, "the widened pre block is one warp, the Q8_1 quantizer's own warp")
    s.eq(wide_mean, 64, "the widened mean block is 64 threads")
    s.eq(wide_comb, 64, "the widened float4 tail-write block is 64 threads")
    s.eq(up_threads, 64, "the folded-mean (up) block is 64 channels, was 128")
    s.eq(down_warps, 8, "the down tile is unchanged: eight rows a block outside the RPW1 window")
    s.has(hpp, "constexpr int hc_pre_threads(int rows) { return rows > 0 && rows <= kHcFastRows ? "
               "kHcWidePreThreads : 256; }", "the pre selector widens only inside the decode window")
    s.has(hpp, "constexpr int hc_mean_threads(int rows) { return rows > 0 && rows <= kHcFastRows ? "
               "kHcWideMeanThreads : 256; }", "the mean selector widens only inside the decode window")
    s.has(hpp, "rows * ((lr + hc_pre_threads(rows) - 1) / hc_pre_threads(rows))",
          "the pre block count is rows by segments of the selected block")
    s.has(hpp, "rows * ((e + hc_mean_threads(rows) - 1) / hc_mean_threads(rows))",
          "the mean block count is rows by groups of the selected block")
    s.has(hpp, "Refused by name: widening hc_norm, hc_norm_q8, hc_combine_norm, hc_combine_norm_q8 or",
          "the header names the refused norm/write-back widening")
    s.has(hpp, "different tree than the pinned 256-partial pairwise order",
          "the refusal names the reduction order a split would change")

    # --- the same formulas, evaluated at the shipped shape (rows 1, lr 256, e 2048).
    def pre_threads(rows: int) -> int:
        return wide_pre if 0 < rows <= fast_rows else 256

    def mean_threads(rows: int) -> int:
        return wide_mean if 0 < rows <= fast_rows else 256

    def comb_threads(rows: int) -> int:
        return wide_comb if 0 < rows <= fast_rows else 256

    def ceil_div(a: int, b: int) -> int:
        return -(-a // b)

    s.eq(ceil_div(256, pre_threads(1)), 8, "hc_pre_q8 at one row: 8 blocks, was 1")
    s.eq(ceil_div(256, pre_threads(8)), 8, "hc_pre_q8 at 8 rows: 8 segments a row")
    s.eq(pre_threads(9), 256, "past the window the pre block is the old 256")
    s.eq(ceil_div(2048, mean_threads(1)), 32, "hc_mean_q8 at one row: 32 blocks, was 8")
    s.eq(mean_threads(9), 256, "past the window the mean block is the old 256")
    s.eq(9 * ceil_div(2048, mean_threads(9)), 72, "hc_mean_q8 past the window keeps 8 blocks a row")
    s.eq(ceil_div(2048, up_threads), 32, "the folded up mean at one row: 32 blocks, was 16")
    s.eq(ceil_div(512, comb_threads(1)), 8, "the float4 tail write at one row: 8 blocks, was 2")
    s.eq(comb_threads(9), 256, "past the window the tail write is the old 256")
    s.eq(ceil_div(260, down_warps), 33, "the down product at one row outside RPW1: 33 blocks, unchanged")

    # --- trait maths untouched: the same expressions the widened kernels call.
    s.has(hpp, "return z / (1.f + expf(-z));", "hc_silu_scaled is still silu(u/hc)")
    s.has(hpp, "return 2.f / (1.f + expf(-z / (float) hc));", "hc_inject_weight is still 2*sigmoid(z/hc)")
    s.has(hpp, "return acc + (1.f / (float) hc) * (1.f / (1.f + expf(-gate))) * xh;",
          "hc_gate_mean_add is still the 1/hc stream fold")
    s.has(hpp, "QWEN4_HC_HD inline float hc_apply(float x, float h, float b) { return x + b * h; }",
          "hc_apply is still x + b*h")

    # --- hc_pre / hc_pre_q8: segment indexing, same expressions, segment-local quantize.
    pre_k = slice_fn(cu, "__global__ void hc_pre_kernel(", "\n}\n")
    s.has(pre_k, "const int t = blockIdx.y;", "hc_pre: one block a (row, segment), row in y")
    s.has(pre_k, "const int seg = blockIdx.x;", "hc_pre: the segment in x")
    s.has(pre_k, "if (i < lr) lo[(size_t) t * lr + i] = hc_silu_scaled(row[i], hc);",
          "hc_pre: the silu element is the old expression on the same channel")
    s.has(pre_k, "for (int j = (int) threadIdx.x; j < hc; j += (int) blockDim.x)",
          "hc_pre: the inject loop keeps one element an iteration in segment 0")
    s.has(pre_k, "hc_inject_weight(row[lr + j], hc)", "hc_pre: the inject element is unchanged")

    preq_k = slice_fn(cu, "__global__ void hc_pre_q8_kernel(", "\n}\n")
    s.has(preq_k, "const int base = seg * (int) blockDim.x;", "hc_pre_q8: the segment's channel base")
    s.has(preq_k, "if (i < lr) lr_row[i] = hc_silu_scaled(row[i], hc);",
          "hc_pre_q8: the silu element is unchanged")
    s.has(preq_k, "__syncthreads();", "hc_pre_q8: the segment sync still orders its own lo writes")
    s.has(preq_k, "const int nb = span >> 5;", "hc_pre_q8: only the segment's own 32-blocks quantize")
    s.has(preq_k, "hc_q8_block(lr_row[(size_t) base + (size_t) blk_i * 32 + lane]",
          "hc_pre_q8: the quantizer's lane-to-element map is unchanged")

    pre_e = slice_fn(cu, "void hc_pre(const float* u", "\n}\n")
    s.has(pre_e, "const int th = hc_pre_threads(rows);", "hc_pre launches with the selected block")
    s.has(pre_e, "hc_pre_kernel<<<dim3((unsigned) per_row, (unsigned) rows), th,",
          "hc_pre launches one block a (row, segment)")
    s.lacks(pre_e, "hc_pre_kernel<<<rows, 256", "the one-block-a-row pre launch is gone")

    preq_e = slice_fn(cu, "bool hc_pre_q8(const float* u", "\n}\n")
    s.has(preq_e, "const int th = hc_pre_threads(rows);", "hc_pre_q8 launches with the selected block")
    s.has(preq_e, "hc_pre_q8_kernel<<<dim3((unsigned) per_row, (unsigned) rows), th,",
          "hc_pre_q8 launches one block a (row, segment)")
    s.lacks(preq_e, "hc_pre_q8_kernel<<<rows, 256", "the one-block-a-row pre_q8 launch is gone")
    s.has(preq_e, "lr > 256 || (lr & 31) != 0", "hc_pre_q8 keeps its shape refusal")

    # --- hc_mean / hc_mean_q8: the kernel bodies are unchanged; only the launch block narrows.
    mean_k = slice_fn(cu, "__global__ void hc_mean_kernel(", "\n}\n")
    s.has(mean_k, "for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], "
                  "x[(size_t) s * e + i], hc);", "hc_mean: the per-channel stream fold is unchanged")
    mean_e = slice_fn(cu, "void hc_mean(const float* gate", "\n}\n")
    s.has(mean_e, "const int th = hc_mean_threads(rows);", "hc_mean launches with the selected block")
    s.has(mean_e, "hc_mean_kernel<<<rows * per_row, th, 0, (cudaStream_t) stream>>>",
          "hc_mean launches the narrowed block")
    s.lacks(mean_e, "rows * per_row, 256", "the 256-thread mean launch is gone inside the window")

    meanq_k = slice_fn(cu, "__global__ void hc_mean_q8_kernel(", "\n}\n")
    s.has(meanq_k, "for (int s = 0; s < hc; ++s) acc = hc_gate_mean_add(acc, g[(size_t) s * e + i], "
                   "x[(size_t) s * e + i], hc);", "hc_mean_q8: the per-channel stream fold is unchanged")
    s.has(meanq_k, "int span = e - base;", "hc_mean_q8: a group still quantizes only its own span")
    meanq_e = slice_fn(cu, "void hc_mean_q8(const float* gate", "\n}\n")
    s.has(meanq_e, "const int th = hc_mean_threads(rows);", "hc_mean_q8 launches with the selected block")
    s.has(meanq_e, "hc_mean_q8_kernel<<<rows * per_row, th, 0, (cudaStream_t) stream>>>",
          "hc_mean_q8 launches the narrowed block")
    s.lacks(meanq_e, "rows * per_row, 256", "the 256-thread mean_q8 launch is gone inside the window")

    # --- the folded up mean: constant-driven, per-channel dot walk unchanged.
    up_k = slice_fn(cu, "__global__ void hc_read_up_kernel(", "\n}\n")
    s.eq(up_k.count("hc_q8_dot(up_q8 + (std::size_t) (s * e + i) * up_row, l, lr, 0, 1)"), 2,
         "hc_read_up: each stream gate is still one thread's whole-row dot, in both arms")
    s.has(up_k, "acc = hc_gate_mean_add(acc, gate[s], x[(std::size_t) s * e + i], hc);",
          "hc_read_up (latent): the fold still walks the streams in order")
    s.has(up_k, "acc = hc_gate_mean_add(acc, gate, x[(std::size_t) s * e + i], hc);",
          "hc_read_up (plain): the fold still walks the streams in order")
    fused_e = slice_fn(cu, "void hc_read_fused(const float* resid", "\n}\n")
    s.eq(fused_e.count("<<<up_grid, kHcReadUpThreads, 0, s>>>"), 4,
         "hc_read_fused: every up launch takes the header's block constant")
    s.has(fused_e, "if (h0_q8 != nullptr && (e % kHcReadUpThreads) != 0) return;",
          "hc_read_fused: the h0 image gate follows the up block, so every launched warp is full")

    # --- the float4 tail write narrows; the scalar fallback launch is unchanged.
    comb_e = slice_fn(cu, "void hc_combine(float* r", "\n}\n")
    s.has(comb_e, "const int th = hc_combine_threads(rows);", "hc_combine selects the vec4 block")
    s.has(comb_e, "hc_combine_vec4_kernel<<<grid, th, 0, (cudaStream_t) stream>>>(",
          "the vec4 tail write launches the narrowed block")
    s.has(comb_e, "hc_combine_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, h, b, hc, e, total);",
          "every vec4 refusal keeps the scalar 256-thread launch")

    # --- refused by name and pinned unchanged: the norm tree and the fused write-backs.
    norm_e = slice_fn(cu, "void hc_norm(const float* x", "\n}\n")
    s.has(norm_e, "dim3 grid(hc, rows);", "hc_norm: still one block a (row, stream)")
    s.has(norm_e, "hc_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>",
          "hc_norm: still the 256-thread tree")
    for entry_name, kern_name in (
        ("bool hc_combine_norm_q8(float* r", "hc_combine_norm_q8_kernel"),
        ("bool hc_merge_inject_norm(float* r", "hc_merge_inject_norm_kernel"),
    ):
        entry = slice_fn(cu, entry_name, "\n}\n")
        s.eq(entry.count("<<<"), 1, f"{kern_name}: the entry still issues one launch")
        s.has(entry, "dim3 grid(hc, rows);", f"{kern_name}: still one block a (row, stream)")
        s.has(entry, f"{kern_name}<<<grid, 256, 0, (cudaStream_t) stream>>>(",
              f"{kern_name}: still the 256-thread tree, not widened")
        kern = slice_fn(cu, f"__global__ void {kern_name}(", "\n}\n")
        s.has(kern, "__shared__ float red[256];", f"{kern_name}: the 256-partial reduction is unchanged")
        s.has(kern, "for (int step = blockDim.x / 2; step > 0; step >>= 1)",
              f"{kern_name}: the pairwise tree order is unchanged")

    # --- the down dot walk and the arms are untouched.
    dot = slice_fn(cu, "__device__ inline float hc_q8_dot(", "\n}\n")
    s.has(dot, "for (int b = lane; b < nb; b += lanes)", "hc_q8_dot: a row's blocks still land on the same lanes")
    s.has(dot, "acc += s * d;", "hc_q8_dot: the block fold order is unchanged")
    down_e = slice_fn(cu, "int hc_down_warps(int rows)", "\n}\n")
    s.has(down_e, "return hc_rpw1_enabled() && rows > 0 && rows <= kHcArmRows ? kHcRpwWarps : "
                  "kHcReadDownWarps;", "hc_down_warps is unchanged (RPW1 semantics untouched)")
    s.has(cu, 'arms::env_on("HYPER_QWEN4_HC_TWO_LAUNCH")', "the two-launch arm reader is untouched")
    s.has(cu, 'arms::env_on("HYPER_QWEN4_HC_RPW1")', "the RPW1 arm reader is untouched")
    s.has(cu, 'std::getenv("HYPER_QWEN4_HC_FUSED")', "the fused arm reader is untouched")

    # --- no other engine learned the widening.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("kHcWidePreThreads" not in text and "hc_pre_threads" not in text,
                f"{unit} keeps its own hyper-connection launches")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
