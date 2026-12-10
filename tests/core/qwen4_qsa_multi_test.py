"""tests/core/qwen4_qsa_multi_test.py - Qwen4's long-context decode select arm, and what it may not do.

The QSA indexer's work grows with the context: one CTA a row spends 348 us on one selection over a
32768-block field (attention/qsa/select.cu, the coop-grid note), and the engine's recorded mask walk at
131072 tokens is 2.0 ms a row (AGENTS.md section 4).  Strata answers the select and the score the same way,
with STRATA_SELECT_LONG (engine/src/core/verify.cpp :226-243, the scratch carve at :1347-1348): a decode
window's top-k over several CTAs a query, and a shuffle-free 32-block block scorer, with the arm gated on
qsa_topk_multi_scratch_ints() answering more than 0 - a build without those kernels carves no scratch and
refuses the arm by name.

This unit carries the same shape now that both halves exist.  The arm
(HYPER_QWEN4_QSA_MULTI, read once, off) picks the pair for a decode window; the score half is the
staged 32-block tile (score.cu) and the select half is hist/count/emit across 32 CTAs a query
(select.cu).  Slice C-3C wires the eager caller: model/attend.cpp hands the pair its device
position (Engine::at_) when the arm is on and the rows are 1..8 of one sequence, so an eager decode
can take it.  What this test pins is that the arm off, or any gate refusal, leaves the selection
exactly where it was.

What is pinned here:

  * the arm is read once, off by default, and refused by name in a build without the kernels;
  * the pair is carried (kQsaMultiKernels true) and the scratch is sized, one query's counters a query;
  * the scratch slot is part of the select workspace, allocated with it and null only without the pair;
  * the dispatch is asked before the capture pair, refuses a short field, an unknown shape, a KV
    selection window and a call with no device position, so today's kernels run;
  * the eager caller's position gate is all host-known and ordered arm first: the arm on, the pair
    carried, a published row table of exactly this call's rows, 1..8 rows, no row crossing, so the
    arm off or any refusal keeps today's null position and the capture pair byte for byte;
  * the stale "not the two pipelines" texts are gone from the defaults row, --help, the launcher
    row and the score half's comment, and each says the pair is carried;
  * the select half is hist/count/emit: a histogram a CTA over block ranges, one summed walk a query,
    three emit launches, and no cudaMalloc anywhere in them;
  * there is exactly one tie rule in select.cu, the radix order key with the block id in the low word,
    and every kernel ranks through it: no second key, no second order;
  * the fallback is today's capture pair, cooperative grid and one-CTA row kernel, untouched;
  * --defaults prints the arm's row and --help names the variable.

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
    s = Suite("qwen4_qsa_multi")
    hpp = (SRC / "attention/qwen4_qsa.hpp").read_text(encoding="utf-8")
    sel = (SRC / "attention/qsa/select.cu").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    att = (SRC / "model/attend.cpp").read_text(encoding="utf-8")
    flags_py = (DEV / "launcher/newlab/hyperlab/services/flags.py").read_text(encoding="utf-8")

    # --- the arm: one read, a compiled default of off, and a refusal by name when the kernels are absent.
    s.has(hpp, "inline constexpr bool kQsaMultiKernels = true;",
          "this build states it carries the long decode pair")
    s.has(hpp, "inline constexpr bool kQsaMultiArmDefault = false;", "the arm's compiled default is off")
    s.has(hpp, "inline constexpr int kQsaMultiCtas = 32;", "the CTAs a query cap is the engine's own constant")
    s.has(sel, 'std::getenv("HYPER_QWEN4_QSA_MULTI")', "the arm is read by its own name")
    s.has(sel, "if (v == nullptr || std::atoi(v) == 0) return false;", "the arm is on only for a non-zero value")
    s.has(sel, "if (!kQsaMultiKernels || qsa_multi_scratch_ints(1) <= 0) {",
          "a build without the pair refuses the arm, as upstream's select_long_on() does")
    s.has(sel, "which this build does not carry; ignored\\n",
          "the refusal is printed by name, once, not skipped silently")

    # --- sizing: 0 without the kernels, so a build without the pair still carves nothing.
    s.has(sel, "if (!kQsaMultiKernels || nq <= 0) return 0;", "the scratch size is the whole gate")
    s.has(sel, "const int64_t q = nq < kQsaMultiMaxQueries ? nq : kQsaMultiMaxQueries;",
          "a size above the query cap is clamped, as the emit's scan assumes")
    s.has(sel, "constexpr int kMtQInts = kMtCnt + kMtWAround + 64;", "the scratch layout is upstream's per-query block")
    s.has(sel, 'static_assert(kQsaMultiCtas * 8 <= 256, "the emit sums the earlier CTAs\' warp counts one a thread");',
          "the emit's scan bound is asserted, not hoped for")

    # --- the scratch slot: part of the workspace, sized with it, null while the size is 0.
    s.has(hpp, "int32_t* mt = nullptr;", "the workspace carries the long pair's scratch")
    s.has(hpp, "bool mt_ready() const { return mt != nullptr; }", "the slot's readiness has one read")
    s.has(sel, "const size_t mtb = (size_t) qsa_multi_scratch_ints(kQsaSelectRowsCap) * sizeof(int32_t);",
          "the workspace is sized from the same function")
    s.has(sel, "(base != nullptr && mtb != 0)", "a zero size leaves the slot null, so nothing else can take a call")
    s.has(sel, "return a8(mt_off + mtb);", "a zero size adds nothing, so today's workspace bytes do not move")
    s.has(sel, "ws->mt = nullptr;", "destroy clears the slot")

    # --- the gate: the arm, the scratch, a decode window, a field past the coop floor.  Pure, in one place.
    s.has(hpp, "bool qsa_multi_ok(int rows, int score_stride, const QsaSelectWorkspace& ws);",
          "the gate is declared so a test reads what the engine reads")
    s.has(sel, "if (!qsa_multi_arm()) return false;   // off: one cached bool a call and nothing else",
          "the off path reads one cached bool and nothing else")
    s.has(sel, "if (!kQsaMultiKernels || !ws.mt_ready()) return false;",
          "a build without the pair, or a workspace without the scratch, declines")
    s.has(sel, "if (rows < 1 || rows > kQsaSelectRowsCap) return false;", "a row count past a window declines")
    s.has(sel, "if (score_stride < kQsaSelCoopMin) return false;   // a short field: one CTA a row is the cheaper grid",
          "a small context declines and keeps today's cheaper grid")

    # --- the dispatch: asked first, refuses an unknown shape or no position, and leaves today's path.
    s.has(hpp, "bool qsa_multi_select_rows_packed(const float* d_score, int score_stride, int rows, int64_t pos0, int32_t* d_sel,",
          "the one dispatch is declared")
    s.has(sel, "if (!qsa_multi_ok(rows, score_stride, *ws)) return false;", "the dispatch asks the one gate")
    s.has(sel, "if (ratio != kQsaRatio || n_top != kQsaTopBlocks) return false;",
          "a shape the long pipeline does not carry declines")
    s.has(sel, "if (sink_blocks != 0 || local_blocks != 0) return false;",
          "the KV selection window declines: the long pipeline does not rank a reserved range")
    s.has(sel, "if (qsa_multi_select_rows_packed(d_score, score_stride, rows, pos0, d_sel, sel_stride, d_tail, ws, ratio, n_top,",
          "the packed row-batch selector asks the long dispatch")
    ask = sel.index("if (qsa_multi_select_rows_packed(d_score, score_stride, rows, pos0, d_sel, sel_stride, d_tail, ws, ratio, n_top,")
    capture = sel.index("static const bool capture_select = [] {")
    row_kernel = sel.index("qsa_select_rows_packed_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(")
    s.check(ask < capture, "the long arm is asked before a graph bakes the two-launch capture route")
    s.check(capture < row_kernel, "and the fallback is still today's row kernel, after it")

    # --- the select half: hist, count, emit, eight byte passes of the one order key.
    s.has(sel, "qsa_multi_hist_kernel<<<grid, kQsaSelThreads, 0, s>>>(",
          "the histogram is a plain multi-CTA launch")
    s.has(sel, "qsa_multi_count_kernel<<<rows_grid, kQsaSelThreads, 0, s>>>(",
          "the summed walk is one CTA a query")
    s.has(sel, "qsa_multi_emit_count_kernel<<<grid, kQsaSelThreads, 0, s>>>(",
          "the emit counts the threshold keys across the grid")
    s.has(sel, "qsa_multi_emit_scan_kernel<<<rows_grid, kQsaSelThreads, 0, s>>>(",
          "one CTA scans the counts into ascending offsets")
    s.has(sel, "qsa_multi_emit_write_kernel<<<grid, kQsaSelThreads, 0, s>>>(",
          "the compaction writes ascending ids in the mask layout")
    s.has(sel, "for (int pass = 0; pass < 8; ++pass) {", "the walk keeps the order key's eight byte passes")
    s.has(sel, "if (at == nullptr) return false;", "a call with no device position keeps today's path")
    s.has(sel, "rows must be consecutive in", "the consecutive-row contract is stated in place")
    s.has(sel, "if (row >= rows) return;", "a CTA past the row window returns")
    hist_at = sel.index("__global__ void qsa_multi_hist_kernel(")
    write_at = sel.index("__global__ void qsa_multi_emit_write_kernel(")
    pair = sel[hist_at:sel.index("\n}\n", write_at)]
    s.lacks(pair, "cudaMalloc", "no launch in the pair allocates device scratch")
    s.eq(sel.count("qsa_order_key(sc[b]"), 4,
          "hist, emit count and emit write rank through the one key, as the capture partial does")
    s.has(sel, "if (!(s == s)) return (0xFFFFFFFFull << 32) | (uint64_t) block;",
          "the pair's keys carry the NaN-last law too")

    # --- the fallback is today's kernels, untouched: the capture pair, the coop grid, the one-CTA select.
    s.has(sel, "qsa_select_partial_kernel<<<dim3((unsigned) (rows * slices)), kQsaSelThreads, 0, (cudaStream_t) stream>>>(",
          "the capture pair's pass A is still today's")
    s.has(sel, "qsa_select_merge_kernel<<<dim3((unsigned) rows), kQsaSelThreads, 0, (cudaStream_t) stream>>>(",
          "the capture pair's pass B is still today's")
    s.has(sel, "qsa_select_coop_rows_packed_kernel<false>", "the eager cooperative grid is still today's")
    s.has(sel, "qsa_select_rows_packed_kernel<false><<<grid, kQsaSelThreads, 0, (cudaStream_t) stream>>>(",
          "the one-CTA-a-row kernel is still today's last resort")

    # --- the tie rule: one order key, block id in the low word, ties to the lower id.  The long dispatch
    #     must not grow a second one.  A changed tie changes which blocks are attended.
    s.eq(sel.count("uint64_t qsa_order_key(float"), 1, "select.cu carries exactly one order key")
    s.has(sel, "const uint32_t desc = ~u;  // descending score: the best key is the smallest",
          "the key's high word is the descending score")
    s.has(sel, "return ((uint64_t) desc << 32) | (uint64_t) block;",
          "the block id is the low word, so an equal score keeps the lower id")
    s.has(sel, "// lower block id, because qsa_order_key puts the complemented score in the high word and the block id in",
          "the tie rule is stated in words, not only in code")
    s.has(sel, "// compaction walks the bitmap in ascending block order.",
          "the compaction's order is the id order the tie rule relies on")
    s.has(sel, "if (key != kQsaSelNone && key <= threshold) {", "the merge keeps every candidate at the threshold")
    s.has(sel, "if (keys[b] <= prefix) atomicOr(&bmp[b >> 5], 1u << (b & 31));",
          "the one-CTA path keeps every block at its k-th key")
    d_at = sel.index("bool qsa_multi_select_rows_packed(")
    d_body = sel[d_at:sel.index("\n}\n", d_at)]
    s.lacks(d_body, "qsa_order_key(", "the long dispatch builds no order key of its own")
    s.lacks(d_body, "__float_as_uint", "the long dispatch ranks nothing itself")
    s.lacks(d_body, "atomicOr", "the long dispatch marks no bitmap of its own")
    s.has(d_body, "the same order key qsa_select_one walks",
          "the dispatch states the pair keeps the one tie rule")

    # --- both halves are carried, and they rank only through the one key.
    s.has(hpp, "select half is hist/count/emit over a query's block ranges",
          "the header says the pair is carried")
    s.has(hpp, "inline constexpr bool kQsaMultiKernels = true;", "the compiled pair flag is on")
    s.has(sel, "uint32_t* bins = reinterpret_cast<uint32_t*>(base) +", "a CTA counts into its own 256-bin row")
    s.has(sel, "const int k = qsa_window_span(n, n_top, 0, 0).total;",
          "the long walk takes k from the one derivation")
    s.has(sel, "for (int i = total + (int) threadIdx.x; i < sel_stride; i += (int) blockDim.x) ids[i] = -1;",
          "the compaction pads the mask layout with -1")

    # --- slice C-3A: kernel A, the staged 32-block score tile.  score.cu owns the kernel and its own half of the
    #     gate; the select half now lands above, so the pair is complete and the compiled flag is true.
    score = (SRC / "attention/qsa/score.cu").read_text(encoding="utf-8")
    body_at = score.index("__global__ void qsa_score_packed_stage_kernel(")
    body = score[body_at:score.index("\n}\n", body_at)]

    s.has(score, "constexpr int kQsaStageBlocks = 32;", "the staged tile holds 32 blocks")
    s.has(score, "constexpr int kQsaStageRows = 8;", "the staged tile holds a decode window's rows")
    s.has(body, "__shared__ float kst[kQsaStageBlocks * kQsaDim];", "the key tile is staged in shared")
    s.has(body, "__shared__ float qsh[kQsaHeads * kQsaDim];", "the row's query is staged in shared")
    s.has(score, "static_assert(kQsaStageKeyBytes == 16384,", "the key stage is the design's 16,384 B")
    s.has(score, "static_assert(kQsaStageQueryBytes == 2048,", "the query stage is the design's 2,048 B")
    s.eq(body.count("qsa_packed_elem<Fmt>("), 1, "the key is dequantised once, in staging, not in the block loop")
    s.has(body, "const float k0 = kt[lane], k1 = kt[lane + 32], k2 = kt[lane + 64], k3 = kt[lane + 96];",
          "the inner loop reads the staged fp32 tile")
    s.has(body, "__shfl_down_sync(0xffffffffu, s, step)", "the shuffle reduction is retained")
    s.has(body, "const float lo = __fadd_rn(__fmul_rn(q0[h], k0), __fmul_rn(q2[h], k2));",
          "the dot's first half keeps the control's exact order")
    s.has(body, "const float hi = __fadd_rn(__fmul_rn(q1[h], k1), __fmul_rn(q3[h], k3));",
          "the dot's second half keeps the control's exact order")
    s.has(body, "if (lane == 0) out[b] = acc * scale;", "the scale stays the last step")
    s.has(body, "if (b >= nc) {", "the -INFINITY sentinel is kept a row")
    s.lacks(body, "cudaMalloc", "the staged tile allocates no device scratch")
    s.lacks(score, "cudaMalloc", "score.cu calls cudaMalloc nowhere, so the slice adds none")

    s.has(score, "constexpr bool kQsaScoreStaged = true;", "the score half of the gate is carried here")
    s.has(score, "bool qsa_score_stage_arm() {", "one helper owns the score half's gate")
    s.has(score, 'std::getenv("HYPER_QWEN4_QSA_MULTI")', "the same arm name gates the score half")
    s.has(score, "return kQsaScoreStaged && on;", "the gate is the arm and the carried score half")
    s.has(score, "if (rows <= kQsaWindowRows && qsa_score_stage_arm()) {",
          "only a decode window takes the staged tile")
    gate_at = score.index("if (rows <= kQsaWindowRows && qsa_score_stage_arm()) {")
    window_at = score.index("if (rows <= kQsaWindowRows) {", gate_at + 1)
    s.check(gate_at < window_at, "a gate refusal falls through to today's window kernel")
    s.has(score, "qsa_score_packed_window_kernel<true, kQsaPackedQ8><<<grid", "the window kernel is untouched")
    s.has(score, "qsa_score_packed_warp_kernel<true, kQsaPackedQ8><<<grid", "the prompt warp kernel is untouched")

    # --- slice C-3C: the eager caller hands the pair its device position.  The gate is all host-known and
    #     ordered arm first, so the arm off reads one cached bool and today's null position stays byte for byte.
    s.has(att, "const bool pair_pos = qwen4::qsa_multi_arm() && qwen4::kQsaMultiKernels && rows_of_ != nullptr &&",
          "the eager position gate asks the arm first, then the compiled pair and the row table")
    s.has(att, "n_rows_of_ == n && n >= 1 && n <= 8 && !qwen4::rows_cross(rows_of_, n);",
          "the gate keeps the design's rows 1..8 and the one-sequence contract")
    gate_at = att.index("const bool pair_pos =")
    gate = att[gate_at:att.index(";", gate_at)]
    s.check(gate.find("qsa_multi_arm()") < gate.find("kQsaMultiKernels") < gate.find("rows_of_ != nullptr") <
            gate.find("n_rows_of_ == n") < gate.find("n >= 1 && n <= 8") < gate.find("rows_cross(rows_of_, n)"),
            "the gate's conjuncts are ordered arm, pair, row table, rows, consecutive")
    s.has(att, "const long long* pos_at = (recording_ || pair_pos) ? at_ : nullptr;",
          "a recorded launch and the gated eager pair are the only two ways at_ is passed")
    s.lacks(att, "const long long* pos_at = recording_ ? at_ : nullptr;",
            "the old recording-only ternary is gone, not left beside the gate")
    s.has(att, '#include "runtime/ple_rows.hpp"', "the one row-crossing law is the one attend.cpp includes")
    s.has(sel, "if (capture_select && at && rows >= 1 && rows <= kQsaWindowRows && score_stride >= kQsaSelCoopMin &&",
          "the capture pair's own gate is untouched, so a refused gate still lands there")

    # --- the stale "not the two pipelines" texts: the pair is carried, and the eager caller is wired.
    s.has(defaults, "carries both pipelines, the scratch and the arm",
          "the --defaults row says the pair is carried")
    s.lacks(defaults, "not the two pipelines", "the --defaults row no longer claims the pipelines are absent")
    s.has(main_cpp, "carries both pipelines and the scratch", "the --help line says the pair is carried")
    s.lacks(main_cpp, "not the two pipelines", "the --help line no longer claims the pipelines are absent")
    s.has(flags_py, "an eager 1..8-row window of one sequence hands over its positions",
          "the launcher row says the eager caller hands over its positions")
    s.lacks(flags_py, "not the two pipelines", "the launcher row no longer claims the pipelines are absent")
    s.has(score, "the select half landed in select.cu (slice C-3B) and kQsaMultiKernels (qwen4_qsa.hpp) is true",
          "the score half's comment states the carried pair")
    s.lacks(score, "the select half is still absent",
            "the score half's comment no longer claims the select half is absent")
    s.lacks(score, "stays false and no selection path arms",
            "the score half's comment no longer says the compiled flag is false")

    # --- the arm is registered where every arm must be.
    s.has(defaults, '{"qsa-multi", default_qsa_multi,', "the arm has a --defaults row")
    s.has(defaults, "qwen4::kQsaMultiKernels && qwen4::kQsaMultiArmDefault",
          "the printed default is the compiled constants, not a shell's variable")
    s.has(main_cpp, "HYPER_QWEN4_QSA_MULTI", "the arm has a --help line")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
