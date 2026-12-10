"""tests/core/qwen4_multi_seg_batch_test.py - R1 slice 1: the multi-segment batch arm and its honest boundary.

Poly poly.13 fuses every active `--batch` slot's window into one launch, a slot a segment (commit
0ca03e8; RAW/ref/qwen4-upstream-2026-12-10/poly13-census.md N9: RTX 5060 8 GB batch 4 93.7 -> 100.4
t/s at 6.34 GiB, RTX 4090 batch 16 585 -> 826 t/s -- upstream's numbers, never this engine's).

This engine's step() already gathers the slots' rows, but the per-segment launches live inside the
engine: one layer_head a row, and inside it the indexer store, the QSA selection and the sparse KV read,
a row each.  That path cannot be captured today: the host KV tier's batched head drains the stream
inside attn(), which is illegal inside a capture, and the attention layers already run eager for it.

Slice 1 lands the arm (HYPER_QWEN4_MULTI_SEG_BATCH, off by default) and its dispatch: armed, the step
names the seam and the blocker once and then runs today's engine calls byte for byte.  This test pins
the arm and its default, that no branch claims a fused window, the seam and blocker text against the
code it names, the fallback launches, and the arm's --defaults row and --help line.

Source-shape test, no card and no model.  It fails when the arm goes away, when the dispatch starts
claiming a segment it does not build, when the seam or blocker moves, when today's step calls change, or
when the arm loses its help/defaults rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_multi_seg_batch")
    serve = (SRC / "runtime/cli/serve.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    attend = (SRC / "model/attend.cpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")

    # --- the arm: one compiled default off, one environment read, the off spellings, one cached bool.
    s.has(defaults, "inline constexpr bool kEnvMultiSegBatchDefault = false;",
          "the compiled default is off")
    s.has(serve, "std::getenv(\"HYPER_QWEN4_MULTI_SEG_BATCH\")", "the arm reads its own variable")
    s.has(serve, "static const bool on = [] {", "the arm is parsed once and cached")
    s.has(serve, "if (!v || !*v) return hyper::cli::kEnvMultiSegBatchDefault;",
          "unset is the compiled default, not a second rule")
    s.has(serve, 'std::strcmp(v, "0") == 0', "=0 disarms the arm")
    s.has(serve, 'std::strcmp(v, "off") == 0', "off disarms the arm")
    s.has(serve, 'std::strcmp(v, "no") == 0', "no disarms the arm")
    s.has(serve, '#include "runtime/cli/defaults.hpp"',
          "the reader takes its compiled default from the CLI's one copy")
    s.has(serve, "const bool multi_seg = multi_seg_batch_armed();", "the serve loop reads the arm once")
    s.has(serve, "bool multi_seg_told = false;", "the report is once a run, not once a step")

    # --- the plan: a plain struct, no stream handle, and it never claims the fused launch.
    plan_at = serve.index("struct MultiSegPlan {")
    plan_end = serve.index("MultiSegPlan multi_seg_plan(")
    plan = serve[plan_at:plan_end]
    s.has(plan, "bool fused = false;", "the plan's fused flag starts false")
    s.lacks(plan, "fused = true", "the plan cannot claim a launch slice 1 does not build")
    s.lacks(plan, "cuda", "the plan is a decision, not a stream operation")
    s.lacks(serve, "p.fused = true", "no branch claims the fused launch")
    s.has(serve, "Only then may multi_seg_plan() report fused = true.",
          "the comment says when fused may become true")

    # --- the seam: the per-segment launches are named where they live, by file:line.
    s.has(serve, 'p.seam = "one layer_head a row (runtime/engine/graphs.cpp:893)',
          "the seam names the per-row head")
    s.has(serve, "indexer store (model/attend.cpp:718)", "the seam names the per-row indexer store")
    s.has(serve, "the selection (model/attend.cpp:656)", "the seam names the per-row selection")
    s.has(serve, "read (model/attend.cpp:662)", "the seam names the per-row sparse read")

    # --- the blocker: no segment-aware kernel, and the capture is refused by a stream drain.
    s.has(serve, "one active slot is one segment", "one slot is refused: no second segment to fuse")
    s.has(serve, "no segment-aware sparse indexer/attention kernel in this tree",
          "the blocker says the kernel is not in this tree")
    s.has(serve, "attn_chunk_v2_seg, verify_attn_seg, qsa_merge_seg",
          "the blocker and the next step name the upstream segment kernels")
    s.has(serve, "host KV tier's batched head drains the stream inside attn() (model/attend.cpp:380,",
          "the blocker names the stream drain that forbids a capture")
    s.has(serve, "doorbell give-up :369", "the blocker names the doorbell give-up's drain too")
    s.has(serve, "cudaStreamBeginCapture", "the blocker names the capture it is illegal inside")
    s.has(serve, "run eager for it (model/qwen4.cpp:609-616)",
          "the blocker names the layer that already runs eager for it")
    s.has(serve, "(sequence base pointer, position) descriptor array",
          "the next step names the segment descriptor the kernel takes")
    s.has(serve, "SelDoorbell poll", "the next step names the host-visible selection path")
    s.has(serve, "(layer, rows, the active segment list)",
          "the next step names the capture key the fused head needs")

    # The code the blocker names is still there, by its code: the header's line numbers are as-of-writing,
    # the names are the law, so a neighbouring change moves a number but not this test.
    sync = 'ck(cudaStreamSynchronize(cs(st_)), "qwen4 indexer selection to the host");'
    s.check(attend.count(sync) >= 2, "attn() still drains the stream for the selection (blocking and give-up)")
    s.has(attend, "idx_run(Bb, rp, 1, false);", "attn() still selects a row a launch in the sparse path")
    s.has(attend, "sparse_read(Bb, rp, 1,", "attn() still reads the sparse KV a row a launch")
    s.has(attend, "qwen4::qsa_store_raw_fmt(idx_kraw_ + (size_t) r * (size_t) dim, cache, rows_of_[r].pos, 1, dim,",
          "idx_store_keys() still stores a row a launch")
    s.has(graphs, "replayed(L.heads, head, [&] { layer_head(L, il, 1); });",
          "step() still takes a row's head on its own")
    s.has(graphs, "layer_head(L, il, 1);", "step() still runs a row's head eagerly when it is not recorded")
    s.has(qwen4_cpp, "if (!blocks_[il].gdn) layers_[il].fixed = false;",
          "an attention layer still refuses the recording with the host tier on")

    arm_at = graphs.index("if (batch_heads() && R > 1) {")
    # The arm's own else is written at the arm's indentation: since S2 the one-call head holds an inner
    # if/else (recorded vs eager) first, so the search is anchored to the arm's column, not any "} else {".
    row_head_at = graphs.index("\n        } else {", arm_at)
    s.check(graphs.index("layer_head(L, il, 1);", row_head_at) > row_head_at,
            "the per-row head is the else branch of the one-call head, as the comment says")

    # --- the fallback: today's two engine calls are still the ones both arms run.
    s.has(serve, "engine.draft_many(seqs.data(), feed.data(), (int) seqs.size(), guess.data(), (spec_cost && subset_off) ? guess_prob.data() : nullptr);",
          "the guess pass is still drafted before the step")
    s.has(serve, "engine.step(seqs.data(), feed.data(), (int) seqs.size(), guess.data());",
          "the guessing step is still taken")
    s.has(serve, "engine.step(seqs.data(), feed.data(), (int) seqs.size());",
          "the plain step is still taken")
    s.has(serve, "engine.keep_step(kept.data());", "the step's kept rows are still settled")
    report_at = serve.index("if (multi_seg && !multi_seg_told) {")
    try_at = serve.index("try {", report_at)
    report = serve[report_at:try_at]
    s.lacks(report, "engine.", "the armed report calls no engine method: the step is unchanged")
    s.check(report_at < serve.index("engine.step(seqs.data(), feed.data(), (int) seqs.size());", report_at),
            "the arm's report sits before the step it does not change")

    # --- the arm is registered where every arm must be: --defaults row and --help line.
    s.has(defaults, "inline std::string default_multi_seg_batch(const Args&) {", "the row has a reader")
    s.has(defaults, 'static_assert(!kEnvMultiSegBatchDefault, "the multi-segment batch window is off by default");',
          "the reader refuses a default that is not off")
    s.has(defaults, "return default_on_off(kEnvMultiSegBatchDefault);",
          "the row prints the same constant the reader falls back to")
    s.has(defaults, '{"multi-seg-batch", default_multi_seg_batch,', "the arm has a --defaults row")
    s.has(defaults, "no segment-aware kernel yet, so an armed step names its blocker",
          "the row says what the arm does today")
    s.has(defaults, "(default off)", "the row prints the arm as off")
    s.has(main_cpp, "HYPER_QWEN4_MULTI_SEG_BATCH off: =1 asks for one capture/launch over every active --batch",
          "the arm has a --help line")
    s.has(main_cpp, "so an armed step names its blocker and runs",
          "the --help line says the one launch is not taken yet")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
