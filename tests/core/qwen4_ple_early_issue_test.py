"""tests/core/qwen4_ple_early_issue_test.py - the PLE issue point: before the embed, not at layer 0's head.

Strata's q4lite/q4_engine.cu:1508-1937 issues its PLE rows at the TOP of the forward and collects them
at the PLE layer, so the host gather hides behind the embed and layer 0.  This engine issued them at
layer 0's head (`ple_issue_ahead()`, one layer of overlap).  HYPER_QWEN4_PLE_EARLY_ISSUE=1 moves the
issue to the top of the call in both the prompt's forward (`Engine::read()`) and the decode/forward
(`Engine::run()`), before the embed and layer 0.

Only WHEN the read starts moves.  Both issue points build their rows through one builder
(`ple_issue_rows()`), so the pages are the ones `ple_apply_span()` would ask for; the layer-1 gather,
its reap of the batch and its read-it-myself fallback are untouched; one call keeps at most one
ahead() batch, still bounded by `kPlePagesInFlight`, and the prompt read records its whole span so the
calls it makes afterwards do not hand the pool a second batch (a second ahead() reaps the first, which
waits).  A decode call records no span: a window may keep fewer rows than it fed.

The paths left where they are, and why: a layer-major prompt read (>= stage_ahead, 1024 tokens) takes
`read_ids()` at the top of read() already, which queues the whole span on the pool before layer 0; a
batched `step()` hashes each row against its own sequence, so `rows_of_` declines; a guess row has no
token of the sequence.

Fails when the arm is lost, when either call site moves back behind the embed, when the head stops
consuming the early issue (two batches), when the shared row builder or a bound is dropped, or when the
arm loses its --defaults row and --help line.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def slice_fn(text: str, start: int, close: str = "\n}\n") -> str:
    end = text.index(close, start)
    return text[start:end]


def main() -> int:
    s = Suite("qwen4_ple_early_issue")
    ple_hpp = (SRC / "ple/qwen4_ple.hpp").read_text(encoding="utf-8")
    header = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    model = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")
    block = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    prompt = (SRC / "runtime/engine/prompt.cpp").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the arm: one name, one reader, on by default, off only on the exact word "0".
    s.has(ple_hpp, "inline constexpr bool kPleEarlyIssueDefault = true;",
          "the arm's compiled default is on (2026-12-10): =0 is the control")
    s.has(model, 'std::getenv("HYPER_QWEN4_PLE_EARLY_ISSUE")', "the reader reads the arm's name")
    s.has(model, "if (v != nullptr && v[0] == '0' && v[1] == '\\0') return false;",
          "the exact word 0 is the control arm at any default")
    s.has(model, "static const bool armed = ple_early_issue_armed();",
          "the arm is read once, not on every call")

    # --- the interface: an advisory hook, false by default, so no other unit can move.
    s.has(engine_hpp, "virtual bool ple_early_issue(const int32_t* tokens, int n, bool cover) {",
          "the Engine interface offers ple_early_issue(), with the whole-span flag")
    start = engine_hpp.index("virtual bool ple_early_issue(")
    s.has(slice_fn(engine_hpp, start, "\n    }\n"), "return false;",
          "the interface's answer is false: the head's own issue stays the fallback")
    s.has(header, "bool ple_early_issue(const int32_t* tokens, int n, bool cover) override;",
          "Qwen4 overrides the hook")
    s.has(model, "bool Qwen4::ple_early_issue(const int32_t* tokens, int n, bool cover) {",
          "the Qwen4 reply has a body")
    s.has(header, "bool ple_early_issued_ = false;",
          "one flag marks the call's rows as already in flight")
    s.has(header, "int ple_early_seq_ = -1;",
          "the batch's sequence is recorded, so another request's prompt is not read as covered")
    s.has(header, "int64_t ple_early_pos_ = -1, ple_early_end_ = -1;",
          "the span the batch covers is recorded, so a call inside it does not re-issue")

    # --- one row builder for both issue points: the pages cannot drift from the gather's.
    s.has(model, "bool Qwen4::ple_issue_rows(const int32_t* tokens, int64_t base_pos, int n) {",
          "the shared row builder exists")
    s.has(model, "return ple_.ahead(rows.data(), n * nhead);",
          "the builder hands the pool one ahead() batch")
    s.has(model, "(void) ple_issue_rows(tok_, pos_, n);",
          "layer 0's head issue runs through the same builder")
    s.has(model, "const bool issued = ple_issue_rows(tokens, pos_, n);",
          "the early issue runs through the same builder")
    s.lacks(slice_fn(model, model.index("bool Qwen4::ple_issue_rows(")), "ple_.gather(",
            "the issue point never gathers: the layer-1 gather and its fallback are unchanged")

    # --- prompt path: at the top of Engine::read(), after read_ids() and before any embed.
    rstart = prompt.index("bool Engine::read(const int32_t* tokens, int n,")
    read = slice_fn(prompt, rstart)
    s.has(read, "read_ids(tokens, n);", "the prompt read still queues its span on the pool first")
    issue = "(void) ple_early_issue(tokens, n, true);"
    s.has(read, issue, "the prompt forward issues its whole span early, as a cover")
    s.check(read.index("read_ids(tokens, n);") < read.index(issue),
            "the early issue comes after read_ids(), which a short read declines")
    s.check(read.index(issue) < read.index('"embed"'), "the early issue is before the first embed")
    s.check(read.index(issue) < read.index("for (int k = 0, il = lo_"),
            "the early issue is before the first layer, not at layer 0's head")
    s.eq(prompt.count("ple_early_issue("), 1,
         "the prompt path has exactly one early issue call site")

    # --- decode path: in Engine::run(), after cover() and before the embed and the first layer.
    ustart = graphs.index("void Engine::run(const int32_t* tokens, int n) {")
    run = slice_fn(graphs, ustart)
    dcall = "(void) ple_early_issue(tokens, n, false);"
    s.has(run, dcall, "the decode forward issues its own span early, with no cover")
    s.check(run.index("cover(pos_ + n);") < run.index(dcall),
            "the early issue comes after cover(), so no cache maps under an in-flight batch")
    s.check(run.index(dcall) < run.index('"eval"'),
            "the early issue is before the sync that drains the previous call")
    s.check(run.index(dcall) < run.index('ck(cudaMemcpyAsync(r_, h_r_'),
            "the early issue is before the embed upload")
    s.check(run.index(dcall) < run.index("const auto up = [&](int il, int m"),
            "the early issue is before the first layer's head")
    s.eq(graphs.count("ple_early_issue("), 1,
         "the run path has exactly one early issue call site")

    # --- the issue points that stay where they are, and why.
    sstart = graphs.index(
        "void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {")
    s.lacks(slice_fn(graphs, sstart), "ple_early_issue",
            "a batched step() keeps its own point: its rows hash against their own sequences")
    s.lacks(decode, "ple_early_issue(", "the draft helpers keep their own points: a guess row has no token")
    s.has(model, "if (!armed || !ple_on_ || tokens == nullptr || rows_of_ != nullptr || n <= 0 || n > kPleChunk || seq < 0 ||",
          "the early issue declines a cross-sequence call and a span past the block's scratch")
    s.has(model, "        lo_ != 0) {",
          "an engine without layer 0 never queues a batch no gather on it would reap")
    s.has(model, "if (seq == ple_early_seq_ && pos_ >= ple_early_pos_ && pos_ + n <= ple_early_end_) {",
          "a call inside the issued span is not handed a second batch")
    s.has(model, "if (issued && cover) {",
          "only a prompt read's whole span is recorded; a decode or window call records none")

    # --- fallback: the head consumes the early issue, and issues itself when there was none.
    hstart = block.index("void Qwen4::layer_head(")
    head = slice_fn(block, hstart)
    s.has(head, "const bool issued_early = ple_early_issued_;",
          "layer 0's head reads the early-issue flag")
    s.has(head, "if (!issued_early) ple_issue_ahead(n);",
          "the head issues only when the forward did not, so one call keeps one batch")
    s.has(head, "if (il == lo_ && lo_ + 1 == 1 && ple_on_) {",
          "the consume is the same first-layer gate the issue always had")
    s.has(model, "void Qwen4::ple_issue_ahead(int n) {", "the head's own issue point survives as the fallback")

    # --- the in-flight bound: no new queue, the one ahead() batch and its page bound are unchanged.
    s.has(ple_hpp, "inline constexpr int kPlePagesInFlight = 16384;",
          "the in-flight page bound is the one the reader already had")
    s.has(model, "kPlePagesInFlight pages",
          "the early issue says it is bounded by that same page count")
    s.eq(ple_hpp.count("InFlight = "), 1, "the early issue added no second in-flight bound")

    # --- the arm is registered where every arm must be.
    s.has(defaults, "inline constexpr bool kEnvPleEarlyIssueDefault = qwen4::kPleEarlyIssueDefault;",
          "the printed default reads the unit's own constant")
    s.has(defaults, "inline std::string default_ple_early_issue(const Args&)",
          "the --defaults reader exists")
    s.has(defaults, '{"ple-early-issue", default_ple_early_issue,',
          "the arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_PLE_EARLY_ISSUE", "the arm has a --help line")
    s.has(main_cpp, "the embed and layer 0",
          "the --help line says where the issue moved")

    # --- no other unit learned the name: their issue points are the ones they had.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("PLE_EARLY_ISSUE" not in text and "ple_early_issue" not in text,
                f"{unit} keeps its own issue point")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
