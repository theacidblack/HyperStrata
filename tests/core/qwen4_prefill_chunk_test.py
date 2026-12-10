"""tests/core/qwen4_prefill_chunk_test.py - HYPER_QWEN4_PREFILL_CHUNK, the prompt chunk widen arm (prefill S2).

Design: RAW/ref/qwen4-upstream-2026-12-10/prefill-f1f2-design.md section 3, slice S2 - chunk 1024 -> 2048
as an explicit A/B, fallback 1024, gate is the same tokens under HYPER_SPEC_FIXED=1 +
HYPER_FREEZE_EXPERTS=1, token parity and not byte-equal logits (rows_ moves the GPU/CPU split in
moe_rows()).  The design does not flip the default, so this arm does not either: unset or "0" keeps
today's 1024 exactly, and only an explicit value over 1024 widens the chunk.

Sizing bound, proved against the allocation sites rather than asserted: load.cpp already refuses
--prompt-batch outside 1..4096, and alloc() sets rows_ = min(prompt_batch, max_context) before every
rows_-sized buffer is allocated (shared_scratch's per-token buffers, the MMQ tables, the pinned row
buffers; read_rows_ and the grouped arena likewise derive from rows_).  So 1024..4096 through this arm
takes the same allocation path --prompt-batch 2048 already takes today - no fixed buffer is overflowed,
and a value over 4096 is refused by name instead of clamped or ignored.  The VRAM cost (~1.4 MiB a
token) is the A/B's known trade against the expert cache, not a correctness bound.

Source-shape test, no card and no model.  It fails when the default const moves, the refusal, the
cached read, the one application site, the off-path identity or the --defaults/--help registration goes
away, and when a second application site appears.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def text_at(rel: str) -> str:
    """The source, LF-normalized so one marker is written once whatever the file's ending."""
    return (SRC / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


def main() -> int:
    s = Suite("qwen4_prefill_chunk")
    arm = text_at("runtime/engine/experts/prefill_chunk.hpp")
    chunk_auto = text_at("runtime/engine/experts/chunk_auto.hpp")
    engine_hpp = text_at("runtime/engine.hpp")
    alloc = text_at("runtime/engine/load/alloc.cpp")
    load = text_at("runtime/engine/load.cpp")
    prompt = text_at("runtime/engine/prompt.cpp")
    defaults = text_at("runtime/cli/defaults.hpp")
    main_cpp = text_at("runtime/cli/main.cpp")

    # --- the default const, unchanged: 1024 stands in all three places it already stood, and the arm
    # aliases the chunk-auto constant instead of copying it.
    s.has(engine_hpp, "int prompt_batch = 1024;", "Options.prompt_batch still defaults to 1024")
    s.has(chunk_auto, "inline constexpr int kChunkDefault = 1024;", "kChunkDefault still stands at 1024")
    s.has(arm, "inline constexpr int kDefault = qwen4::kChunkDefault;",
          "the arm's default is the chunk const itself, not a second copy")
    s.has(arm, "inline constexpr int kMax = 4096;", "the arm's bound is today's 4096 prompt-batch bound")

    # --- the arm: exact numeric, unset/"0" is today's 1024, outside 1024..4096 is refused by name.
    s.has(arm, 'inline constexpr const char* kEnv = "HYPER_QWEN4_PREFILL_CHUNK";', "the arm has its name")
    s.has(arm, "if (value == nullptr || value[0] == '\\0') return {};",
          "unset or empty keeps 1024, no refusal")
    s.has(arm, "if (value[0] == '0' && value[1] == '\\0') return {};",
          "=0 is the control arm, today's 1024")
    s.has(arm, "if (*p < '0' || *p > '9')", "only exact digits are a row count")
    s.has(arm, "an exact row count 1024..4096", "junk is refused by name with the legal range")
    s.has(arm, "if (n > kMax)", "a number past the bound stops accumulating, never overflows")
    s.has(arm, "above 4096 rows, the largest prompt", "over 4096 is refused by name, not clamped")
    s.has(arm, "below 1024 rows; this arm only widens", "under 1024 is refused: the arm only widens")
    s.has(arm, "if (over || n > kMax)", "the over-bound check stands before the range is accepted")
    s.has(arm, "return {n, nullptr};", "a value in 1024..4096 is the chunk")
    s.has(arm, "return rows > kDefault;", "only a value over today's 1024 widens it")
    s.has(arm, "static const Decision d = parse(std::getenv(kEnv));",
          "the arm is read once per process, beside the neighbouring prefill arms")

    # --- the sizing bound this arm relies on: 4096 is load's existing --prompt-batch bound, and every
    # buffer is sized from rows_ after rows_ is set from prompt_batch.
    s.has(load, "if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)",
          "load still refuses a prompt batch outside 1..4096 (the bound the arm inherits)")
    s.has(alloc, "rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);",
          "rows_ is set once, from prompt_batch, before the scratch is sized")
    s.has(alloc, "const size_t n = (size_t) rows_, e = n * n_embd_;",
          "shared_scratch sizes its per-token buffers from rows_")
    s.has(alloc, "read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);",
          "the read cap is a multiple of rows_, so a wider chunk widens the read with it")
    s.has(prompt, "const int m = std::min(rows_, (k < n_marks ? marks[k].at : n) - at);",
          "read() still cuts calls of rows_ tokens, the one call-size site")

    # --- the application: one cached decision, refused first, applied once after chunk-auto, before
    # rows_ is set from prompt_batch.  No second site, and prompt.cpp never sees the arm.
    s.has(alloc, '#include "runtime/engine/experts/prefill_chunk.hpp"', "alloc.cpp includes the arm")
    s.has(alloc, "const prefill_chunk::Decision chunk_arm = prefill_chunk::decision();",
          "alloc() takes the one cached decision")
    s.has(alloc, "if (chunk_arm.refusal) throw std::runtime_error(chunk_arm.refusal);",
          "a refused value stops the load by name, before any buffer is sized")
    s.eq(alloc.count("prefill_chunk::decision()"), 1, "the arm is read at exactly one site")
    s.has(alloc, "if (!opt_.dump && prefill_chunk::widens(chunk_arm.rows)) {",
          "the widen is dump-gated and only over today's 1024")
    s.has(alloc, "opt_.prompt_batch = chunk_arm.rows;", "the widen sets the prompt batch the call site reads")
    s.eq(alloc.count("opt_.prompt_batch = chunk_arm.rows;"), 1,
         "the chunk is widened at exactly one site")
    s.has(alloc, "hyper: qwen4 prefill chunk:", "an applied widen prints one line for the A/B log")
    s.check(0 <= alloc.find("chunk_arm.refusal") < alloc.find("qwen4::chunk_auto_on()"),
            "the refusal is answered before chunk-auto runs")
    s.check(alloc.find("qwen4::chunk_auto_on()") < alloc.find("opt_.prompt_batch = chunk_arm.rows;")
            < alloc.find("rows_ = opt_.dump"),
            "the widen lands after chunk-auto and before rows_ is set from prompt_batch")
    s.lacks(prompt, "PREFILL_CHUNK", "prompt.cpp is untouched: it still reads rows_ only")
    s.lacks(prompt, "prefill_chunk", "no second reader of the arm in the prompt path")

    # --- the registration: a --defaults row and a --help line, both naming the arm and its control.
    s.has(defaults, '#include "runtime/engine/experts/prefill_chunk.hpp"',
          "defaults.hpp includes the arm")
    s.has(defaults, "hyper::prefill_chunk::parse(nullptr).rows",
          "the printed default is the parser's own answer, not a copy")
    s.has(defaults, '{"prefill-chunk", default_prefill_chunk,', "the arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_PREFILL_CHUNK", "the arm has a --help line")
    s.has(main_cpp, "1024 to 4096", "the help line names the legal range")
    s.has(main_cpp, "keeps today's 1024 chunk", "the help line names the control arm")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
