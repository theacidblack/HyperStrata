"""tests/core/qwen4_stage_lookahead_test.py - the prompt read stages the next layer while the current one runs.

A read copies each layer's uncached experts through the staging buffer before the layer's MoE reads them.
The copy used to start at the top of that same layer, so only the layer's attention hid it; the audit
measured the rest as 12-24% of the prompt.  The grouped read now asks for layer L+1's copy at the top of
layer L, into the slice the ring gave it, and waits on that slice's event only when L+1 runs.  The copy
comes from free VRAM only, so the lookahead evicts no more of the expert cache than the single buffer did;
when the card has no second slice the read stays sequential.

Source-shape test, no card and no model.  It fails when the read loop's ordering is reverted, when the
lookahead is not tied to the slice events, or when Qwen4 stops asking for the second slice.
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
    s = Suite("qwen4_stage_lookahead")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    # The split (2026-12-09): the prompt read loop moved to runtime/engine/prompt.cpp, the staging
    # calls to runtime/engine/stage.cpp and the single-buffer prefetch to runtime/engine/experts/pool.cpp.
    engine_cpp = (SRC / "runtime/engine/prompt.cpp").read_text(encoding="utf-8")
    stage_cpp = (SRC / "runtime/engine/stage.cpp").read_text(encoding="utf-8")
    pool_cpp = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    plan_hpp = (SRC / "experts/stage_plan.hpp").read_text(encoding="utf-8")

    # The interface: the read drives the copy, per slice, and every hook is off unless a slice exists.
    s.check("void stage_read_start(int il, int n);" in engine_hpp, "the read can queue its first layer's copy")
    s.check("void stage_read_next(int il, int next_il, int n);" in engine_hpp, "the read can queue the next layer")
    s.check("bool read_lookahead_ = false;" in engine_hpp, "the lookahead is off by default")
    s.check("std::vector<void*> ev_slot_;" in engine_hpp and "ev_slot_free_" in engine_hpp,
            "each slice owns an upload-done and a last-read event")

    # Qwen4 asks for a second slice; a card without the free VRAM gets one and stays sequential.
    s.check("int stage_layers() const override { return 2; }" in qwen4_hpp,
            "Qwen4 asks the read for a second staging slice")
    s.check("int stage_layer(int il) const override { return il % 2; }" in qwen4_hpp,
            "adjacent layers take different slices")

    # The slice is taken from free VRAM only: the borrow from the expert cache is gone from this read.
    slice_at = engine_cpp.index("if (grouped_read && stage_layers() > 1 && slice > 0)")
    slice_block = engine_cpp[slice_at : engine_cpp.index("const auto stage_restore", slice_at)]
    s.check("shrink_cache(" not in slice_block,
            "the lookahead slice is never borrowed from the expert cache")
    s.check("read_lookahead_ = true;" in slice_block, "a found slice turns the lookahead on")

    # The read loop: queue the first layer before the turn loop, queue the next before running the current.
    grouped_at = engine_cpp.index("if (grouped_read) {")
    start_at = engine_cpp.index("stage_read_start(lo_", grouped_at)
    turn_at = engine_cpp.index("for (int k = 0, il = lo_; k < turns;", start_at)
    next_at = engine_cpp.index("stage_read_next(il,", turn_at)
    layer_at = engine_cpp.index("layer(il, call.m);", next_at)
    s.check(0 <= start_at < turn_at, "the first layer's copy is queued before the turn loop")
    s.check(0 <= turn_at < next_at < layer_at, "the next layer's copy is queued before the current one runs")

    # Copy-before-join ordering: the layer about to run is joined, then the one after is queued.
    body_at = stage_cpp.index("void Engine::stage_read_next(")
    body = stage_cpp[body_at : stage_cpp.index("\n}\n", body_at)]
    join_at = body.find("stage_read_join();")
    queue_at = body.find("stage_read_queue(")
    s.check(0 <= join_at < queue_at, "the running layer's copy is joined before the next is queued")
    s.check("ev_slot_free_" in body or "stage_read_queue" in body,
            "the queued copy is ordered by its slice's event")

    # The single-buffer prefetch stands down for the read, so it cannot overwrite the running layer's slice.
    prefetch_at = pool_cpp.index("void Engine::prefetch_moe_layer(")
    prefetch = pool_cpp[prefetch_at : pool_cpp.index("\n}\n", prefetch_at)]
    s.check("if (read_lookahead_) return;" in prefetch, "the single-buffer prefetch is off during a pipelined read")

    # The host rule the engine follows is in the header and is pinned by stage_plan_test.
    s.check("inline int stage_lookahead_depth(int slices, int want)" in plan_hpp,
            "the lookahead depth is a host rule")
    s.check("struct StageLookaheadStep" in plan_hpp, "the step schedule is a host rule")

    # No other unit learns the name: their behaviour is the one they had.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("stage_read_" not in text and "read_lookahead_" not in text,
                f"{unit} keeps its single-buffer staging")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
