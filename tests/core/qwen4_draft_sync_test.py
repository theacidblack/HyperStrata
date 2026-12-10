"""tests/core/qwen4_draft_sync_test.py - a guess skips its pre-step stream drain only when no cache moved.

A guess drains the compute stream twice: once before draft_step(), once after likeliest() so the guess is on the
host.  The first drain belongs to cover(): cover() maps the attention caches at a kKvGrow boundary and may shrink
the expert cache for the VRAM, and a cache may not map or shrink under work in flight.  The verify pass that built
the window already called cover(pos + n), so during the draft chain cover() is normally a no-op and the drain
orders nothing.  `runtime/draft_sync.hpp` holds the rule; this test pins it.

Source-shape test, no card and no model.  It fails when the guard is reverted to an unconditional drain, when the
rule stops draining for a read in flight or for a cover() that moved cache memory, when the default path stops
being the one-drain path, or when the second drain (the one that makes the guess visible) moves or goes away.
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
    s = Suite("qwen4_draft_sync")
    rule = (SRC / "runtime/draft_sync.hpp").read_text(encoding="utf-8")
    # runtime/engine.cpp was split (2026-12-09): the arm's read and include stay in engine.cpp/load.cpp,
    # cover() is runtime/engine/kv.cpp and draft() is runtime/engine/decode.cpp, so read the four together.
    engine_cpp = "".join((SRC / p).read_text(encoding="utf-8")
                         for p in ("runtime/engine.cpp", "runtime/engine/kv.cpp",
                                   "runtime/engine/load.cpp", "runtime/engine/decode.cpp"))
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")

    # --- the host rule: skip only when the guard is armed, cover() moved nothing, and no read is in flight.
    s.has(rule, "inline bool draft_pre_drain_skippable(bool guard_armed, bool cover_moved, bool read_in_flight)",
          "the rule is one pure function of the three facts")
    body_at = rule.index("draft_pre_drain_skippable(bool guard_armed")
    body = rule[body_at : rule.index("\n}", body_at)]
    a = body.find("if (read_in_flight) return false;")
    b = body.find("if (!guard_armed) return false;")
    c = body.find("return !cover_moved;")
    s.check(0 <= a < b < c, "the rule tests a read in flight first, the unarmed guard second, cover() last")
    s.check(a >= 0, "a read in flight always drains: no map or shrink under a read")
    s.check(b >= 0, "the unarmed guard always drains: the exact path that shipped")
    s.check(c >= 0 and "cover_moved" in body[c:], "an armed guard skips only when cover() moved nothing")

    # --- cover() reports whether it moved cache memory, and the default (early return) is "nothing moved".
    cover_at = engine_cpp.index("void Engine::cover(int64_t end) {")
    cover = engine_cpp[cover_at : engine_cpp.index("\n}", engine_cpp.index("kv_rows_ = rows;", cover_at))]
    clear_at = cover.find("cover_moved_ = false;")
    ret_at = cover.find("if (kv_.empty() || end <= kv_rows_) return;")
    set_at = cover.find("cover_moved_ = true;")
    s.check(0 <= clear_at < ret_at < set_at,
            "cover() clears the flag, returns early when it has nothing to map, and sets it past that return")

    # --- the engine reads the flag once at load.  2026-12-10 audit: the guard is ON by default (same-stream
    # launches already order a guess's KV write before the next read; the drain only orders cover()'s moves,
    # and the rule above still drains then).  HYPER_QWEN4_DRAFT_SYNC=0 is the old one-drain control arm.
    s.has(engine_cpp, "HYPER_QWEN4_DRAFT_SYNC", "the arm has a name")
    s.has(engine_cpp, "draft_sync_guard_ = true;",
          "the guard is armed by default at load")
    s.has(engine_cpp, "draft_sync_guard_ = !(v[0] == '0' && v[1] == '\\0')",
          "only HYPER_QWEN4_DRAFT_SYNC=0 disarms it (the control arm)")
    s.has(engine_cpp, '#include "draft_sync.hpp"', "the engine uses the rule")
    s.has(engine_hpp, "bool draft_sync_guard_ = false;", "the member starts disarmed until load arms it")
    s.has(engine_hpp, "bool cover_moved_ = false;", "cover()'s report is off by default")

    # --- the call site: the drain is taken when the rule says no, and it is still before draft_step().
    draft_at = engine_cpp.index("int32_t Engine::draft(int32_t token, int i, float* prob) {")
    draft = engine_cpp[draft_at : engine_cpp.index("\n}\n", draft_at)]
    s.has(draft, "cover(pos_ + i + 1);", "the guess still covers the rows it is about to write")
    s.has(draft, "if (!draft_pre_drain_skippable(draft_sync_guard_, cover_moved_, read_active_))",
          "the first drain is behind the guard and asks it about this call's cover() and the read state")
    guard_at = draft.index("draft_pre_drain_skippable(")
    step_at = draft.index("draft_step(token, i);")
    sync_at = draft.index('cudaStreamSynchronize(cs(st_)), "draft"')
    s.check(guard_at < sync_at < step_at, "the guarded drain is still before the step")

    # --- the second drain is untouched: the guess must be on the host before likeliest() returns to the caller.
    like_at = draft.index("likeliest(logits_, draft_rows(), h_guess_, st_);")
    second = draft.index('cudaStreamSynchronize(cs(st_)), "draft"', like_at)
    s.check(like_at < second, "the drain after likeliest() is still there: it makes the guess visible")
    s.check(draft.count('cudaStreamSynchronize(cs(st_)), "draft"') == 2,
            "a guess has exactly two drain sites: the guarded one and the one after likeliest()")

    # --- the extra arm: skip the drain only when the next guess reads no row the previous draft wrote.
    drain = (SRC / "drafter/draft_drain.hpp").read_text(encoding="utf-8")
    s.has(drain, "HYPER_QWEN4_DRAFT_DRAIN_SKIP", "the extra drain-skip arm has a name")
    s.has(drain, 'std::getenv("HYPER_QWEN4_DRAFT_DRAIN_SKIP")', "the extra arm reads its env once at construction")
    s.has(drain, "bool draft_drain_skippable_chain(", "the extra rule is one pure function")
    s.has(drain, "prev_rows_read_next_guess)", "the rule takes whether the next guess reads the previous draft's rows")
    db_at = drain.index("draft_drain_skippable_chain(")
    dbody = drain[db_at : drain.index("\n}", db_at)]
    ri = dbody.find("if (read_in_flight) return false;")
    sy = dbody.find("if (sync_armed)")
    df = dbody.find("if (!skip_armed)")
    sk = dbody.find("return !prev_rows_read_next_guess;")
    s.check(0 <= ri < sy < df < sk,
            "the chain rule drains for a read in flight, defers to the sync control, keeps the default drain, then skips")
    s.check("draft_pre_drain_skippable(true, cover_moved, read_in_flight)" in dbody,
            "the sync arm stays the control: HYPER_QWEN4_DRAFT_SYNC=1 runs the shipped rule unchanged")
    s.check("draft_pre_drain_skippable(false, cover_moved, read_in_flight)" in dbody,
            "both arms unset keeps the shipped path: one drain a guess")

    # --- the other three units learn nothing: their engines keep their own drain shape.
    for unit in ("qwen35", "flint", "inkling2"):
        text = (ARCH / unit / "runtime/engine.cpp").read_text(encoding="utf-8")
        s.lacks(text, "draft_pre_drain_skippable", f"{unit} keeps its own guess path")
        s.lacks(text, "HYPER_QWEN4_DRAFT_SYNC", f"{unit} does not answer the Qwen4 arm")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
