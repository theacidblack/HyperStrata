"""tests/core/qwen4_kv_staging_ring_test.py - K1 slice 2, the staging hold and its double buffer.

Slice 1 (commit d518e67b9) proved the async-ahead gather is blocked on one fact: PageTable::begin_call
clears in_use_ (page_table.cpp) and end_call() clears it again, so a slot resolve() named for row r is
unprotected the moment resolve() returns.  Row r+1's resolve may then evict it, and fill_block_rows()
remaps row r's positions onto a slot that now holds another block: the exact corruption a gather
issued ahead of its read would cause.

Slice 2 lands the staging allocator half: a per-slot pin hold that lives OUTSIDE the call window, and
a two-stage ring of holds taken out of each sequence's own slab quota (kv_tier.hpp kStagingStages),
released only when the chunk that used the stage is reused.  While attention reads chunk N, chunk N+1
is resolved and pinned, and the next resolve can take neither stage.

What this file protects:

- the pin is reference counted, is never cleared by begin_call()/end_call(), and is never a victim;
- reset() clears pins and an explicit demotion cannot free a pinned slot;
- the hold is exposed by KvTier one sequence at a time, so a pin can only protect a slot inside that
  sequence's own quota (the invariant that keeps sequences 0..7 disjoint);
- the chunk width is cut to one stage's half of the quota while the arm is on, so two live chunks can
  never exceed the quota (no overflow, no throw);
- stage N-2 is released before chunk N's resolve and stage N is pinned after it: the double buffer;
- the whole path is behind today's arm and today's graph gate; with the arm off ring is 1 and the
  chunk width is the old one, byte for byte;
- the prefix-retention hand-off is named (serve.cpp's checkpoint), not duplicated here.

Source-shape test: no card, no model, no build.  The runtime half (pin survives a real claim sweep)
belongs in tests/core/kv_page_table_test.cpp; that is the named remaining step in TODO.md K1.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_kv_staging_ring")
    pt_hpp = (SRC / "cache/kv_host/page_table.hpp").read_text(encoding="utf-8")
    pt_cpp = (SRC / "cache/kv_host/page_table.cpp").read_text(encoding="utf-8")
    tier_hpp = (SRC / "cache/kv_host/kv_tier.hpp").read_text(encoding="utf-8")
    tier_cpp = (SRC / "cache/kv_host/kv_tier.cpp").read_text(encoding="utf-8")
    attend = (SRC / "model/attend.cpp").read_text(encoding="utf-8")
    serve = (SRC / "runtime/cli/serve.cpp").read_text(encoding="utf-8")

    # --- the primitive: a per-slot hold, reference counted, outside the call window.
    s.has(pt_hpp, "int pin(int block, int seq = 0);", "the pin is declared on the page table")
    s.has(pt_hpp, "void unpin(int block, int seq = 0);", "the release is declared beside it")
    s.has(pt_hpp, "int pinned(int slot) const;", "the hold is readable by slot for the tests")
    s.has(pt_hpp, "std::vector<unsigned int> pin_;", "the hold is a per-slot reference count")
    s.has(pt_hpp, "begin_call() and end_call() never touch a pin",
          "the hold is documented as living outside the call window")
    s.has(pt_hpp, "each sequence owns its own table", "the per-sequence invariant is stated")
    s.has(pt_hpp, "set_residence() refuses to free a pinned slot",
          "an explicit demotion cannot invalidate a hold")

    # --- the implementation: pin survives the sweep, and victim() never returns a held slot.
    s.has(pt_cpp, "int PageTable::pin(int block, int seq) {", "pin is defined")
    s.has(pt_cpp, "++pin_[s];", "pin counts up")
    s.has(pt_cpp, "slot_[s].ref = true;", "a held slot keeps its reference bit")
    s.has(pt_cpp, "void PageTable::unpin(int block, int seq) {", "unpin is defined")
    s.has(pt_cpp, "if (pin_[s] > 0) --pin_[s];", "unpin never underflows")
    s.has(pt_cpp, "if (pin_[s] != 0) continue;   // held across the call",
          "victim() skips a held slot")
    s.has(pt_cpp, "if (pin_[st.slot] > 0) return;",
          "set_residence() refuses to free a held slot")
    reset_at = pt_cpp.index("void PageTable::reset() {")
    reset = pt_cpp[reset_at:pt_cpp.index("int PageTable::begin_call", reset_at)]
    s.has(reset, "pin_[s] = 0;", "reset() clears every hold")
    end_at = pt_cpp.index("void PageTable::end_call() {")
    end = pt_cpp[end_at:pt_cpp.index("int PageTable::pin", end_at)]
    s.lacks(end, "pin_[", "end_call() does not touch the hold: the pin outlives the call")
    begin_at = pt_cpp.index("int PageTable::begin_call")
    begin = pt_cpp[begin_at:pt_cpp.index("int PageTable::claim", begin_at)]
    s.lacks(begin, "pin_[", "begin_call() does not clear the hold")
    s.check(pt_cpp.count("if (pin_[s] != 0) continue;") == 1,
            "the victim rule lives in exactly one place")

    # --- the tier: one sequence at a time, symmetric hold and release.
    s.has(tier_hpp, "inline constexpr int kStagingStages = 2;", "the ring depth is two stages")
    s.has(tier_hpp, "int pin(int layer, const int32_t* blocks, int n, int seq = 0);",
          "the tier exposes the hold")
    s.has(tier_hpp, "void unpin(int layer, const int32_t* blocks, int n, int seq = 0);",
          "the tier exposes the release")
    s.has(tier_cpp, "int KvTier::pin(int layer, const int32_t* blocks, int n, int seq) {",
          "the tier hold is defined")
    s.has(tier_cpp, "void KvTier::unpin(int layer, const int32_t* blocks, int n, int seq) {",
          "the tier release is defined")
    s.has(tier_cpp, "if (pt.pin(blocks[k], 0) >= 0) ++held;",
          "the hold is per the sequence's own table, never the pool")
    s.has(tier_hpp, "runtime/cli/serve.cpp:263", "the prefix hand-off names the checkpoint site")

    # --- the seam: arm-gated, quota split in two, release before resolve, pin after the chunk.
    s.has(attend, "const bool hold_pins = kv_host::basinkv_gather_armed() && !recording_;",
          "the hold is on only when today's arm is on and nothing is being captured")
    s.has(attend, "const int ring = hold_pins ? kv_host::kStagingStages : 1;",
          "arm off means one stage: the old chunk width and the old bytes")
    s.has(attend, "const int quota = kv_host_.slots_per_sequence();", "the quota is read once")
    s.has(attend, "std::max(1, (quota / ring - 1) / (qwen4::kQsaTopBlocks + 1));",
          "the chunk width is one stage's half of the quota while armed")
    s.has(attend, "const int stage_idx = seq * ring + (chunk_no[(size_t) seq] % ring);",
          "a chunk's stage is its sequence's own ring slot")
    s.has(attend, "kv_host_.unpin(ord, old.data(), (int) old.size(), seq);",
          "the stage the chunk before last used is released before this chunk's resolve")
    s.has(attend, "kv_host_.pin(ord, stage.data(), (int) stage.size(), seq);",
          "this chunk's resolved blocks are pinned after its resolve")
    s.has(attend, "chunk_blocks.insert(chunk_blocks.end(), ext.begin(), ext.begin() + m);",
          "the pinned list is exactly the union this chunk resolved")
    s.has(attend, "kv_host_.unpin(ord, sb.data(), (int) sb.size(), si / ring);",
          "the call releases every stage before it returns")

    # release strictly before resolve and pin strictly after it, inside the chunk body.
    body_at = attend.index("const int stage_idx = seq * ring")
    body = attend[body_at:attend.index("const int64_t cpos = row_pos(c0);", body_at)]
    resolve_at = body.find("kv_host_.resolve(")
    release_at = body.find("kv_host_.unpin(ord, old.data()")
    pin_at = body.find("kv_host_.pin(ord, stage.data()")
    s.check(0 <= release_at < resolve_at,
            "stage N-2 is released before chunk N's resolve (the double buffer's free half)")
    s.check(resolve_at < pin_at,
            "chunk N is pinned after its resolve (so chunk N+1's resolve cannot take it)")

    # --- every existing gate still holds: a recorded call keeps today's path, and the gather
    #     fallbacks are untouched.
    s.has(attend, "if (kv_host::basinkv_gather_armed() && !recording_ && got > 0) {",
          "the gather gate is unchanged")
    s.has(attend, "basin_gather_fallback(", "an armed fallback still prints one line")
    s.has(attend, "the host arena is pageable, not page-locked", "the pageable fallback survives")
    s.has(attend, "the append ring's live window is another sequence's",
          "the seq-match fallback survives")
    s.check(attend.count("kv_host_.pin(ord,") == 1, "the hold is taken from one place")
    s.check(attend.count("kv_host_.unpin(ord,") == 2,
            "two releases: the stage reuse and the end-of-call sweep")

    # --- prefix retention is a hand-off, not a second mechanism: the checkpoint is the server's.
    s.has(serve, "turn_at", "the server still owns the checkpoint position")
    s.has(serve, 'RESUME %lld', "the session still announces its resume point")
    s.lacks(attend, "prefix_pin", "the hold does not duplicate a prefix subsystem in the engine")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
