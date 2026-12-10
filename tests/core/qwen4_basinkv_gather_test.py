"""tests/core/qwen4_basinkv_gather_test.py - K1, the BasinKV gather launch.

The host KV tier fetches a row's selected blocks one block at a time: model/attend_store.cpp's
kv_place_block() runs one cudaMemcpyAsync a plane, so a 512-block selection is up to 2,048 small
copies a layer.  cache/kv_host/gather.cu already carries the fused replacement (one kernel, grid =
the chunk's blocks, block = 128 threads) and a hardware test for it, but no runtime path ever called
it.  K1 (engine TODO R5, upstream BasinKV's "gather launch into a staging slab") wires exactly one
gather launch at the host tier's claim loop, behind HYPER_QWEN4_BASINKV_GATHER, off by default.

What this file protects:

- the arm is off unless the word "1" is set, and the printed default is the arm's own answer;
- the seam is in the host tier's claim loop (model/attend.cpp), it launches the existing kernel, and
  it names its provable preconditions instead of guessing (slice 2, pick A): a page-locked arena
  (the kernel reads host memory across the bus) and the append ring's live window not another
  sequence's, with the ring rows overwritten from the card after the gather;
- the fallback is today's per-block kv_place_block() loop, untouched and still reachable;
- no KV format moves: the gather is format-agnostic, the slab slot is the one resolve() already
  named, the plane row bytes are the engine's own, and q4_0 stays the default.

Source-shape test: no card, no model, no build.  It fails when the arm, the seam, either precondition,
the fallback, the registry rows, or the build list go away.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_basinkv_gather")
    gather_hpp = (SRC / "cache/kv_host/gather.hpp").read_text(encoding="utf-8")
    gather_cu = (SRC / "cache/kv_host/gather.cu").read_text(encoding="utf-8")
    attend = (SRC / "model/attend.cpp").read_text(encoding="utf-8")
    store = (SRC / "model/attend_store.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    build = (SRC / "BUILD.txt").read_text(encoding="utf-8")
    cmake = (DEV / "CMakeLists.txt").read_text(encoding="utf-8")

    # --- the arm: declared in the module that owns the launch, on only for "1", off by default.
    s.has(gather_hpp, "inline bool basinkv_gather_parse(const char* value) {",
          "the arm's rule is inline in the header, so a header-only --defaults test links nothing")
    s.has(gather_hpp, "return value != nullptr && value[0] == '1' && value[1] == '\\0';",
          "only the word 1 arms it")
    s.has(gather_hpp, "bool basinkv_gather_armed();", "the arm's read is declared")
    s.has(gather_hpp, "HYPER_QWEN4_BASINKV_GATHER", "the header names the environment arm")
    s.has(gather_cu, 'std::getenv("HYPER_QWEN4_BASINKV_GATHER")', "the arm is read by its own name")
    s.has(gather_cu, "static const bool armed = [] {", "the arm is read once a run")
    s.has(gather_cu, "BasinKV gather launch: %s", "the run says which arm it took")

    # --- the launch: the existing kernel, unchanged grid, and a claim-list entry that cannot lie.
    s.has(gather_cu, "gather_kernel<<<plan.n_blocks, 128, 0, stream>>>(plan);",
          "one launch covers the whole chunk")
    s.has(gather_hpp, "bool kv_host_gather_claims(const GatherPlan& proto,",
          "the claim-list entry is declared")
    s.has(gather_cu, "bool kv_host_gather_claims(const GatherPlan& proto,",
          "the claim-list entry is defined")
    s.has(gather_cu, "if (!plan_ok(plan)) return false;",
          "a plan the plain call would refuse is a false return, not a launch")
    s.has(gather_cu, "if (!claim_scratch(n_blocks)) {", "a refused staging allocation falls back")
    s.has(gather_cu, "thread_local ClaimScratch g_claims;",
          "the claim lists are staged in thread-local scratch, never a per-call malloc")
    s.has(gather_cu, "err = launch(plan, stream);", "the claims entry launches the same kernel")
    s.has(gather_cu, "if (err != cudaSuccess) {", "a failed launch is a false return, not a stale slab")
    s.has(gather_cu, "return false;", "the false return is the caller's fallback signal")
    s.has(gather_hpp, "It launches nothing on a false return", "the header states the false-return law")

    # --- the plain call is unchanged: the hardware test's contract survived the refactor.
    s.has(gather_cu, "if (plan.n_blocks == 0) return;  // an empty selection is a no-op, not a refusal",
          "an empty plan is still a no-op")
    s.has(gather_cu, "if (plan.n_blocks < 0) {", "a negative count is still refused by name")
    s.has(gather_cu, 'refuse("n_planes must be 1..4", plan.n_planes);', "the plan checks are the same")
    s.has(gather_cu, 'refuse("host_planes is null", p);', "a null host plane is still refused by name")
    s.has(cmake, "qwen4_kv_host_gather_test", "the kernel keeps its hardware test")
    s.has(build, "cache/kv_host/gather.cu", "the gather is compiled into the engine, not only a test")

    # --- the seam: the host tier's claim loop, gated, with today's loop as the fallback.
    s.has(attend, '#include "cache/kv_host/gather.hpp"', "the call site includes the gather")
    s.has(attend, '#include "cache/kv_host/append_ring.hpp"', "the call site can ask the append ring")
    s.has(attend, "if (kv_host::basinkv_gather_armed() && !recording_ && got > 0) {",
          "the arm is gated, and a recorded call keeps today's path (no malloc in a capture)")
    s.lacks(attend, "kv_host::AppendRing::armed()",
            "slice 2 drops the ring-armed refusal: the gather runs with the ring on")
    s.lacks(attend, "HYPER_QWEN4_KV_ASYNC=0 takes the arena copy",
            "the old refusal line is gone with the gate it announced")
    s.has(attend, "if (!kv_host_.arena(ord, pl, seq).pinned()) fits = false;",
          "a pageable arena is a named precondition (the kernel reads host memory across the bus)")
    s.has(attend, "the host arena is pageable, not page-locked", "the pageable fallback says why")
    s.has(attend, "gathered = kv_host::kv_host_gather_claims(",
          "the seam launches the claim-list gather")
    s.has(attend, "gslots.data(), got, gst)",
          "the launch is on the gather stream, so the read can wait its event")
    s.has(attend, "if (!gathered)", "the fallback is a decision, not an assumption")
    s.has(attend, "kv_place_block(ord, resolved[(size_t) c].block, resolved[(size_t) c].slot, gst);",
          "the fallback is today's per-block copy, in the gather stream's order")
    s.has(store, "ck(cudaMemcpyAsync(kv_slab_[p][(size_t) ord] + (size_t) slot * bytes, src, bytes,",
          "kv_place_block's own copy is untouched")
    s.has(attend, "basin_gather_fallback(", "an armed fallback prints one line a run")
    s.has(attend, "K1 slice 3 placed the gather here",
          "the prefetch work names where slice 3 placed the issue, not claimed")

    # --- slice 2 (pick A): the fixup split, the seq-match gate, and fixups after the gather.
    s.has(qwen4_hpp, "void kv_place_ring_fixups(int ord, int block, int slot, void* stream = nullptr);",
          "the fixup helper is declared beside kv_place_block")
    s.has(qwen4_hpp, "bool kv_gather_ring_ok(int ord, int seq);",
          "the seq-match gate is declared beside it")
    s.has(store, "void Qwen4::kv_place_ring_fixups(int ord, int block, int slot, void* stream) {",
          "the ring fixups live in their own helper")
    s.has(store, "bool Qwen4::kv_gather_ring_ok(int ord, int seq) {",
          "the seq-match gate is defined next to the helper")
    wrap_at = store.index("void Qwen4::kv_place_block(int ord, int block, int slot, void* stream) {")
    wrap = store[wrap_at:store.index("void Qwen4::kv_place_ring_fixups", wrap_at)]
    help_at = store.index("void Qwen4::kv_place_ring_fixups(int ord, int block, int slot, void* stream) {")
    helper = store[help_at:store.index("bool Qwen4::kv_gather_ring_ok", help_at)]
    ok_at = store.index("bool Qwen4::kv_gather_ring_ok(int ord, int seq) {")
    ring_ok = store[ok_at:store.index("size_t Qwen4::card_row_bytes", ok_at)]
    s.has(wrap, "kv_place_ring_fixups(ord, block, slot, stream);",
          "kv_place_block is the arena copies plus the fixup call (the fallback, byte for byte)")
    s.lacks(wrap, "kv_append_ring_find(this)",
            "the wrapper carries no second copy of the fixup block")
    s.lacks(wrap, "R->ring.row(ord, seq, p)",
            "the wrapper carries no second copy of the ring row probe")
    for line in (
        "const int quota = kv_host_.slots_per_sequence();",
        "const int seq = slot / quota;",
        "const KvAppendRing* R = kv_append_ring_find(this);",
        "if (R == nullptr || !R->ring.on() || (size_t) ord >= R->dev.size()) return;",
        "const int64_t p = (int64_t) block * 4 + r;",
        "const int idx = R->ring.row(ord, seq, p);",
        "if (idx < 0) continue;   // appended: the arena copy above is this row",
        "R->dev[(size_t) ord] + R->off[pl] + (size_t) idx * rb, rb,",
        "cudaMemcpyDeviceToDevice, s),",
    ):
        s.has(helper, line, "the fixup block moved verbatim into the helper")
    s.check(store.count("R->ring.row(ord, seq, p)") == 1,
            "the ring row probe lives in exactly one place (no duplicate fixup block)")
    s.check(store.count("R->dev[(size_t) ord] + R->off[pl]") == 1,
            "the ring D2D source lives in exactly one place")
    s.check(store.count("void Qwen4::kv_place_block(int ord, int block, int slot, void* stream) {") == 1,
            "kv_place_block itself is unchanged as the fallback entry point")
    s.has(ring_ok, "return R->ring.seq(ord) < 0 || R->ring.seq(ord) == seq;",
          "the gate is the design's condition: the live window is empty or this sequence's")
    s.has(attend, "ring.seq(ord) < 0 || ring.seq(ord) == seq",
          "the seam comment mirrors the design's seq-match condition")
    s.has(attend, "} else if (!kv_gather_ring_ok(ord, seq)) {",
          "the seam proves the ring window before it gathers")
    s.has(attend, "the append ring's live window is another sequence's",
          "a seq mismatch falls back to today's loop")
    gather_at = attend.find("gathered = kv_host::kv_host_gather_claims(")
    fixup_at = attend.find(
        "kv_place_ring_fixups(ord, resolved[(size_t) c].block, resolved[(size_t) c].slot, gst);",
        gather_at if gather_at >= 0 else 0)
    gated_at = attend.find("if (gathered)", gather_at if gather_at >= 0 else 0)
    s.check(gather_at >= 0 and fixup_at > gather_at,
            "fixups run after a successful gather, per claim in claim order")
    s.check(0 <= gated_at < fixup_at,
            "the fixup loop sits behind the gathered decision, after the launch")
    s.check(attend.count("kv_place_ring_fixups(ord, resolved[") == 1,
            "the seam calls the fixups from exactly one place (arm off: zero seam calls)")
    s.has(attend, "if (gathered)\n",
          "the fixups run only on a gather that launched")
    s.has(attend, "HYPER_QWEN4_KV_ASYNC=0 this is exactly slice 1's path",
          "with the ring off the seam is slice 1's path byte for byte")

    # --- no KV format change: the slot is resolve()'s, the plane bytes are the engine's, the arm is
    #     format-agnostic, and q4_0 stays the default row.
    seam_at = attend.index("bool gathered = false;")
    seam = attend[seam_at:attend.index("if (pf != nullptr) {", seam_at)]
    s.lacks(seam, "kv_format", "the gather reads no KV format: it moves the plane bytes it is handed")
    s.has(seam, "plan.plane_row_bytes[pl] = kv_plane_row_[pl];",
          "the plane row bytes are the engine's own, unchanged")
    s.has(seam, "plan.rows_per_block = 4;", "a Qwen4 KV block is still four rows")
    s.has(seam, "cl.slot / quota == seq", "the claim's slot must belong to this sequence's arena")
    s.has(seam, "plan.row_slot_d = nullptr;",
          "resolve() already filled the host row table: the gather rewrites no mapping")
    s.has(engine_hpp, "KvFmt kv_format = KvFmt::kQ4_0;", "q4_0 stays the KV default")
    s.has(qwen4_cpp, "pr[0] = pr[2] = (size_t) n_kv_ * head_dim_ / 2;",
          "the q4_0 plane row bytes are unchanged")

    # --- registration: --defaults and --help both name the arm.
    s.has(defaults, '#include "cache/kv_host/gather.hpp"', "the defaults table can ask the arm")
    s.has(defaults, '{"basinkv-gather", default_basinkv_gather,', "the arm has a --defaults row")
    s.has(defaults, "hyper::kv_host::basinkv_gather_parse(nullptr)",
          "the printed default is the dispatch's own answer")
    s.has(defaults, "A/B pending", "the row says the arm is unmeasured")
    s.has(main_cpp, "HYPER_QWEN4_BASINKV_GATHER", "the arm has a --help line")
    s.has(main_cpp, "today's copies byte for byte", "the help line names the fallback")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
