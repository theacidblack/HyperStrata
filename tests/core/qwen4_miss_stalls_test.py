"""tests/core/qwen4_miss_stalls_test.py - audited miss-path stalls/corruption (2026-12-11), one pass.

Four findings, each pinned so reverting its fix fails here:

S1 (pool.cpp router_cache_ask): the split cap refused before any expired lease could be reclaimed.  The
sweep above the cap clears only slot-null marks, so a lease set of held, expired slots refused every later
ask at `router_live_ >= kRouterCacheSplit` and starved the router class forever.  Pinned: at the cap, an
eligible expired lease of this layer is found (slot held, not coming/used, not protected/imminent) and
taken by the victim scan below, its lease clearing at the handover before the new lease counts; failing
that, expired leases elsewhere are cleared (count decremented, slot stays resident) until below the cap;
the counted split refusal fires only when nothing expired remains reclaimable.

S2 (experts.cpp follow_loop_lanes): the dispatcher waited on swap_cv_ when the picked copy's lane was
busy, or a prefetch copy stood behind a non-empty fifo, although the other lane could read a later copy.
Pinned: the pick scan skips undistpatched copies whose lane is busy and prefetch copies behind the fifo,
taking the earliest dispatchable copy in the existing slot/scheduler pick order, while the fifo head law
stays: a copy joins the fifo at dispatch, only the fifo head uploads, in dispatch order.  Slots are
distinct and claims wait per-copy done events, so starting the idle lane's read earlier crosses no
dependency; wakeups are unchanged (a finishing lane notifies swap_cv_).

C1 (experts.cpp start_swaps): the slot-overwrite guard event was created only under the router arm, so
the decode window-ahead ask (and every other arm-off upload) stored kAsked with no ordering.  Pinned:
the event is created unconditionally in start_swaps, arm-independent, and all three upload sites still
record+wait it (one event record per upload, ordering only).

C2 (moe.cpp classification): wait_and_claim had no recording_ gate: under a capture the follower waits
the capture out before its guard record, so an inline wait for a kAsked copy could deadlock the capture.
Pinned: the classification condition carries !recording_ ahead of the wait_and_claim it guards.

Also pinned beside C2: the step replay gate's wants(R) term (graphs.cpp), whose exact string the host
layer_graph_test asserts.

Source-shape only: no card, no model, no build.  Defaults unchanged: no arm, flag or constant moves.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"

GUARD_CALL = "record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_)"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_miss_stalls")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")

    # --- S1: split reclaim-before-refuse, counters honest (victim lease clears before the new one counts).
    ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                  "// HYPER_QWEN4_ROUTER_CACHE=1: the counters serve's per-request line prints")
    s.check(bool(ask), "router_cache_ask is found in pool.cpp")
    cap_at = ask.find("if (router_live_ >= kRouterCacheSplit) {")
    s.check(cap_at >= 0, "S1: the split cap gate is found")
    cap_block = ask[cap_at:ask.find("++router_refused_split_;", cap_at)] if cap_at >= 0 else ""
    s.check(bool(cap_block), "S1: the cap block precedes the counted split refusal")
    s.has(cap_block, "router_until_[xo] <= answer_written_",
          "S1: at the cap, this layer is scanned for an expired lease before refusing")
    s.has(cap_block, "L.slot[(size_t) o] == nullptr || coming_[xo] != 0",
          "S1: the reclaim scan takes only a held slot whose copy is not on its way")
    s.has(cap_block, "used[(size_t) o] != 0",
          "S1: the reclaim scan never takes a slot this call routed")
    s.has(cap_block, "policy_->is_protected(xo) || policy_->imminent(xo)",
          "S1: the reclaim scan never takes a protected or imminent resident")
    s.has(cap_block, "router_mark_[other] = 0;",
          "S1: with no reclaimable lease here, an expired lease elsewhere is cleared")
    s.has(cap_block, "if (router_live_ > 0) --router_live_;",
          "S1: a cleared lease elsewhere decrements the live count, never below zero")
    s.has(cap_block, "if (!reclaimable) {",
          "S1: the refusal is reached only through the nothing-reclaimable branch")
    refuse_at = ask.find("++router_refused_split_;", cap_at)
    s.check(0 <= cap_at < refuse_at and "return false;" in ask[refuse_at:refuse_at + 80],
            "S1: the counted split refusal returns, and only after both reclaim scans")
    handover_at = ask.find("the victim's own lease, if any, ends with its slot")
    new_lease_at = ask.find("++router_live_;", handover_at)
    s.check(0 <= refuse_at < handover_at < new_lease_at,
            "S1: an expired victim's lease clears at the handover before the new lease is counted")

    # --- S2: the lanes dispatcher scans for a dispatchable copy instead of idling behind a busy lane.
    disp = between(experts, "void Engine::follow_loop_lanes() {",
                   "// R04: one arrived expert takes its slot")
    s.check(bool(disp), "S2: follow_loop_lanes is found")
    pick_loop = between(disp, "Swap* pick = nullptr;", "if (!pick) {")
    s.check(bool(pick_loop), "S2: the dispatcher pick loop is found")
    s.has(pick_loop, "if (!fifo.empty()) continue;",
          "S2: a prefetch copy behind the fifo is skipped this pass, not waited on")
    s.has(pick_loop, "lane_state_[c.from >= 0 ? 0 : 1] != 0",
          "S2: a copy whose lane is busy is skipped this pass, not waited on")
    assign_at = pick_loop.find("if (!pick || (schedule_on_ && c.sched_start < pick->sched_start)) pick = &c;")
    s.check(0 <= pick_loop.find("lane_state_[c.from >= 0 ? 0 : 1] != 0") < assign_at,
            "S2: the idle-lane scan runs inside the pick loop, before the pick is taken")
    s.check(disp.find("lane_state_[fifo.front().lane] == 2") < disp.find("Swap* pick = nullptr;"),
            "S2: a ready fifo head still uploads before any later copy is dispatched")
    s.has(disp, "fifo.push_back({pick, lane});", "S2: a dispatched copy still joins the fifo in dispatch order")
    s.has(disp, "const Queued q = fifo.front();", "S2: only the fifo head uploads, never the fastest finish")
    s.has(disp, "if (lane_state_[lane] != 0) {",
          "S2: a busy lane still refuses dispatch below the scan (its buffer is never overwritten)")
    s.eq(disp.count("swap_cv_.wait(lk);"), 3,
          "S2: the dispatcher's waits stay the three defensive ones; the scan adds no new wait")

    # --- C1: the guard event is created unconditionally; all three upload sites order on it.
    alloc = between(experts, "// Slot-overwrite guard event, created unconditionally",
                    "lanes_on_ = router_lanes_armed();")
    s.check(bool(alloc), "C1: the unconditional guard creation block is found in start_swaps")
    s.has(alloc, "ev_swap_guard_ = gev;", "C1: the guard event is created at pool init")
    s.lacks(alloc, "if (router_cache_armed())",
            "C1: the guard event is not created under the router arm alone (arm-independent)")
    s.has(alloc, "decode.cpp", "C1: the creation states why the window-ahead ask needs it under every arm")
    s.eq(experts.count(GUARD_CALL), 3,
         "C1: all three upload sites (follower, lane upload, prefetch direct) still record the guard")
    s.eq(decode.count("at.store(Swap::kAsked);"), 3,
         "C1: decode.cpp's three ask sites (refill, trade, window-ahead) all store kAsked")

    # --- C2: the classification wait is refused while recording (no capture deadlock behind the follower).
    cond = "if (prefetch_on_ && !block_pass_ && !recording_ && !L.slot[e]) {"
    s.has(moe, cond, "C2: the in-flight classification condition carries !recording_")
    cls = between(moe, cond, "if (const uint8_t* s = L.slot[e]) {")
    s.check(bool(cls), "C2: the classification block is found under the recording gate")
    s.has(cls, "wait_and_claim(*ps);", "C2: the gated block is the one that waits and claims inline")

    # --- the step replay gate beside it: wants(R) disarms replay in the every-call profile modes.
    s.has(graphs,
          "const bool replay = opt_.graphs && !qwen4::Profile::get().decode_armed() && "
          "!qwen4::Profile::get().wants(R) && !opt_.dump;",
          "replay gate: step() also refuses while wants(R) so a profiled call never captures")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
