"""tests/core/qwen4_no_fixed_caps_test.py - Qwen4 expert flow has no fixed caps and no protected slots.

Owner doctrine (2026-12-11): "All experts that is in VRAM is swappable in real time at speed of
combined bandwidth of NVME and RAM" - no fixed numbers; and no expert slot is protected between
turns (no floor, reserve, keep-warm, pin or lease) beyond the current token's in-flight compute
guard.  Two fixed caps and one protected set were removed under this pin:

1. The follower's pinned buffers were a bare literal count (kSwapPins = 2), capping in-flight
   follower copies.  They are now derived: one pin per host-read lane (kFollowerLanes) per
   in-flight copy the prefetch pool already allows (kPrefetchMaxEntries) - producers x pool
   depth, bytes kSwapPins * slot_max_ through host_allocs_.
2. The transfer scheduler refused engine asks by a fixed class layer-lead cap (and a modelled
   arrival rule): a live run dropped 9514 of 9997 asks while the copies happened anyway,
   unordered.  sched_add() now admits by physical slots only (Scheduler::add() at
   Scheduler::kCapacity); an ask the window cannot hold waits for the lane.  The residency run
   lines no longer print a cap split.
3. HYPER_EXPERT_FLOOR protected a sequence's last routed experts across its turns (default on
   with more than one sequence).  floor_init() now forces the arm off; floor_note()/
   floor_remark() are no-ops under it.  The one guard left is in-flight: ev_swap_guard_.

Arm-off identity is pinned too: with the router-cache arm off there is no lane thread or buffer,
and follow_loop() is today's single follower.  Source-shape only: no card, no model, no build.
Fails on revert: restoring kSwapPins = 2, the add_checked() admission, the cap print split, or
the floor forcing on fails checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_no_fixed_caps")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    residency = (SRC / "runtime/engine/experts/residency.cpp").read_text(encoding="utf-8")

    # --- 1. pins: a derived count, never a bare literal; allocation and rotation unchanged.
    s.eq(engine_hpp.count("static constexpr int kFollowerLanes = 2;"), 1,
         "two host-read lanes: RAM and NVMe")
    s.has(engine_hpp, "static constexpr int kSwapPins = kFollowerLanes * hyper::core::kPrefetchMaxEntries;",
          "pins are lanes x prefetch-pool depth, not a fixed count")
    s.lacks(engine_hpp, "kSwapPins = 2", "no literal pin count of 2 gates follower copies")
    s.check(engine_hpp.find("static constexpr int kFollowerLanes") <
            engine_hpp.find("static constexpr int kSwapPins"),
            "the lane count is declared before the pin count it sizes")
    s.has(engine_hpp, "Bytes are kSwapPins * slot_max_",
          "the pin bytes bound is stated: count x the largest expert, through host_allocs_")
    s.has(experts, "for (int b = 0; b < kSwapPins; ++b) {",
          "start_swaps allocates every derived pin")
    s.has(experts, "for (int b = 0;; b = (b + 1) % kSwapPins) {",
          "the follower still rotates the pins in order")

    # --- 2. scheduler admission: physical slots only; the drop path names no fixed cap.
    add = between(experts, "int Engine::sched_add(int id,", "void Engine::sched_close()")
    s.check(bool(add), "sched_add is found")
    s.has(add, "const int idx = sched_.add(t);", "asks enter the window through the slot-bounded add()")
    s.lacks(add, "sched_.add_checked", "no engine ask takes the class-cap admission path")
    s.lacks(add, "DroppedCap", "no cap refusal is counted on the engine drop path")
    s.lacks(add, "DroppedLate", "no modelled-arrival refusal is counted on the engine drop path")
    s.has(add, "Scheduler::kCapacity", "the one structural refusal is named: reserved physical slots")
    s.has(add, "++sched_dropped_;", "a full window still counts the refused ask in the run total")
    s.lacks(residency, "run_dropped_cap", "the residency lines name no cap split")
    s.lacks(residency, "cap %lld", "no fixed-cap figure is printed")
    s.eq(residency.count("sched_.run_dropped_safety()"), 2,
         "both schedule lines keep the one planner refusal that remains (safety)")

    # --- 3. arm-off follower unchanged: no lanes without the arm, today's single thread under it.
    start = between(experts, "if (lanes_on_) {   // the lanes first", "});\n}\n\ndouble Engine::sched_now_ms")
    s.has(start, "if (lanes_on_) follow_loop_lanes();", "the lanes dispatcher runs only under the arm")
    s.has(start, "else follow_loop();", "arm off: the follower thread is today's follow_loop")
    s.has(experts, "lanes_on_ = router_lanes_armed();", "start_swaps reads the lanes arm once")
    fol = between(experts, "void Engine::follow_loop() {",
                  "// HYPER_QWEN4_ROUTER_CACHE=1: one host-read lane")
    s.check(bool(fol), "follow_loop is found")
    for gone in ("lane_thr_", "lane_job_", "lane_state_", "follow_loop_lanes", "lane_loop"):
        s.lacks(fol, gone, f"arm-off follow_loop names no lane ({gone})")
    s.has(fol, "std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);", "arm-off RAM read unchanged")
    s.has(fol, "s->at.store(Swap::kSent);", "arm-off kSent publish unchanged")

    # --- 4. no protected set between turns: HYPER_EXPERT_FLOOR is inert; only the in-flight guard remains.
    init = between(experts, "void Engine::floor_init() {", "void Engine::floor_note(int seq, int x) {")
    s.check(bool(init), "floor_init is found")
    s.has(init, "expert_floor_ = false;", "the floor arm is forced off in floor_init")
    s.lacks(init, "sequences() > 1", "the default-on multi-sequence floor is gone")
    s.lacks(init, "(v[0] != '0')", "no env value forces the floor on again")
    remark = between(experts, "void Engine::floor_remark(int seq) {", "\n}  // namespace hyper")
    s.check(bool(remark), "floor_remark is found")
    s.lacks(remark, "mark_pass", "a pass boundary marks nothing protected")
    s.lacks(engine_hpp, "protected across that sequence's turns",
            "engine.hpp no longer promises turn-crossing protection")
    s.has(experts, "ev_swap_guard_", "the one allowed guard remains: the current token's in-flight compute")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
