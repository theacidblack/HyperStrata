"""tests/core/qwen4_lane_transport_test.py - the lane transport and its per-request byte accounting.

Blueprint docs/expert-flow-blueprint-2026-12-11.md section 7 (lanes) and section 10 item 4: lane parallelism is
proven in counters, and the counters are bytes, not asks.  Three laws, each a fact this tree keeps:

1. Slot-overwrite guard at every upload site.  A pick-time ask hands the victim's slot over while kernels queued
   on st_ may still read it, so every site that copies into a handed-over slot records ev_swap_guard_ on st_
   (through record_swap_guard, which records it under capture_m_ in experts.cpp - never directly at a site,
   where a record could land mid-capture) and makes its copy stream wait that event first.  experts.cpp has
   three such sites: today's follower
   (follow_loop), the lane upload of follow_loop_lanes, and the prefetch-pool direct copy inside
   follow_loop_lanes.  The third site carried no guard before this change, so a predicted copy could overwrite
   a victim a queued kernel still reads; this file fails when that guard is reverted.

2. No serial lock across a source read.  lane_loop() releases swap_m_ before it syncs its buffer's event and
   reads its source, and takes no other lock, so the RAM lane's memcpy and the NVMe lane's mapping-or-read_file
   run at the same time on their own threads.  The dispatcher never syncs or joins a lane in its dispatch path,
   so it hands the other lane a copy while one is still reading; uploads still happen only at the fifo head, in
   dispatch (slot-claim = ask) order.  Revert a lock across the read, or upload by fastest completion, and the
   checks below fail.

3. Per-lane byte truth.  g_lane_copy_bytes/g_lane_copy_nanos are added at the copy site in lane_loop() - the
   bytes a lane really moved and the time it spent moving them - never at an ask, which a refusal, a full table
   or a dedup can drop without moving a byte.  residency.cpp takes and clears them once a request and prints
   both lanes with that lane's own MiB/s beside the HYPER_POLICY_STATS line.  Revert a counter, its copy site or
   the line, and the checks below fail.

Source-shape only: no card, no model, no build, no run.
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
    s = Suite("qwen4_lane_transport")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    residency = (SRC / "runtime/engine/experts/residency.cpp").read_text(encoding="utf-8")

    fol = between(experts, "void Engine::follow_loop() {", "// HYPER_QWEN4_ROUTER_CACHE=1: one host-read lane")
    lane = between(experts, "void Engine::lane_loop(int lane) {",
                   "// HYPER_QWEN4_CPU_PREWARM=1: queue one expert's page touch")
    disp = between(experts, "void Engine::follow_loop_lanes() {", "// R04: one arrived expert takes its slot")
    lane_upload = between(disp, "if (!fifo.empty() && lane_state_[fifo.front().lane] == 2",
                          "// The next undispatched copy")
    direct = between(disp, "if (pin >= 0) {", "if (prefetch_copy) {")

    s.check(bool(fol), "follow_loop is found")
    s.check(bool(lane), "lane_loop is found")
    s.check(bool(disp), "follow_loop_lanes is found")
    s.check(bool(lane_upload), "the lane upload site is found inside the dispatcher")
    s.check(bool(direct), "the prefetch direct-copy site is found inside the dispatcher")

    # --- 1. the slot-overwrite guard, at all three upload sites and nowhere else.
    guard_call = "record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_)"
    guard_wait = "cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0)"
    s.has(experts, "ev_swap_guard_ = gev;", "the guard event is created once, at pool init")
    s.eq(experts.count("ev_swap_guard_"), 11,
         "one creation plus three names (condition, helper argument, wait) at each of the three upload sites, "
         "plus the floor-doctrine comment that names the guard law")
    for name, block, memcpy in (
        ("follow_loop", fol, "cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes"),
        ("lane upload", lane_upload, "err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes"),
        ("prefetch direct copy", direct, "err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes"),
    ):
        rec = block.find(guard_call)
        wait = block.find(guard_wait)
        cpy = block.find(memcpy)
        s.check(0 <= rec < cpy, f"{name}: the guard is recorded on st_ (via the locked helper) before the H2D")
        s.check(0 <= wait < cpy, f"{name}: the copy stream waits the guard before the H2D")
    s.has(direct, "if (err == cudaSuccess && ev_swap_guard_) {",
          "the prefetch direct copy takes the same guard condition as the follower")
    s.has(lane_upload, "if (ev_swap_guard_) {", "the lane upload takes the guard")
    s.eq(experts.count(guard_call), 3, "exactly three upload sites call the guard helper in experts.cpp")
    s.has(experts, "if (!capture_open.load(std::memory_order_acquire)) return cudaEventRecord(ev, st);",
          "the helper records the guard under capture_m_, after re-checking the flag under the lock")
    s.lacks(experts, "cudaEventRecord((cudaEvent_t) ev_swap_guard_, cs(st_))",
            "no upload site records ev_swap_guard_ directly, outside capture_m_")

    # --- 2. no serial lock across the source read on the lane path.
    s.eq(lane.count("swap_m_"), 1, "the lane holds swap_m_ once, through its own unique_lock")
    s.eq(lane.count("std::unique_lock<std::mutex> lk(swap_m_);"), 1, "one lock a lane, taken once")
    unlock_at = lane.find("lk.unlock();")
    sync_at = lane.find("wait_event_polite((cudaEvent_t) lane_ev_[lane])")
    ram_at = lane.find("std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);")
    nvme_at = lane.find("get(h, L.exp_gate + e * L.gu_stride, gu);")
    lock_at = lane.find("lk.lock();", unlock_at + 1)
    s.check(0 <= unlock_at < sync_at, "the lane releases swap_m_ before it syncs its buffer event")
    s.check(0 <= unlock_at < ram_at, "the RAM lane releases swap_m_ before its pool memcpy")
    s.check(0 <= unlock_at < nvme_at, "the NVMe lane releases swap_m_ before its source read")
    s.check(0 <= nvme_at < lock_at, "swap_m_ is re-taken only after the source read has finished")
    read_block = between(lane, "cudaError_t err = wait_event_polite", "lk.lock();")
    s.check(bool(read_block), "the lane's unguarded read block is found")
    s.lacks(read_block, "swap_m_", "the read block holds no swap lock")
    s.lacks(read_block, "lock_guard", "the read block takes no second lock")
    s.lacks(read_block, "unique_lock", "the read block takes no second lock")
    s.lacks(lane, "std::lock_guard", "a lane takes no lock but its own swap_m_")
    s.eq(disp.count("swap_cv_.wait(lk);"), 3,
         "the dispatcher's only waits are its three swap_cv_ waits: no read is waited on to dispatch")
    s.eq(disp.count("wait_event_polite"), 1,
         "the dispatcher waits one thing by query-spin, the prefetch pin it reads itself, never a lane")
    s.check("wait_event_polite" in direct, "that one dispatcher wait is the prefetch direct copy's pin")
    s.lacks(disp, "cudaEventSynchronize", "no synchronizing call from the dispatcher thread: illegal during ThreadLocal capture (901)")
    s.lacks(disp, "cudaStreamSynchronize", "the dispatcher never drains the copy stream")
    s.lacks(disp, "cudaDeviceSynchronize", "the dispatcher never drains the card")
    s.eq(disp.count("lane_thr_[lane].join()"), 1, "the only lane join is the teardown, outside the dispatch path")
    s.eq(disp.count("lane_cv_[lane].notify_one();"), 1,
         "dispatch wakes only the matching lane, so one lane never wakes the other")
    s.eq(disp.count("lane_cv_[q.lane].notify_one();"), 2,
         "the two buffer releases wake only the lane they freed")
    s.eq(disp.count("lane_cv_[lane].notify_all();"), 1, "one wake, at the teardown stop, and no other broadcast")

    # --- 3. uploads in ask order: dispatch order is the fifo, the fifo head uploads first.
    s.has(disp, "const int lane = pick->from >= 0 ? 0 : 1;", "the ask's source choice names the lane")
    s.has(disp, "fifo.push_back({pick, lane});", "a copy joins the fifo when it is dispatched")
    s.has(disp, "const Queued q = fifo.front();", "the upload takes the fifo front, never the fastest finish")
    s.check(disp.find("lane_state_[fifo.front().lane] == 2") < disp.find("Swap* pick = nullptr;"),
            "a ready fifo head uploads before any later copy is dispatched")
    s.has(disp, "if (lane_state_[lane] != 0) {", "a busy lane refuses dispatch: its buffer is never overwritten")
    s.has(disp, "if (!pick || (schedule_on_ && c.sched_start < pick->sched_start)) pick = &c;",
          "the pick order is slot (ask) order, or the scheduler's start when that arm plans it")
    s.check(disp.find("cudaEventRecord(s->done, cp);") < disp.find("s->at.store(Swap::kSent);"),
            "kSent is published only after the upload's done event is recorded")
    s.eq(disp.count("s->at.store(Swap::kSent);"), 2, "two kSent sites in the lanes mode, none added")
    s.eq(experts.count("at.store(Swap::kSent)"), 3, "three kSent sites in experts.cpp, as before this change")

    # --- 4. the per-lane byte counters: defined once, copied bytes and copy time, armed with the request line.
    s.has(experts, "std::atomic<unsigned long long> g_lane_copy_bytes[2]", "one byte counter a lane, at file scope")
    s.has(experts, "std::atomic<unsigned long long> g_lane_copy_nanos[2]", "one copy-time counter a lane")
    s.has(experts, "static_assert(kFollowerLanes == 2,",
          "the counters' two slots are checked against the lane count")
    armed = between(experts, "bool lane_stats_armed() {", "\n}\n")
    s.has(armed, 'std::getenv("HYPER_POLICY_STATS")', "the counters are armed by the request line's own arm")
    s.has(armed, "static const bool on", "the arm is read once, not per copy")
    bytes_add = lane.find("g_lane_copy_bytes[lane].fetch_add")
    nanos_add = lane.find("g_lane_copy_nanos[lane].fetch_add")
    s.check(0 <= bytes_add, "the RAM/NVMe copy site adds its lane's bytes")
    s.check(0 <= nanos_add, "the copy site adds its lane's copy time")
    s.check(ram_at < bytes_add and nvme_at < nanos_add,
            "both counters are added after the copy they count, at the lane's one copy site")
    s.check(bytes_add < lock_at and nanos_add < lock_at,
            "the counters are added outside swap_m_, as the read is")
    s.has(lane, "g_lane_copy_bytes[lane].fetch_add((unsigned long long) (gu2 + L.d_bytes), "
                "std::memory_order_relaxed);", "the bytes counted are the expert span both branches fill")
    s.has(lane, "const bool counted = lane_stats_armed();", "one cached arm read a copy")
    s.has(lane, "counted ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}",
          "the clock is read only when the counters are armed")
    s.has(lane, "if (counted) {", "arm off: no clock and no add, the instrument is free")
    s.eq(experts.count("g_lane_copy_bytes"), 2,
         "the byte counter is named twice in experts.cpp: its definition and its one copy site")

    # --- 5. the request line: taken and cleared once a request, both lanes, MiB and that lane's own MiB/s.
    s.has(residency, "extern std::atomic<unsigned long long> g_lane_copy_bytes[2];",
          "residency.cpp declares the counters extern, the way it declares moe.cpp's overlap book")
    s.has(residency, "extern std::atomic<unsigned long long> g_lane_copy_nanos[2];", "and their copy time")
    printed = between(residency, "if (policy_stats && lanes_on_) {", "// HYPER_EXPERT_TRACE=1")
    s.check(bool(printed), "the lanes line is printed with the per-request policy line")
    s.eq(printed.count("exchange(0, std::memory_order_relaxed)"), 4,
         "both lanes' bytes and times are taken and cleared at the request boundary")
    s.has(printed, '"hyper: lanes card %d: ram %.1f MiB at %.1f MiB/s, nvme %.1f MiB at %.1f MiB/s "',
          "one line a request names both lanes' MiB and MiB/s")
    s.has(printed, "(copied, not asked)", "the line says its number is copies, not asks")
    s.has(printed, "mib_per_s(ram_b, ram_ns)", "the RAM rate is that lane's bytes over its own copy time")
    s.has(printed, "mib_per_s(nvme_b, nvme_ns)", "the NVMe rate is that lane's bytes over its own copy time")
    s.lacks(printed, "router_ram_copies_", "the line is fed by the copy counters, never by the ask counters")
    s.lacks(printed, "router_nvme_copies_", "the line is fed by the copy counters, never by the ask counters")
    s.eq(residency.count('"hyper: lanes card %d'), 1, "one lanes line, printed once a request")

    # --- 6. arm-off identity: the single follower copies nothing through a lane and counts nothing.
    s.lacks(fol, "g_lane_copy_", "the arm-off follower counts no lane bytes")
    s.lacks(fol, "lane_stats_armed", "the arm-off follower reads no lane arm")
    s.lacks(fol, "lane_stats", "the arm-off follower is today's path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
