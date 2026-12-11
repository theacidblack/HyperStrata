"""tests/core/qwen4_follower_lanes_test.py - HYPER_QWEN4_ROUTER_CACHE runs the follower over two host-read lanes.

Owner latency order (2026-12-11): one follower thread sequences every host read, so while it reads copy N from
NVMe (~290 us of a ~437 us cold copy) copy N+1's RAM read cannot start, although uploads already overlap reads
on the two rotating pins and router copies never take the ahead-only prefetch pool.  Landed behind the existing
router-cache arm (exact `1`, default off): a RAM lane and an NVMe lane, each with its own pinned buffer allocated
once in start_swaps(), read the copies the follower dispatches to them by the ask's own from choice; the follower
uploads the dispatched copies in dispatch (slot-claim) order, so a fast RAM read finishing early waits for its
upload turn at the fifo head.  Prefetch-pool copies keep today's follower-read path whole.  Arm off: no lane
thread or buffer is started and follow_loop() is today's single thread.

This test pins: the arm gate and lane start, the per-lane pins/events sized at pool init, the lane read branches
and unlock scope, fifo upload order with kAsked -> kSent and the done event untouched, the complete wakeup-site
list (ask sites notify_all the dispatcher; the dispatcher wakes only the matching lane's cv; pool.cpp's two
notify_one sites stay, the follower being swap_cv_'s only waiter in lanes mode), teardown joining the lanes
inside the follower the destructor joins, and arm-off identity.  Source-shape only: no card, no model, no build.
Fails on revert: dropping the arm, a lane, the fifo order, a wakeup site or the join fails checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_follower_lanes")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    cache_size = (SRC / "runtime/engine/experts/cache_size.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    engine_cpp = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: the existing router-cache env, exact 1, read once; lanes and pins only under it.
    arm = between(experts, "bool router_cache_armed() {", "\n}\n")
    s.has(arm, 'std::getenv("HYPER_QWEN4_ROUTER_CACHE")', "the lanes are gated by the existing router-cache arm")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'", "exact `1` only, default OFF (reverted 2026-12-11)")
    s.has(experts, "lanes_on_ = router_lanes_armed();", "start_swaps reads the arm once")
    s.has(experts, "HYPER_QWEN4_ROUTER_LANES", "lanes-off bisect control env is named")
    alloc = between(experts, "lanes_on_ = router_lanes_armed();", "// R04: the predicted-copy pool")
    s.has(alloc, "if (lanes_on_) {", "lane buffers are allocated only when the arm is on")
    s.has(alloc, 'lane_pin_[lane] = (uint8_t*) hmalloc(slot_max_, "pinned memory");',
          "one pinned buffer a lane, slot_max_ bytes, allocated once at pool init beside swap_pin_")
    s.has(alloc, "lane_ev_[lane] = ev;", "one last-upload event a lane, created with its buffer")
    s.eq(engine_hpp.count("static constexpr int kFollowerLanes = 2;"), 1, "two lanes: RAM and NVMe")
    for member in ("std::thread lane_thr_[kFollowerLanes];", "uint8_t* lane_pin_[kFollowerLanes] = {};",
                   "void* lane_ev_[kFollowerLanes] = {};", "Swap* lane_job_[kFollowerLanes] = {};",
                   "int lane_state_[kFollowerLanes] = {};", "bool lane_stop_ = false;",
                   "std::condition_variable lane_cv_[kFollowerLanes];", "bool lanes_on_ = false;"):
        s.has(engine_hpp, member, f"engine state names the lane member {member.split()[0]}")
    start = between(experts, "if (lanes_on_) {   // the lanes first", "});\n}\n\ndouble Engine::sched_now_ms")
    s.has(start, "lane_thr_[0] = std::thread([this] { lane_loop(0); });", "lane 0 (RAM) starts under the arm")
    s.has(start, "lane_thr_[1] = std::thread([this] { lane_loop(1); });", "lane 1 (NVMe) starts under the arm")
    s.has(start, "if (lanes_on_) follow_loop_lanes();", "the follower runs the dispatcher only under the arm")
    s.has(start, "else follow_loop();", "arm off: the follower thread is today's follow_loop")

    # --- 2. arm-off identity: follow_loop keeps today's body and learns no lane.
    fol = between(experts, "void Engine::follow_loop() {",
                  "// HYPER_QWEN4_ROUTER_CACHE=1: one host-read lane")
    s.check(bool(fol), "follow_loop is found")
    for gone in ("lane_thr_", "lane_job_", "lane_state_", "follow_loop_lanes", "lane_loop"):
        s.lacks(fol, gone, f"arm-off follow_loop names no lane ({gone})")
    s.has(fol, "std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);", "arm-off RAM read unchanged")
    s.has(fol, "s->at.store(Swap::kSent);", "arm-off kSent publish unchanged")

    # --- 3. the lanes: own cv, unlock before the read, own event sync, class branches the follower's own.
    lane = between(experts, "void Engine::lane_loop(int lane) {", "// HYPER_QWEN4_ROUTER_CACHE=1: the follower as dispatcher")
    s.check(bool(lane), "lane_loop is found beside follow_loop")
    s.has(lane, "lane_cv_[lane].wait(lk, [&] { return lane_stop_ || lane_state_[lane] == 1; });",
          "a lane waits on its own cv for a dispatched copy (state 1) or the stop")
    unlock_at = lane.find("lk.unlock();")
    ram_at = lane.find("std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);")
    nvme_at = lane.find("get(h, L.exp_gate + e * L.gu_stride, gu);")
    s.check(0 <= unlock_at < ram_at, "the RAM lane releases swap_m_ before its source read")
    s.check(0 <= unlock_at < nvme_at, "the NVMe lane releases swap_m_ before its source read")
    s.has(lane, "wait_event_polite((cudaEvent_t) lane_ev_[lane])",
          "a lane query-spins only its own buffer's last upload before rewriting it (sync calls illegal during capture)")
    s.has(lane, "if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);",
          "the NVMe lane keeps the follower's mapping-or-read_file branch")
    s.has(lane, "lane_state_[lane] = 2;", "a finished read publishes state 2 (awaiting its upload turn)")
    s.has(lane, "swap_cv_.notify_one();", "a lane wakes the dispatcher, swap_cv_'s only waiter in lanes mode")
    s.has(lane, "swap_error_ = cudaGetErrorString(err);", "a lane sync failure surfaces as the follower's error")

    # --- 4. dispatch and upload order: fifo by dispatch, head uploads first, kSent and done unchanged.
    disp = between(experts, "void Engine::follow_loop_lanes() {",
                   "// R04: one arrived expert takes its slot")
    s.check(bool(disp), "follow_loop_lanes is found")
    s.has(disp, "std::deque<Queued> fifo;", "dispatched copies queue in dispatch order")
    s.has(disp, "const int lane = pick->from >= 0 ? 0 : 1;", "the ask's from choice names the lane, never a ratio")
    s.has(disp, "lane_job_[lane] = pick;", "dispatch hands the copy to its lane under swap_m_")
    s.has(disp, "fifo.push_back({pick, lane});", "dispatch order is recorded before the lane is woken")
    s.has(disp, "lane_cv_[lane].notify_one();", "dispatch wakes only the matching lane (targeted cv)")
    head_at = disp.find("lane_state_[fifo.front().lane] == 2")
    pick_at = disp.find("Swap* pick = nullptr;")
    s.check(0 <= head_at < pick_at, "a ready fifo head uploads before any later copy is dispatched")
    s.has(disp, "const Queued q = fifo.front();", "the upload takes the fifo front, never the fastest finish")
    s.has(disp, "cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cp);",
          "lane uploads go to the slot on the swap stream from the lane buffer")
    s.has(disp, "uint8_t* const h = lane_pin_[q.lane];", "each lane uploads from its own pinned buffer")
    done_at = disp.find("cudaEventRecord(s->done, cp);")
    sent_at = disp.find("s->at.store(Swap::kSent);")
    s.check(0 <= done_at < sent_at, "the done event is recorded before kSent is published, as today")
    s.has(disp, "lane_state_[q.lane] = 0;", "the lane buffer is released only after its upload is enqueued")
    s.has(disp, "lane_job_[q.lane] = nullptr;", "the released lane holds no copy")
    s.eq(disp.count("s->at.store(Swap::kSent);"), 2,
         "kSent is published at the two lanes-mode upload sites (lane and prefetch), nowhere else here")
    s.eq(experts.count("at.store(Swap::kSent)"), 3,
         "three kSent sites in experts.cpp: today's follower plus the two lanes-mode uploads")
    s.has(disp, "if (lane_state_[lane] != 0) {", "a busy lane refuses dispatch: its buffer is never overwritten")

    # --- 5. prefetch copies unchanged: the follower reads them itself, behind the fifo, on its own pin.
    s.has(disp, "bool prefetch_copy = prefetch_on_ && pick->ahead;", "only a prefetch-pool copy stays off the lanes")
    s.has(disp, "if (prefetch_copy && fifo.empty()) {", "a prefetch copy is taken only once the fifo ahead uploaded")
    s.has(disp, "uint8_t* const h = prefetch_pin_[pin];", "the direct copy reads into its prefetch pin, as today")
    s.has(disp, "wait_event_polite(left)", "the direct copy still waits its pin's last upload first (query-spin, capture-legal)")
    s.check("lane_pin_" not in between(disp, "if (pin >= 0) {", "if (prefetch_copy) {"),
            "the direct prefetch segment never touches a lane buffer")

    # --- 6. wakeups: the complete list.  Ask sites notify_all the dispatcher; lanes keep their own cvs.
    s.eq(decode.count("swap_cv_.notify_all();"), 3, "decode.cpp's three ask sites notify_all (refill, trade, ahead)")
    s.eq(decode.count("swap_cv_.notify_one();"), 0, "decode.cpp keeps no swap notify_one")
    s.eq(cache_size.count("swap_cv_.notify_all();"), 1, "cache_size.cpp's re-rank ask notify_alls")
    s.eq(cache_size.count("swap_cv_.notify_one();"), 0, "cache_size.cpp keeps no swap notify_one")
    s.eq(moe.count("swap_cv_.notify_all();"), 1, "moe.cpp's miss-promote ask notify_alls")
    s.eq(moe.count("swap_cv_.notify_one();"), 0, "moe.cpp keeps no swap notify_one")
    s.eq(pool.count("swap_cv_.notify_one();"), 2,
         "pool.cpp's two asks (brain ask_vram, router_cache_ask) keep notify_one: outside this slice, and the "
         "follower is swap_cv_'s only waiter in lanes mode so one wake reaches the dispatcher")
    s.has(experts, "in lanes mode the follower is the only waiter on swap_cv_",
          "the lane/dispatcher code states why pool.cpp's notify_one cannot be stolen by a lane")
    s.eq(engine_cpp.count("swap_cv_.notify_all();"), 1, "the destructor's existing stop notify_all is unchanged")
    s.eq(experts.count("lane_cv_[lane].notify_one();"), 1, "one targeted dispatch wake in experts.cpp")
    s.eq(experts.count("lane_cv_[q.lane].notify_one();"), 2, "the two lane-buffer release wakes in experts.cpp")
    s.eq(experts.count("lane_cv_[lane].notify_all();"), 1, "the stop path wakes both lanes")

    # --- 7. teardown: the follower joins its lanes inside the stop path the destructor already drives.
    s.has(disp, "lane_stop_ = true;", "the stop path names the lanes' stop under swap_m_")
    s.has(disp, "if (lane_thr_[lane].joinable()) lane_thr_[lane].join();",
          "the follower joins both lanes before it returns")
    s.has(disp, "cudaEventDestroy((cudaEvent_t) lane_ev_[lane]);",
          "lane events are destroyed after the join, before the follower returns")
    s.has(disp, "if (swap_quit_ || !swap_error_.empty()) {", "quit or a lane/copy error exits through stop_lanes")
    s.eq(disp.count("stop_lanes();"), 3, "every lanes-mode exit (quit/error, lane-upload error, direct error) joins")
    s.has(engine_cpp, "swap_quit_ = true;", "the destructor sets the follower's quit (existing stop path)")
    s.has(engine_cpp, "follower_.join();", "the destructor joins the follower, which has joined its lanes")
    s.check(engine_cpp.find("follower_.join();") < engine_cpp.find("for (void* p : host_allocs_) cudaFreeHost(p);"),
            "lane pins are freed only after the follower (and its lanes) joined")

    # --- 8. slot safety and the brain gate are untouched by the lanes.
    s.eq(pool.count("brain_slot_mutation_allowed("), 3, "three brain gate sites, unchanged: lanes add no fourth")
    s.has(experts, "trace_swaps_in_.fetch_add(1, std::memory_order_relaxed);",
          "the v2 copy counters still count at the copy site in lanes mode")

    # --- 9. no other engine learns the arm.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("follower_lanes" not in text and "lane_loop" not in text, f"{unit} keeps its own follower")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
