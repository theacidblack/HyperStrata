"""tests/core/qwen4_heat_capture_test.py - a heat-on ask never grants, allocates or calls CUDA under capture.

Live bisect 2026-12-11 (unified build, identity probe): ROUTER+HEAT+GEMV1 (lanes off) crashed at the first
decode with "gdn_project_qkv_z: operation failed due to a previous error during capture" (901 class), while
ROUTER+LANES with HEAT_EVICT off and ROUTER alone ran (router asks 0 in both). Heat-on is what makes the
asks grant: with the arm off, router_cache_ask keeps the demand admission it was built on - worth_swap(x)
first (a first touch has no measured rhythm and is refused floor), then swap_wins / the 1.25x classic margin
against the victim; with heat on both are skipped for the flood (pool.cpp), so a grant - a handed-over slot,
a kAsked store, a follower wake - is exactly what heat adds. That grant (and everything it wakes) must never
be reachable while a graph is being captured on the engine thread: moe()'s router pre-pass already refused
recording_, but the miss-promote ask, the brain tick inside a recorded moe_card, the router ask itself, the
prewarm enqueue and the schedule plan had no such refusal, and the follower's guard wait asked only the
stream status - which under ThreadLocal capture can read None from the follower thread while the engine
thread is mid-capture.

The fix pinned here: every swap-granting ask refuses under recording_ before any lock, print, enqueue or
notify (router_cache_ask, ask_vram, brain_prefetch under the heat/router arms, moe()'s miss_promote,
cpu_prewarm_enqueue, sched_plan_swaps); the follower records its guard only under capture_m_ while the
cross-thread capture_open_ flag reads false (record() sets it under capture_m_ before BeginCapture and
clears it under capture_m_ only after EndCapture returns, so check-and-record is atomic against begin -
the flag alone was a TOCTOU, and a foreign-thread status query under ThreadLocal capture can read None
mid-capture); and the heat
writes keep touching only load-sized storage (alloc.cpp sizes heat_use_/last_fire_ once, both write sites
bounds-check before they increment, neither assigns or grows). Arm off: the recording refusals sit behind
the heat/router arms or on paths those arms never reach, so the off path is byte for byte today's.

Source-shape only: no card, no model, no build. Fails on revert: dropping any refusal, the flag, or a
bounds check fails checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"

CUDA_TOKENS = ("cudaMalloc", "cudaHostAlloc", "cudaEventCreate", "cudaStreamCreate",
               "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy(", "cudaGraphLaunch",
               "cudaStreamBeginCapture", "cudaStreamEndCapture")


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_heat_capture")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")

    # --- 1. router_cache_ask: recording refusal is the first statement, before lock/scan/print/wake. ---
    ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                  "bool Engine::router_cache_counters")
    s.check(bool(ask), "router_cache_ask is found")
    guard = ask.find("if (recording_) return false;")
    s.check(guard >= 0, "router_cache_ask refuses while recording_")
    s.check("++" not in ask[:guard], "no counter moves before the recording refusal (arm-off book untouched)")
    for token, what in (("swap_cv_.notify_one();", "the follower wake"),
                        ("cpu_prewarm_enqueue(il, e);", "the prewarm enqueue"),
                        ("std::fprintf(stderr,", "the heat preempt print"),
                        ("s->at.store(Swap::kAsked);", "the kAsked store")):
        at = ask.find(token)
        s.check(0 <= guard < at, f"the recording refusal precedes {what} in router_cache_ask")
    for token in CUDA_TOKENS:
        s.lacks(ask, token, f"router_cache_ask makes no {token} call on any path")

    # --- 2. why the asks are 0 with heat off: the demand floor heat skips (intended gating, not a bug). ---
    s.has(ask, "} else if (policy_ && !policy_->worth_swap(x)) {",
          "heat off: worth_swap refuses a first touch at the floor before any victim scan")
    s.has(ask, "if (!policy_->swap_wins(x, b, xo, b,",
          "heat off: swap_wins keeps its margin against the victim")
    s.has(ask, "if (heat_on) {", "heat on: the flood bypasses worth_swap and the margin by name")

    # --- 3. the brain ask and tick: refused under recording_ before any grant or CUDA query. ---
    ask_vram = between(pool, "bool ask_vram(int il, int ex, const uint8_t* used,",
                       "bool apply(const hyper::net_load::Move& m,")
    s.check(bool(ask_vram), "BrainCopyPort::ask_vram is found")
    s.has(ask_vram, "if (g.recording_) return false;",
          "ask_vram refuses while recording_ (no grant, no follower wake from a brain fill)")
    for token in CUDA_TOKENS:
        s.lacks(ask_vram, token, f"ask_vram makes no {token} call on any path")
    tick = between(pool, "void Engine::brain_prefetch(int il, int n, size_t part) {",
                   "const size_t ne = (size_t) n_expert_;")
    s.check(bool(tick), "brain_prefetch's head is found")
    s.has(tick, "if (recording_ && (qwen4_heat_evict_arm() || router_cache_arm_pool())) return;",
          "the brain tick is refused while recording_ under the heat/router arms (both off: today's tick)")
    tick_guard = tick.find("if (recording_ && (qwen4_heat_evict_arm() || router_cache_arm_pool())) return;")
    tick_query = tick.find("cudaEventQuery(s.done)")
    s.check(0 <= tick_guard < tick_query,
            "the tick's recording refusal precedes its claim-loop CUDA query")

    # --- 4. moe()'s miss-promote joins the router pre-pass's recording refusal. ---
    s.has(moe, "const bool miss_promote = miss_promote_arm() && n_swap_ > 0 && !swap_.empty() && !block_pass_ &&",
          "miss_promote keeps its arm and swap-table gates")
    promo_cond = between(moe, "const bool miss_promote =", "std::vector<uint8_t> promo_used;")
    s.has(promo_cond, "!recording_;",
          "miss_promote refuses while recording_ (no promo grant, no promo_used assign under a capture)")
    s.has(moe, "const bool router_cache = router_cache_arm() && miss_promote && !recording_ &&",
          "the router pre-pass keeps its own recording refusal")

    # --- 5. the ask's wake-ups themselves refuse under recording_: prewarm queue and schedule plan. ---
    prewarm = between(experts, "void Engine::cpu_prewarm_enqueue(int il, int e) {",
                      "const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;")
    s.has(prewarm, "if (recording_) return;",
          "cpu_prewarm_enqueue refuses while recording_ (no deque growth, no thread wake under a capture)")
    sched = between(experts, "void Engine::sched_plan_swaps() {", "\n    int base = -1;")
    s.has(sched, "if (recording_) return;",
          "sched_plan_swaps refuses while recording_ (its sched_add growth waits for an eager call)")

    # --- 6. the follower: check-and-record under capture_m_; the flag alone is a TOCTOU. ---
    s.has(engine_hpp, "std::mutex capture_m_;",
          "capture_m_ is cross-thread engine state beside capture_open_")
    s.has(engine_hpp, "std::atomic<bool> capture_open_{false};",
          "capture_open_ is cross-thread engine state beside recording_")
    record = between(graphs, "void* Engine::record(F&& work) {", "cudaGraphExec_t exec = nullptr;")
    s.check(bool(record), "record() is found")
    begins = record.find("cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal)")
    ends = record.find("cudaStreamEndCapture(cs(st_), &g)")
    set_at = record.find("capture_open_.store(true, std::memory_order_release);")
    lock_at = record.find("std::lock_guard<std::mutex> cap(capture_m_);")
    s.check(0 <= lock_at < set_at < begins,
            "set+BeginCapture run under capture_m_, so a follower check-and-record cannot slip between them")
    clear_at = record.find("capture_open_.store(false, std::memory_order_release);", ends)
    s.check(0 <= ends < clear_at, "capture_open_ is cleared only after EndCapture has returned")
    s.eq(record.count("capture_open_.store(false, std::memory_order_release);"), 3,
         "every record() exit (begin failure, work failure, success) clears capture_open_")
    s.eq(record.count("std::lock_guard<std::mutex> cap(capture_m_);"), 3,
         "record() locks capture_m_ at the begin and at both EndCapture clears, never across work()")
    helper = between(experts, "cudaError_t record_swap_guard(cudaStream_t st, const std::atomic<bool>& capture_open, std::mutex& capture_m,",
                     "\n}  // namespace")
    s.check(bool(helper), "record_swap_guard takes the capture flag and capture_m_")
    s.has(helper, "while (capture_open.load(std::memory_order_acquire)) std::this_thread::yield();",
          "the follower spins the cross-thread flag outside the lock before it contends for capture_m_")
    s.has(helper, "std::lock_guard<std::mutex> cap(capture_m);",
          "the helper locks capture_m_ around its check and its record")
    s.has(helper, "if (!capture_open.load(std::memory_order_acquire)) return cudaEventRecord(ev, st);",
          "the guard record runs while holding capture_m_, after re-checking the flag under the lock")
    s.lacks(helper, "cudaStreamIsCapturing",
            "the foreign-thread status query is gone: under ThreadLocal capture it can read None mid-capture")
    s.lacks(experts, "wait_stream_not_capturing", "the TOCTOU wait helper is gone")
    s.eq(experts.count("record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_)"), 3,
         "all three guard records go through the locked helper")
    s.lacks(experts, "cudaEventRecord((cudaEvent_t) ev_swap_guard_, cs(st_))",
            "no upload site records the guard directly, outside the lock")

    # --- 7. heat writes: load-sized storage, bounds-checked, never growing at a write site. ---
    s.has(alloc, "heat_use_.assign(layers_.size() * n_expert_, 0);",
          "heat_use_ is sized once at load (alloc.cpp)")
    s.has(alloc, "last_fire_.assign(layers_.size() * n_expert_, 0);",
          "last_fire_ is sized once at load, the same extent")
    s.has(moe, "qwen4_heat_evict_arm() && (size_t) il * n_expert_ + e < heat_use_.size() &&",
          "the moe() heat write bounds-checks heat_use_")
    s.has(moe, "(size_t) il * n_expert_ + e < last_fire_.size()) {",
          "the moe() heat write bounds-checks last_fire_ too (no write past the load sizing)")
    touch = between(moe, "if (!block_pass_) {\n                    ++use_[(size_t) il * n_expert_ + e];",
                    "if (policy_) {\n                        if (spec_capture_)")
    s.check(bool(touch), "the moe() heat site is found")
    for token in ("assign(", "push_back", "resize(", "reserve("):
        s.lacks(touch, token, f"the moe() heat write grows nothing ({token} absent)")
    s.has(rows, "if (heat_base + (size_t) n_expert_ <= heat_use_.size() &&",
          "the rows() heat fold bounds-checks its row window before it writes")
    s.has(rows, "heat_base + (size_t) n_expert_ <= last_fire_.size()) {",
          "the rows() heat fold bounds-checks last_fire_ too, mirroring moe() (both sizes, never one)")
    fold = between(rows, "if (qwen4_heat_evict_arm()) {", "// Phase 2: a read's routed experts")
    s.check(bool(fold), "the rows() heat fold is found")
    for token in ("assign(", "push_back", ".resize("):
        s.lacks(fold, token, f"the rows() heat fold grows nothing ({token} absent)")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
