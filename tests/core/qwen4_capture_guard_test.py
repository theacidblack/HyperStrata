"""tests/core/qwen4_capture_guard_test.py - the follower records the guard only under capture_m_, never mid-capture.

Live crash 2026-12-11 (HYPER_QWEN4_ROUTER_CACHE=1 with the lanes on; still live on the wave3 build):
prefill completes, then the first decode dies with "native MMVQ launch: operation failed due to a
previous error during capture" (901, cudaErrorStreamCaptureInvalidated), and with router+heat as
"gdn_project_qkv_z 901 at first decode". Root cause: the slot-overwrite guard at the three upload
sites in experts.cpp records its event on st_ from the follower thread, but st_ is the stream the
engine thread captures whole graphs on (graphs.cpp record(), cudaStreamCaptureModeThreadLocal).
Pushing any operation onto a capturing stream invalidates the capture, and the next launch inside
that capture takes the error. The flag+status-query version (wait_stream_not_capturing) did not close
it: the follower loads capture_open_ == false, then the engine thread sets it true and calls
cudaStreamBeginCapture, then the follower's cudaEventRecord lands mid-capture - a TOCTOU - and the
cudaStreamIsCapturing loop asked from the foreign thread under ThreadLocal capture can read None
throughout, so it was no proof either.

The fix pinned here is the mutex discipline on capture_m_ (engine.hpp, beside capture_open_):
record() locks capture_m_, sets capture_open_, calls cudaStreamBeginCapture and unlocks (the
begin-failure exit clears the flag under the same lock); each EndCapture point locks, clears
capture_open_ and unlocks after EndCapture has returned; and the follower helper
record_swap_guard() record()s the guard event while holding capture_m_ after re-checking the flag
under the lock, so check-and-record is atomic against BeginCapture. record() never holds capture_m_
across capture work (moe() takes swap_m_ inside work), so capture_m_ is a leaf lock. No upload site
records ev_swap_guard_ directly any more: all three call the helper inside the guard's own null
conditional.  The event is created unconditionally in start_swaps (audit C1), so arm off takes the same
record+wait (ordering only, one event record per upload); null remains only before the swap pool exists.
The engine-thread side was already legal (moe()'s router pre-pass is gated !recording_; pool.cpp's
router_cache_ask, the miss-promote ask and sched_plan_swaps are host-only: mutex, scans, notify, a
host clock - no CUDA call).

Audit finding (graphs.cpp): HYPER_QWEN4_PROFILE=all/2 arms every call, so wants(n) is true for every
call while decode_armed() is false - a profiled call captured with its Dev event scopes (creation
and records) inside invalidated the graph the same way. Every replay gate in graphs.cpp therefore
asks wants() beside decode_armed(): run()'s prof_decode, step()'s replay, eval()'s tail replay and
capture_head's refusal. Profile off: wants() is false and every gate is today's bool read.

This test pins: the helper and its lock discipline, a helper call inside the guard conditional at
all three upload sites and nowhere else, no direct guard record outside the lock, record()'s three
capture_m_ lock scopes (begin, both EndCapture clears), capture_m_ as engine state beside
capture_open_, the guard event created unconditionally, the lane threads never touching st_, the
engine-thread ask gate, the ThreadLocal capture mode, and the wants() profile gates. Source-shape
only: no card, no model, no build. Fails on revert: dropping a lock, recording at a site, restoring
the status-query spin, or dropping a wants() gate fails checks below.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"

GUARD_CALL = "record_swap_guard(cs(st_), capture_open_, capture_m_, (cudaEvent_t) ev_swap_guard_)"
GUARD_RECORD = "cudaEventRecord((cudaEvent_t) ev_swap_guard_, cs(st_))"
HELPER = "cudaError_t record_swap_guard(cudaStream_t st, const std::atomic<bool>& capture_open, std::mutex& capture_m,"
LOCK = "std::lock_guard<std::mutex> cap(capture_m_);"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_capture_guard")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    lines = experts.splitlines()

    # --- 1. the helper: one definition, records under capture_m_ after a lock-free flag spin.
    s.eq(experts.count(HELPER), 1, "the guard-record helper is defined exactly once")
    helper = between(experts, HELPER, "\n}  // namespace")
    s.check(bool(helper), "the helper body is found")
    spin = "while (capture_open.load(std::memory_order_acquire)) std::this_thread::yield();"
    s.has(helper, spin, "the cheap flag spin outside the lock comes first, so a capture costs yields not contention")
    s.eq(helper.count("std::lock_guard<std::mutex> cap(capture_m);"), 1,
         "the helper takes capture_m_ exactly once, around the check and the record")
    s.has(helper, "if (!capture_open.load(std::memory_order_acquire)) return cudaEventRecord(ev, st);",
          "the guard is recorded while holding capture_m_, after re-checking the flag under the lock")
    s.check(helper.find(spin) < helper.find("std::lock_guard<std::mutex> cap(capture_m);"),
            "no lock is taken until the cheap spin has seen the flag clear")
    s.lacks(helper, "cudaStreamIsCapturing",
            "the dead ThreadLocal status query is gone: from a foreign thread it can read None mid-capture")
    s.lacks(helper, "cudaStreamBeginCapture", "the helper never begins a capture")
    s.eq(experts.count("return cudaEventRecord(ev, st);"), 1,
         "the one guard record in experts.cpp is inside the helper, under the lock")

    # --- 2. every upload site calls the helper inside the guard conditional; no site records directly.
    s.eq(experts.count(GUARD_CALL), 3, "exactly three upload sites call the guard helper")
    s.eq(experts.count(GUARD_RECORD), 0, "no upload site records ev_swap_guard_ itself, outside the lock")
    s.lacks(experts, "wait_stream_not_capturing", "the TOCTOU wait helper is gone")
    call_lines = [i for i, ln in enumerate(lines) if GUARD_CALL in ln]
    s.eq(len(call_lines), 3, "three guard-helper call lines are found")
    for i in call_lines:
        s.check(lines[i].lstrip().startswith("err = record_swap_guard("),
                f"line {i + 1}: the site assigns the helper's cudaError_t, so a failed record still gates the wait")
        window = "\n".join(lines[max(0, i - 2):i])
        s.check("ev_swap_guard_" in window,
                f"line {i + 1}: the helper call sits inside the guard's own conditional (null only before the swap pool exists)")

    # --- 3. record() in graphs.cpp: lock only around the Begin/End instants, flag semantics kept.
    record = between(graphs, "void* Engine::record(F&& work) {",
                     "// HYPER_QWEN4_HEAD_CAPTURE=1")
    s.check(bool(record), "record() is found")
    s.eq(record.count(LOCK), 3,
         "record() locks capture_m_ three times: set+BeginCapture, and one clear per EndCapture point")
    s.has(engine_hpp, "std::mutex capture_m_;", "capture_m_ is engine state beside capture_open_")
    s.has(engine_hpp, "std::atomic<bool> capture_open_{false};",
          "capture_open_ stays the cross-thread flag the lock discipline is built on")
    lock_at = record.find(LOCK)
    set_at = record.find("capture_open_.store(true, std::memory_order_release);")
    begins = record.find("cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal)")
    s.check(0 <= lock_at < set_at < begins,
            "under capture_m_: the flag is set, then BeginCapture runs, so check-and-record is atomic against begin")
    rec_at = record.find("recording_ = recorded_ = true;", begins)
    work_at = record.find("work();", begins)
    s.check(0 < begins < rec_at < work_at and "}\n" in record[begins:rec_at],
            "the begin lock scope closes before recording_/work: capture_m_ is never held across capture work "
            "(moe() takes swap_m_ inside it, so no lock-order inversion)")
    s.eq(record.count("capture_open_.store(false, std::memory_order_release);"), 3,
         "every record() exit (begin failure, work failure, success) clears capture_open_, as before")
    ends = [i for i in range(len(record)) if record.startswith("cudaStreamEndCapture(cs(st_), &g)", i)]
    s.eq(len(ends), 2, "record() has its two EndCapture points (work failure and success)")
    for e in ends:
        after = record[e:e + 400]
        s.check(LOCK in after and after.find(LOCK) < after.find("capture_open_.store(false"),
                "each EndCapture point clears capture_open_ under capture_m_ after EndCapture has returned")

    # --- 4. the guard event is created unconditionally in start_swaps (audit C1): every ask site,
    # window-ahead included, orders its upload on it; arm off reaches the lock+record too (ordering only).
    alloc = between(experts, "// Slot-overwrite guard event, created unconditionally",
                    "lanes_on_ = router_lanes_armed();")
    s.check(bool(alloc), "the unconditional guard creation block is found in start_swaps")
    s.has(alloc, "ev_swap_guard_ = gev;", "the guard event is created at pool init")
    s.lacks(alloc, "if (router_cache_armed())", "the guard event is created arm-independently, never under the router arm")
    s.eq(experts.count("ev_swap_guard_ = gev;"), 1, "the guard event is created once, at pool init")

    # --- 5. the lane threads never touch the compute stream (their event/buffer syncs stay on cp).
    lane = between(experts, "void Engine::lane_loop(int lane) {",
                   "// HYPER_QWEN4_CPU_PREWARM=1: queue one expert's page touch")
    s.check(bool(lane), "lane_loop is found")
    s.eq(lane.count("cs(st_)"), 0, "a lane thread issues nothing on st_: ThreadLocal capture cannot reach it")

    # --- 6. the engine-thread side stays gated: the ask never runs under a recording.
    s.has(moe, "const bool router_cache = router_cache_arm() && miss_promote && !recording_ &&",
          "moe()'s router pre-pass is refused while a capture is recording")
    s.has(graphs, "cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal)",
          "captures run ThreadLocal (record() in graphs.cpp): a foreign-thread status query is not proof, "
          "which is why the proof is capture_m_ + capture_open_")

    # --- 7. audit finding: a profile live for this call disarms every replay gate beside decode_armed.
    s.has(graphs, "const bool prof_decode = qwen4::Profile::get().decode_armed() || qwen4::Profile::get().wants(n);",
          "run(): HYPER_QWEN4_PROFILE=all/2 (wants(n) true for every n) runs eager like the decode window")
    s.has(graphs, "!qwen4::Profile::get().decode_armed() && !qwen4::Profile::get().wants(R)",
          "step(): the every-call profile modes disarm replay beside the decode window")
    s.has(graphs, "!qwen4::Profile::get().decode_armed() && !qwen4::Profile::get().wants(n) && n == 1",
          "eval()'s tail graph: a profile live for this one-row call runs the eager tail")
    s.has(graphs, "qwen4::Profile::get().decode_armed() || qwen4::Profile::get().wants(rows)",
          "capture_head(): a profile live for this call refuses the head capture by name")

    # --- 8. no other engine learns the guard.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("record_swap_guard" not in text and "ev_swap_guard_" not in text and "capture_m_" not in text,
                f"{unit} keeps its own follower and guard")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
