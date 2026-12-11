"""tests/core/qwen4_capture_harden_test.py - staging/PLE threads never push a capture-illegal CUDA call.

Follow-up to qwen4_capture_guard_test.py (the follower guard, exonerated there and untouched here).
Remaining suspects audited 2026-12-11:

1. Staging threads (stage_read_queue in runtime/engine/stage.cpp, prefetch_moe_layer in
   experts/pool.cpp, the early fill in experts/rows.cpp) all reach Engine::stage() on the copy
   stream up_. Their stream ops on up_ (StreamWaitEvent, MemcpyAsync, MemsetAsync, EventRecord)
   are legal while st_ is captured: up_ is not the capturing stream (the follower's uploads on cp_
   during a capture are the live precedent), and no staging lambda names cs(st_). Inside stage(),
   the per-round pin wait called cudaEventSynchronize unconditionally - a synchronizing call,
   illegal from ANY thread while a ThreadLocal capture is open (901 invalidates the graph; the
   follower's wait_event_polite exists for exactly this). Fixed: gated on capture_open_ (acquire
   load), the open leg query-spins on cudaEventQuery, which is a legal non-blocking status read
   during capture and from foreign threads. Capture closed: today's EventSynchronize statement
   byte for byte.
2. The two places that recorded events directly on st_ in stage.cpp - stage_events_make (the
   per-slice ev_slot_/ev_slot_free_ seed records) and stage_ring_ensure (the ring free-event seed,
   on d->compute == st_) - now record through record_stream_polite(), the record_swap_guard
   discipline copied into this file: cheap capture_open_ spin outside the lock, then check-and-
   record atomic against BeginCapture under capture_m_, re-checking the flag under the lock. Sole
   caller of stage_events_make is prompt read setup (prompt.cpp), outside record(), so the spin
   only waits out a capture already in progress; closed capture records exactly as before.
3. PLE prefetch threads (ple/prefetch/, ple/qwen4_ple.cpp worker pools): audited, no CUDA call and
   no kernel launch exists in those files at all - pf_worker faults mapped pages and warms host
   rows only. Proven capture-legal by absence; pinned so a future stream op there fails here.
4. expert_scales() (defined in experts/rows.cpp, called from moe.cpp): audited, host-only - it
   returns pointer casts via fp() and touches no CUDA call, capture open or not. Pinned.

Source-shape only: no card, no model, no build. Fails on revert: restoring the direct st_ records,
dropping the helper's lock/spin, un-gating the stage() sync, or adding a CUDA call to a PLE
prefetch file fails checks below.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"

HELPER = "cudaError_t record_stream_polite(cudaStream_t st, const std::atomic<bool>& capture_open, std::mutex& capture_m,"
SPIN = "while (capture_open.load(std::memory_order_acquire)) std::this_thread::yield();"
PLE_CALL = re.compile(r"cuda[A-Z]\w*\s*\(|<<<")


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_capture_harden")
    stage = (SRC / "runtime/engine/stage.cpp").read_text(encoding="utf-8")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    prompt = (SRC / "runtime/engine/prompt.cpp").read_text(encoding="utf-8")
    runtime_hpp = (SRC / "runtime/runtime.hpp").read_text(encoding="utf-8")

    # --- 1. the polite-record helper: record_swap_guard's discipline, copied into stage.cpp.
    s.eq(stage.count(HELPER), 1, "record_stream_polite is defined exactly once in stage.cpp")
    helper = between(stage, HELPER, "\n}  // namespace")
    s.check(bool(helper), "the helper body is found")
    s.has(helper, SPIN, "the cheap capture_open_ spin runs outside the lock first")
    s.eq(helper.count("std::lock_guard<std::mutex> cap(capture_m);"), 1,
         "the helper takes capture_m exactly once, around the check and the record")
    s.has(helper, "if (!capture_open.load(std::memory_order_acquire)) return cudaEventRecord(ev, st);",
          "check-and-record under capture_m_, atomic against BeginCapture")
    s.check(helper.find(SPIN) < helper.find("std::lock_guard<std::mutex> cap(capture_m);"),
            "no lock is taken until the cheap spin has seen the flag clear")
    s.lacks(helper, "cudaStreamIsCapturing",
            "no ThreadLocal status query: from a foreign thread it can read None mid-capture")
    s.lacks(helper, "cudaEventSynchronize", "the helper never synchronizes")
    s.eq(stage.count("return cudaEventRecord(ev, st);"), 1,
         "the one record inside the helper is the gated one")

    # --- 2. the two direct st_ record sites now go through the helper; no site records directly.
    make = between(stage, "void Engine::stage_events_make(int slots) {",
                   "\n}\n\nvoid Engine::stage_events_free()")
    s.check(bool(make), "stage_events_make is found")
    s.eq(make.count("record_stream_polite(cs(st_), capture_open_, capture_m_,"), 2,
         "both slice seed records (ev_slot_, ev_slot_free_) go through the polite helper")
    s.eq(make.count("cudaEventRecord"), 0, "stage_events_make records nothing directly on st_")
    ring = between(stage, "bool Engine::stage_ring_ensure() {",
                   "// Ends the ring's events and its copy stream")
    s.check(bool(ring), "stage_ring_ensure is found")
    s.has(ring, "record_stream_polite(d->compute, capture_open_, capture_m_, d->free_event[(size_t) s])",
          "the ring free-event seed records on st_ (d->compute) through the polite helper")
    s.eq(ring.count("cudaEventRecord"), 0, "stage_ring_ensure records nothing directly")
    s.eq(prompt.count("stage_events_make("), 1,
         "the sole stage_events_make caller is prompt read setup, outside record() (the helper spin terminates)")

    # --- 3. stage(): the pin wait is capture-gated; closed capture keeps today's sync statement.
    stg = between(stage, "void Engine::stage(const Layer& L,", "}  // namespace hyper")
    s.check(bool(stg), "Engine::stage is found")
    gate = "if (capture_open_.load(std::memory_order_acquire)) {"
    spin = "while ((q = cudaEventQuery(left)) == cudaErrorNotReady) std::this_thread::yield();"
    sync = 'ck(cudaEventSynchronize(left), "expert staging");'
    s.has(stg, gate, "stage()'s pin wait gates on capture_open_ (acquire load)")
    s.has(stg, spin, "capture open: the pin wait query-spins (cudaEventQuery is legal during capture)")
    s.eq(stg.count(sync), 1, "capture closed: today's cudaEventSynchronize statement stands verbatim in the else leg")
    s.check(0 <= stg.find(gate) < stg.find(spin) < stg.find(sync),
            "the query-spin leg sits inside the capture-open gate, before the kept sync leg")
    s.eq(stage.count("cudaEventSynchronize(left)"), 1,
         "the one EventSynchronize call in stage.cpp is the gated closed-capture leg in stage()")
    s.has(stg, "ck(q, \"expert staging\");", "the polite leg still checks its final query status")

    # --- 4. the staging threads themselves: copy-stream ops only, never the capturing stream.
    read_thr = between(stage, "read_stage_th_ = std::thread([this, il, slot, ids] {", "\n    });")
    s.check(bool(read_thr), "the stage_read_queue thread lambda is found")
    s.has(read_thr, "cudaStreamWaitEvent(cs(up_)", "the read staging thread waits/records on up_, not st_")
    s.lacks(read_thr, "cs(st_)", "the read staging thread never names the capturing stream")
    pool_thr = between(pool, "stage_th_ = std::thread([this, il_now, slot_now] {", "\n    });")
    s.check(bool(pool_thr), "the prefetch_moe_layer thread lambda is found")
    s.lacks(pool_thr, "cs(st_)", "the prefetch staging thread never names the capturing stream")
    s.has(pool_thr, "cudaStreamWaitEvent(cs(up_)", "the prefetch staging thread works on up_")
    rows_thr = between(rows, "stage_th_ = std::thread([this, il_now, slot_now] {", "\n        });")
    s.check(bool(rows_thr), "the moe_rows early-fill thread lambda is found")
    s.lacks(rows_thr, "cs(st_)", "the early-fill staging thread never names the capturing stream")
    s.has(rows_thr, "cudaStreamWaitEvent(cs(up_)", "the early-fill staging thread works on up_")

    # --- 5. PLE prefetch threads: host-only by construction (no CUDA call, no launch, any file).
    ple_files = sorted((SRC / "ple/prefetch").glob("*.cpp")) + [SRC / "ple/qwen4_ple.cpp"]
    s.check(len(ple_files) >= 2, "the PLE prefetch files are found")
    for p in ple_files:
        s.check(PLE_CALL.search(p.read_text(encoding="utf-8")) is None,
                f"{p.name}: no CUDA call or kernel launch on any thread (pf_worker faults pages host-side only)")

    # --- 6. expert_scales(): host-only, nothing to gate.
    esc = between(rows, "ExpertScales Engine::expert_scales(const Layer& L, const int32_t* ids) const {",
                  "\n}\n\n// Counts the routed")
    s.check(bool(esc), "expert_scales is found in rows.cpp")
    s.lacks(esc, "cuda", "expert_scales issues no CUDA call: host pointer casts only, legal under capture")
    s.has(runtime_hpp, "inline const float* fp(const Dev& d) { return (const float*) d.p; }",
          "fp() is a pure pointer cast, the only thing expert_scales reads through")
    s.eq(moe.count("expert_scales(L"), 4, "moe.cpp's four expert_scales call sites stay the pointer reads they were")

    # --- 7. no other engine learns the helper.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("record_stream_polite" not in text, f"{unit} keeps its own staging records")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
