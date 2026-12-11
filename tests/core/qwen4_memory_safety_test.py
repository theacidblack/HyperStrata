"""tests/core/qwen4_memory_safety_test.py - audited memory-safety findings C1-C5/L1 stay fixed.

C1: the cpu-pipe sum buffer's growth freed a pinned buffer that could still be the source of an
in-flight cudaMemcpyAsync from moe_add() (only the next slot's event was ever waited).  Both slot
events are synchronized before the old buffer is freed, and the pointer is nulled at once.
C2/C3: g_pipe_sums is thread_local but was pinned through hmalloc(), registered in the creating
Engine's host_allocs_ and freed in its destructor sweep - a dangling pointer across Engine lifetimes
on one thread.  The pipe sum is a process-lifetime raw cudaHostAlloc now (the MixedBufs precedent in
the same file), and Engine::hfree() does nothing for a pointer it never registered instead of
erase(end()) undefined behaviour.
C4: the fused prompt group tables (MoeFusedPrompt, MoeFusedIqTable) refilled their pinned h_ptr/
h_start and enqueued cudaMemcpyAsync per run with no wait between runs, so run 1's DMA could read
run 2's bytes.  Each table records an event after its copies and synchronizes it before the next
refill of the same buffer.
C5: a second load() on one Engine kept the first start_swaps() pins at the first slot_max_.  When
slot_max_ has grown past swap_pin_bytes_, start_swaps() drains the follower (no kAsked, no lane
reading, copy streams and pin events waited out), then reallocates every pin to the new slot_max_.
L1: the rows() heat fold bounds-checked heat_use_ only, then wrote last_fire_; both sizes are
checked, mirroring moe().

Source-shape only: no card, no model, no build.  Fails on revert: freeing before the waits, going
back to hmalloc for the pipe sum, the unguarded erase, a refill without its copy-event wait, the
early return that keeps undersized pins, or a one-sided heat bounds check each fail a check below.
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
    s = Suite("qwen4_memory_safety")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    experts = (SRC / "runtime/engine/experts.cpp").read_text(encoding="utf-8")
    engine_cpp = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")

    # --- C1/C2: pipe-sum growth waits BOTH slot events, frees raw, nulls at once, never hmalloc. ---
    grow = between(moe, "if (g_pipe_sums.rows < (size_t) n) {",
                   "const int slot = cpu_pipe::next_slot(g_pipe_sums.slot);")
    s.check(bool(grow), "the pipe-sum growth block is found")
    s.has(grow, "for (int b = 0; b < 2; ++b) {", "growth walks both pipe slots, not only the next one")
    wait_at = grow.find("ck(cudaEventSynchronize((cudaEvent_t) g_pipe_sums.ev[b]), \"cpu experts sum\");")
    free_at = grow.find("ck(cudaFreeHost(g_pipe_sums.second), \"cpu experts sum\");")
    null_at = grow.find("g_pipe_sums.second = nullptr;")
    alloc_at = grow.find("ck(cudaHostAlloc((void**) &g_pipe_sums.second, (size_t) n * e_row * sizeof(float),")
    s.check(wait_at >= 0, "both slot events are synchronized on growth")
    s.check(0 <= wait_at < free_at, "the waits complete before the old pinned buffer is freed")
    s.check(free_at < null_at < alloc_at, "the pointer is nulled immediately after the free, before realloc")
    s.lacks(grow, "hmalloc", "the pipe sum is never hmalloc'd (no Engine registration, no destructor sweep)")
    s.lacks(grow, "hfree(", "the pipe sum is never hfree'd (a raw process-lifetime allocation)")
    s.lacks(moe, "cudaEventSynchronize((cudaEvent_t) g_pipe_sums.ev[slot])",
            "the per-slot reuse guard still polls; only the growth path blocks on both events")
    s.has(moe, "A raw cudaHostAlloc is used on purpose (MixedBufs below)",
          "the pipe sum follows the MixedBufs process-lifetime precedent, stated at its declaration")

    # --- C3: hfree of an unregistered pointer is a no-op, never erase(end()). ---
    hfree = between(engine_cpp, "void Engine::hfree(void* p) {", "// A write into VRAM")
    s.check(bool(hfree), "Engine::hfree is found")
    find_at = hfree.find("auto it = std::find(host_allocs_.begin(), host_allocs_.end(), p);")
    guard_at = hfree.find("if (it == host_allocs_.end()) return;")
    erase_at = hfree.find("host_allocs_.erase(it);")
    s.check(0 <= find_at < guard_at < erase_at,
            "hfree looks the pointer up and returns before erasing when it is missing")
    s.lacks(hfree, "host_allocs_.erase(std::find(", "hfree never erases the find result unchecked")

    # --- C4: every fused group-table refill waits its last copies' event first, records after. ---
    s.eq(rows.count("cudaEvent_t copied = nullptr;"), 2,
         "both fused prompt tables carry a last-copies event (MoeFusedPrompt and MoeFusedIqTable)")
    s.eq(rows.count("cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess"), 2,
         "each table's event is created with its buffers, or the table refuses by name (nullptr)")
    mf = between(rows, "if (MoeFusedPrompt* mf = moe_fused_prompt(n_expert_ + 1)) {",
                 "// a guarded layer's rows are rescaled together after the down")
    s.check(bool(mf), "the fused prompt refill loop is found")
    mf_sync = mf.find('if (mf->copied) ck(cudaEventSynchronize(mf->copied), "moe fused group table");')
    mf_write = mf.find("mf->h_ptr[g] = slot_of(r.j + i);")
    mf_copy = mf.find("ck(cudaMemcpyAsync(mf->d_start, mf->h_start,")
    mf_rec = mf.find('if (mf->copied) ck(cudaEventRecord(mf->copied, cs(st_)), "moe fused group table");')
    s.check(0 <= mf_sync < mf_write, "the fused prompt refill waits the previous copies out before writing")
    s.check(mf_copy < mf_rec, "the fused prompt copies record their event after enqueue")
    iq = between(rows, "if (MoeFusedIqTable* t = moe_fused_iq_table(0, n_expert_ + 1)) {",
                 "for (size_t ri = 0; ri < run_iq.size(); ++ri)")
    s.check(bool(iq), "the fused iq cached refill loop is found")
    iq_sync = iq.find('if (t->copied) ck(cudaEventSynchronize(t->copied), "moe fused iq group table");')
    iq_write = iq.find("t->h_ptr[g] = slot_of(r.j + i);")
    iq_copy = iq.find("ck(cudaMemcpyAsync(t->d_start, t->h_start,")
    iq_rec = iq.find('if (t->copied) ck(cudaEventRecord(t->copied, cs(st_)), "moe fused iq group table");')
    s.check(0 <= iq_sync < iq_write, "the fused iq cached refill waits the previous copies out before writing")
    s.check(iq_copy < iq_rec, "the fused iq cached copies record their event after enqueue")
    staged = between(rows, "if (MoeFusedIqTable* t = moe_fused_iq_table(1, n_expert_ + 1)) {",
                     "int most = 0;")
    s.check(bool(staged), "the fused iq staged refill is found")
    st_sync = staged.find('if (t->copied) ck(cudaEventSynchronize(t->copied), "moe fused iq group table");')
    st_write = staged.find("t->h_ptr[g] = stage_base() + (size_t) jj * step;")
    st_copy = staged.find("ck(cudaMemcpyAsync(t->d_start + 2 * g0, t->h_start + 2 * g0,")
    st_rec = staged.find('if (t->copied) ck(cudaEventRecord(t->copied, cs(st_)), "moe fused iq group table");')
    s.check(0 <= st_sync < st_write, "the fused iq staged refill waits the previous copies out before writing")
    s.check(st_copy < st_rec, "the fused iq staged copies record their event after enqueue")

    # --- L1: the rows() heat fold checks BOTH sizes before writing either, as moe() does. ---
    s.has(rows, "if (heat_base + (size_t) n_expert_ <= heat_use_.size() &&",
          "the rows() heat fold bounds-checks heat_use_")
    s.has(rows, "heat_base + (size_t) n_expert_ <= last_fire_.size()) {",
          "the rows() heat fold bounds-checks last_fire_ too (no write past its sizing)")
    s.has(moe, "(size_t) il * n_expert_ + e < last_fire_.size()) {",
          "the moe() heat write it mirrors keeps its both-size check")

    # --- C5: a second load growing slot_max_ reallocs the follower pins after draining. ---
    s.has(engine_hpp, "size_t swap_pin_bytes_ = 0;",
          "the pins' real capacity is engine state, beside slot_max_")
    head = between(experts, "void Engine::start_swaps() {", "cudaStream_t up = nullptr;")
    s.check(bool(head), "start_swaps and its second-load head are found")
    s.has(head, "if (!swap_.empty()) {", "an existing swap table takes the second-load path, not the bare early return")
    s.has(head, "if (slot_max_ <= swap_pin_bytes_) {",
          "a second load that did not outgrow its pins keeps today's early return")
    s.has(head, "swap_grow_to_locked(floor_n);",
          "the pin-fit second-load return still preallocates the new floor (entries append only)")
    drain_at = head.find("swap_[(size_t) j]->at.load() == Swap::kAsked")
    lane_at = head.find("lane_state_[lane] != 0")
    sync_at = head.find('ck(cudaStreamSynchronize(cs(swap_st_)), "second load pin resize");')
    nulls_at = head.find("swap_pin_[b] = nullptr;")
    pins_at = head.find('swap_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned memory");')
    s.check(0 <= drain_at < pins_at, "the follower is drained of asked copies before any pin moves")
    s.check(drain_at < lane_at < pins_at, "no lane is left reading into its pin when the pins move")
    s.check(lane_at < sync_at < pins_at, "the copy streams are waited out before the pins are freed")
    s.check(sync_at < nulls_at < pins_at, "old pins are freed and nulled before the new slot_max_ allocation")
    s.has(head, "lane_pin_[lane] = (uint8_t*) hmalloc(slot_max_, \"pinned memory\");",
          "lane pins that exist are realloc'd to the new slot_max_ with the rotating pins")
    s.eq(experts.count("swap_pin_bytes_ = slot_max_;"), 2,
         "the capacity is recorded on the first allocation and on the second-load realloc")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
