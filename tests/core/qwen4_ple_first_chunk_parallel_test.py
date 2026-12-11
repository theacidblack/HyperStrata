"""tests/core/qwen4_ple_first_chunk_parallel_test.py - the cold first PLE chunk is faulted by the pool
in parallel slices, not by one worker serially.

Audit 5d8de317d measured cold PLE row fetch at 0.69 ms/token against a ~0.013 ms/token NVMe floor: the
first gather chunk (kPleChunkRows = 512 tokens) was claimed whole by one prefault worker, which hashed
it, prefetched it and touched its ~8192 unique pages one fault at a time while the compute thread waited
on pf_tokens_done >= 512.  The pool now claims 64-token slices in prompt order under pf_m, so up to eight
workers hash, fault and warm distinct slices of the first chunk at once.  A slice hashes exactly as the
same tokens did inside a chunk-sized block: the claim copies the slice's two predecessors under pf_m and
the hash loop reads tok/p1/p2 from that local copy.

Unchanged by construction, and pinned here: the gather's wait predicate and its bound, the copy that
follows it, the per-slice prefetch -> touch -> warm order, pf_tokens_done counted only after a slice's
touch and warm under pf_m, and pf_stop() joining the pool before close_map() unmaps the view.  The table
stays a read-only mapping: no page is copied into private RAM or VRAM (section 3 of the Qwen4 rules).

Source-shape only: no card, no model, no build.  Reverting the claim to a whole chunk (or the warm lock,
or the gather predicate) fails this file.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def region(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


def main() -> int:
    s = Suite("qwen4_ple_first_chunk_parallel")
    ple_hpp = (SRC / "ple/qwen4_ple.hpp").read_text(encoding="utf-8")
    reader = (SRC / "ple/reader/qwen4_ple_reader.cpp").read_text(encoding="utf-8")
    prefetch = (SRC / "ple/prefetch/qwen4_ple_prefetch.cpp").read_text(encoding="utf-8")

    # --- the slice: 64 tokens a claim, eight slices a gather chunk, the pool's own maximum width.
    s.has(prefetch, "constexpr size_t kPleTokenSliceTokens = 64;",
          "one token slice is 64 tokens")
    chunk = re.search(r"kPleChunkRows = (\d+);", ple_hpp)
    s.check(chunk is not None, "the gather chunk constant is present")
    if chunk:
        s.eq(int(chunk.group(1)) % 64, 0, "the gather chunk is a whole number of 64-token slices")
        s.eq(int(chunk.group(1)) // 64, 8, "the shipped chunk is eight slices, the pool's maximum width")

    worker = region(prefetch, "void PleTable::Impl::pf_worker() {",
                    "void PleTable::Impl::pf_stop() {")
    s.has(worker, "b = std::min(pf_tokens.size(), a + kPleTokenSliceTokens);",
          "a worker claims one 64-token slice, not a whole gather chunk")
    s.lacks(worker, "b = std::min(pf_tokens.size(), a + (size_t) kPleChunkRows);",
          "the serial whole-chunk claim is gone")
    s.has(worker, "a = pf_tok_next;", "slices are claimed in prompt order from pf_tok_next")
    s.has(worker, "pf_tok_next = b;", "the claim advances pf_tok_next under pf_m")
    s.has(worker, "++pf_tok_outstanding;", "the claim counts itself outstanding under pf_m")

    # --- a slice hashes exactly as the same tokens did inside a chunk block: both predecessors are
    # copied under pf_m into the worker's own vector before any hashing.
    s.has(worker, "const size_t from = a >= 2 ? a - 2 : 0;",
          "both predecessors of a slice are copied with it")
    s.has(worker, "block.assign(pf_tokens.begin() + (std::ptrdiff_t) from,",
          "the slice's tokens are copied under pf_m, so a later append cannot move them")
    s.has(worker, "ple_rows_for_context(meta, tok, p1, p2, rows.data() + i * (size_t) nhead);",
          "the slice hashes with the same context rule as a chunk block")
    s.has(worker, "page_list(rows.data(), rows.size(), pages);",
          "the slice's unique pages come from the same first-touch page list")

    # --- per slice: one batched prefetch, then the touches, then the warm; the token count lands only
    # after all three, under pf_m, and the condition variable wakes the gather.
    pre_i = worker.index("prefetched = (uint64_t) prefetch_page_list(map_base, pages.data(), pages.size(), ranges);")
    touch_i = worker.index("for (uint64_t page : pages) touch_page(page);")
    warm_i = worker.index("if (latency_armed) warm_block(rows.data(), rows.size());")
    s.check(pre_i < touch_i < warm_i,
            "per slice the order is prefetch, touch, warm (the latency arm's gated warm is unchanged)")
    done_i = worker.index("pf_tokens_done += (uint64_t) (b - a);")
    s.check(warm_i < done_i, "pf_tokens_done is counted only after the slice's touch and warm")
    s.check("std::lock_guard<std::mutex> lk(pf_m);" in worker[warm_i:done_i],
            "the done counter is incremented under pf_m")
    s.has(worker, "pf_cv.notify_all();", "completion wakes the gathering thread")

    # --- concurrent slices warm under one claim: two rows of a set cannot take the same empty way.
    warm_put = region(prefetch, "bool PleTable::Impl::warm_put(uint32_t row, const uint8_t* src) {",
                      "bool PleTable::Impl::warm_block(const uint32_t* rows, size_t n) {")
    lock_i = warm_put.index("std::lock_guard<std::mutex> lk(pf_m);")
    pub_i = warm_put.index("keys[base + (size_t) w] = row;")
    s.check(lock_i < pub_i, "warm_put claims, copies and publishes under pf_m")
    s.has(warm_put, "std::atomic_thread_fence(std::memory_order_release);",
          "the key still publishes after the row bytes")

    # --- the gather side is untouched: the same bounded wait on the same predicate before the same copy.
    s.has(reader, "constexpr unsigned kPleFirstChunkWaitMs = 3000;",
          "the first-chunk wait bound is unchanged")
    wait_i = reader.index("im.pf_cv.wait_for(lk, std::chrono::milliseconds(kPleFirstChunkWaitMs / 2)")
    pred_i = reader.index("return im.pf_quit || im.pf_tokens_done >= (uint64_t) first ||", wait_i)
    copy_i = reader.index("im.copy_pages_mapped(0, im.pages.size(), rows);", wait_i)
    s.check(wait_i < pred_i < copy_i,
            "the gather still waits on pf_tokens_done >= first before copy_pages_mapped reads a page")
    s.has(reader, "const size_t first = std::min<size_t>(im.pf_tokens.size(), (size_t) kPleChunkRows);",
          "the wait target is still the first gather chunk")

    # --- close ordering: the pool stops (and joins) before the view is unmapped, slices included.
    stop = region(prefetch, "void PleTable::Impl::pf_stop() {",
                  "/// Queues the OS reads for pages [begin, end)")
    s.has(stop, "pf_quit = true;", "pf_stop flags the pool to quit")
    s.has(stop, "for (std::thread& th : pf_pool) th.join();", "pf_stop joins every worker")
    s.check(reader.index("impl_->pf_stop();") < reader.index("impl_->close_map();"),
            "close() stops the pool before unmapping the view")

    # --- streaming invariant (Qwen4 AGENTS.md section 3): slices touch the read-only mapping only;
    # nothing here copies the table into private RAM or VRAM, and HYPER_PLE_RAM keeps its owner-call
    # shape (opt-in whole-extent advise, still under ram_warm).
    s.has(prefetch, "(void) *(const volatile uint8_t*) (map_base + page * (uint64_t) kPlePageBytes);",
          "touch_page still only faults the mapped page")
    s.lacks(prefetch, "alloc_page_aligned", "the prefetch pool allocates no table copy")
    s.has(reader, "if (ram_warm && production) {", "HYPER_PLE_RAM semantics are untouched")
    s.has(reader, "im.warm_all_mapped((uint64_t) first, (uint64_t) need, 0);",
          "the opt-in RAM warm is still the one whole-extent advise")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
