"""tests/core/qwen4_basinkv_async_test.py - K1 slice 3, the gather issued one chunk ahead.

Slice 2 made the issue legal: a pinned stage cannot be evicted, so the gather for chunk N+1 may run
while chunk N's attention reads its own stage.  Slice 3 uses that law.  The gather moves to its own
non-blocking stream, one chunk ahead of the reader and never more:

- chunk N+1's claim lists are resolved and its gather is issued while chunk N's attention is only
  enqueued, never finished;
- the gather records an event after its launch, and chunk N+1's attention waits that event on the
  compute stream instead of the gather synchronising;
- the record the gather stream waits on names the read of the chunk `ring` before it (the one earlier
  read that shared its stage), so the gather cannot overwrite a slot still being read;
- the depth is one: only `ci + 1` is ever prepared, never `ci + 2`, and the ring stays kStagingStages;
- the release/pin points are slice 2's, unchanged: stage N-2 released before chunk N's resolve, chunk
  N pinned after it;
- an arm-off run, a recorded launch or a failed stream keeps slice 2's in-call issue and the reader
  takes no wait.  No synchronisation is added to the armed path.

Source-shape test: no card, no model, no build.  No speed claim; the numbers come from a lab run.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_basinkv_async")
    attend = (SRC / "model/attend.cpp").read_text(encoding="utf-8")
    store = (SRC / "model/attend_store.cpp").read_text(encoding="utf-8")
    hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    tier = (SRC / "cache/kv_host/kv_tier.hpp").read_text(encoding="utf-8")

    # --- the lane: one non-blocking stream and two event pairs, opened once an engine.
    s.has(attend, "struct BasinGatherLane {", "the gather lane is one structure")
    s.has(attend, "cudaStream_t st = nullptr;", "the lane owns its stream")
    s.has(attend, "cudaEvent_t ev_pre[2] = {nullptr, nullptr};",
          "the gather stream waits two compute-stream records")
    s.has(attend, "cudaEvent_t ev_gather[2] = {nullptr, nullptr};",
          "the reader waits two gather records")
    s.has(attend, "cudaStreamCreateWithFlags(&l.st, cudaStreamNonBlocking);",
          "the stream is non-blocking so it overlaps the compute stream")
    s.has(attend, "cudaEventCreateWithFlags(&l.ev_pre[i], cudaEventDisableTiming);",
          "the record is a timing-free event")
    s.has(attend, "cudaEventCreateWithFlags(&l.ev_gather[i], cudaEventDisableTiming);",
          "the gather record is a timing-free event")
    s.has(attend, "BasinGatherLane* lane = hold_pins ? basin_gather_lane(this) : nullptr;",
          "the lane is taken only by the armed, uncaptured path")

    # --- the failure is a named line and an in-call issue, never a hidden sync.
    s.has(attend, "the gather stream or its events did not open", "a failed lane prints one named line")
    s.has(attend, "the gather issues in-call this run", "a failed lane keeps the in-call issue")
    s.has(attend, "const bool async_ok = lane != nullptr && lane->ok;",
          "the lane's own flag decides the async arm")
    s.has(attend, "const cudaStream_t gst = async_ok ? lane->st : cs(st_);",
          "the gather stream is the lane's, else the compute stream")

    # --- the gather is launched on that stream and records its event after the launch.
    s.has(attend, "plan, gblocks.data(), gslots.data(), got, gst);", "the gather launches on the lane")
    s.has(attend, "kv_place_ring_fixups(ord, resolved[(size_t) c].block, resolved[(size_t) c].slot, gst);",
          "the ring fixups stay in the gather's order on its stream")
    s.has(attend, "kv_place_block(ord, resolved[(size_t) c].block, resolved[(size_t) c].slot, gst);",
          "a refused gather's copies stay in the gather's order on its stream")
    s.has(store, "void Qwen4::kv_place_block(int ord, int block, int slot, void* stream) {",
          "the block copy takes the stream it queues on")
    s.has(store, "void Qwen4::kv_place_ring_fixups(int ord, int block, int slot, void* stream) {",
          "the fixups take the same stream")
    s.has(hpp, "void kv_place_block(int ord, int block, int slot, void* stream = nullptr);",
          "the default keeps every other caller on the compute stream")

    prep_at = attend.index("const auto run_chunk = [&](const Chunk& job")
    read_at = attend.index("if (!do_read) return;", prep_at)
    prep = attend[prep_at:read_at]
    gather_at = prep.index("kv_host::kv_host_gather_claims(")
    record_at = prep.index("cudaEventRecord(lane->ev_gather[idx % 2], gst)")
    s.check(gather_at < record_at, "the gather's event is recorded after its launch")
    s.has(prep, "cudaStreamWaitEvent(gst, lane->ev_pre[idx % 2], 0)",
          "the gather stream waits the compute stream's record, so it cannot overwrite a live read")

    # --- the reader waits that event on the compute stream before the attention launch.
    tail = attend[read_at:attend.index("const auto sparse_read", read_at)]
    wait_at = tail.index("cudaStreamWaitEvent(cs(st_), lane->ev_gather[idx % 2], 0)")
    attn_at = tail.index("qwen4::attend_flash_q4_split(")
    s.check(wait_at < attn_at, "the read waits the gather's event before the first attention launch")
    s.has(tail, "if (!do_read) return;", "a prepare-only half launches no attention")

    # --- exactly one chunk ahead, never two, and no deeper queue anywhere.
    s.has(attend, "run_chunk(chunks[(size_t) ci + 1], false, (size_t) ci + 1);",
          "the next chunk is prepared before this one is read")
    s.lacks(attend, "chunks[(size_t) ci + 2]", "no chunk is ever prepared two ahead")
    s.has(attend, "if (async_ok && !chunks.empty()) run_chunk(chunks[0], false, 0);",
          "the first chunk is prepared before the loop")
    loop_at = attend.index("if (async_ok && !chunks.empty()) run_chunk(chunks[0]")
    loop = attend[loop_at:attend.index("if (hold_pins) {", loop_at)]
    s.check(loop.index("chunks[(size_t) ci + 1], false") < loop.index("run_chunk(chunks[ci], true, ci);"),
            "prepare N+1 is issued before the read of N: one chunk in flight")
    s.has(tier, "inline constexpr int kStagingStages = 2;", "the ring depth stays two stages")

    # --- the pin law is slice 2's, unchanged: release before resolve, pin after it.
    s.has(prep, "const bool do_prepare = !do_read || !async_ok;",
          "the in-call fallback prepares in the reader's own call")
    release_at = prep.index("kv_host_.unpin(ord, old.data(), (int) old.size(), seq);")
    resolve_at = prep.index("kv_host_.resolve(")
    pin_at = prep.index("kv_host_.pin(ord, stage.data(), (int) stage.size(), seq);")
    s.check(release_at < resolve_at, "stage N-2 is released before chunk N's resolve")
    s.check(resolve_at < pin_at, "chunk N is pinned after its resolve")
    s.check(attend.count("kv_host_.pin(ord,") == 1, "the hold is taken from one place")
    s.check(attend.count("kv_host_.unpin(ord,") == 2,
            "two releases: the stage reuse and the end-of-call sweep")

    # --- the fallbacks are slice 2's: arm off/recording issues in-call, a missing pinned arena or a
    #     sequence-mismatched ring keeps today's per-block loop, and the lane failure is its own line.
    s.has(attend, "basin_gather_fallback(\"the host arena is pageable, not page-locked\");",
          "the pageable arena still falls back to today's loop")
    s.has(attend, "basin_gather_fallback(\n                                            \"the append ring's live window is another sequence's\");",
          "the sequence-mismatched ring still falls back to today's loop")
    s.has(attend, "if (kv_host::basinkv_gather_armed() && !recording_ && got > 0) {",
          "the gather gate is unchanged")
    s.has(attend, "const bool hold_pins = kv_host::basinkv_gather_armed() && !recording_;",
          "arm off and a capture never take a lane")

    # --- no synchronisation was added to the armed path.
    s.lacks(prep, "cudaStreamSynchronize", "the prepare half never synchronises the stream")
    s.lacks(tail, "cudaStreamSynchronize", "the read half never synchronises the stream")
    s.lacks(tail, "cudaDeviceSynchronize", "the read half never synchronises the device")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
