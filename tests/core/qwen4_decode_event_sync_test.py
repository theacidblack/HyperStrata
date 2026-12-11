"""tests/core/qwen4_decode_event_sync_test.py - the decode tail drains, taken or kept.

runtime/engine/decode.cpp drains st_ at eight sites.  Two of them guard follow()'s slot handover to
the follower thread, and everything follow() does before that handover - the claim loop (claim_swap
writes host pointers only), the decay, the victim scan - reads no card result.  Behind
HYPER_QWEN4_DECODE_EVENT_SYNC (on by default, only the exact word "0" disarms it) keep() and
keep_step() record ev_prompt_ on st_ instead of draining, and follow() waits that event only before
the first store that hands a slot to the follower: a refill ask, or a chosen swap's kAsked store.
The follower copies only on kAsked (experts.cpp follow_loop), so no queued kernel can still be
reading the victim slot past that point - the same ordering the drain gave, taken later, with the
GPU tail running under follow()'s host scan instead of the host idling through it.

The other drains are true host dependencies and stay, each with its reason in the code: the draft
and guess_block drains put the pick the caller reads next on the host (mtp_draft_pick writes
h_guesses_/h_block_/h_guess_, read immediately after), the window drain lands the logits/picks the
session samples from, hand_on's drain hands pinned rows to the next card's engine, and the draft
pre-drain is already skipped by HYPER_QWEN4_DRAFT_SYNC's guard whenever cover() moved nothing.

This test fails when the arm stops being read, when keep()/keep_step() lose the record or their
off-branch drain, when follow() waits the event after a slot store (or never), when a kept drain is
silently converted, and when the flag stops being printed by --help, --defaults or the rule sheet.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_decode_event_sync")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    header = (SRC / "runtime/prompt_event_sync.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: read once, on by default, only the exact word "0" disarms it (the prompt arm's shape).
    s.has(header, 'std::getenv("HYPER_QWEN4_DECODE_EVENT_SYNC")', "the arm's variable is read once, in its header")
    s.has(header, "inline bool decode_event_sync_on()", "the reader is header-only, beside prompt_event_sync_on()")
    s.has(header, "static const bool on = [] {", "the value is read once, not a call")
    s.has(header, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "on by default: only the exact word 0 keeps today's drains, as the A/B control")
    s.has(decode, '#include "runtime/prompt_event_sync.hpp"', "the decode path includes the reader")

    # --- 2. the event: created once, lazily, in the member the engine's destroy list already drops.
    s.has(decode, "cudaEvent_t decode_event(void** slot, const char* what) {", "the lazy event helper exists")
    s.has(decode, "    if (*slot == nullptr) {", "the event is created only while its slot is empty")
    s.eq(decode.count("cudaEventCreateWithFlags"), 3,
          "three creation sites: the helper plus the two pre-existing ev_hr_ sites, never one per call")

    # --- 3. the taken sites: keep_step and keep record; the off arm keeps today's drain verbatim.
    s.has(decode, 'ck(cudaEventRecord(decode_event(&ev_prompt_, "keep_step"), cs(st_)), "keep_step");',
          "keep_step records the wait on st_ instead of draining it")
    s.has(decode, 'ck(cudaStreamSynchronize(cs(st_)), "keep_step");',
          "the off branch still drains st_ at keep_step exactly as before")
    s.has(decode, 'ck(cudaEventRecord(decode_event(&ev_prompt_, "keep"), cs(st_)), "keep");',
          "keep records the wait on st_ instead of draining it")
    s.has(decode, 'ck(cudaStreamSynchronize(cs(st_)), "keep");',
          "the off branch still drains st_ at keep exactly as before")
    s.eq(decode.count("qwen4::decode_event_sync_on()"), 3,
          "the arm is read at the two keep sites and follow()'s quiet(), nowhere else")

    # --- 4. follow() waits the event only before a slot reaches the follower.
    s.has(decode, "    const auto quiet = [&] {", "follow() carries the one deferred wait")
    s.has(decode, '        ck(cudaEventSynchronize((cudaEvent_t) ev_prompt_), "keep");',
          "quiet() waits the recorded event, not a whole stream")
    s.has(decode, "        ev_prompt_ = nullptr;",
          "quiet() drops the slot once waited, so no later follow() takes a stale recording")
    s.has(decode, "    if (!refill_.empty()) quiet();   // the first asks this call publishes: the follower may copy at once",
          "the refill asks are waited before their kAsked stores")
    s.has(decode, "        quiet();   // the scan above is host work; the stream must be quiet before this store frees the slot",
          "a chosen swap's kAsked store is waited, after the scan")
    refill_quiet = decode.index("if (!refill_.empty()) quiet();")
    refill_store = decode.index("sp->at.store(Swap::kAsked);")
    s.check(refill_quiet < refill_store, "the refill quiet() precedes the first kAsked store in follow()")
    taken_quiet = decode.index("quiet();   // the scan above is host work")
    taken_store = decode.index("s->at.store(Swap::kAsked);")
    s.check(taken_quiet < taken_store, "the taken-swap quiet() precedes its kAsked store in follow()")
    s.check(decode.index("const auto quiet = [&] {") < decode.index("claim_swap(s);"),
            "quiet() is defined before the claim loop it may wait through")
    s.has(decode, "if (freeze_experts_) return;\n    // HYPER_QWEN4_DECODE_EVENT_SYNC:",
          "a frozen follow() still returns before any wait: it hands no slot over")

    # --- 5. the kept drains: still eight synchronises, the host reads named.
    s.eq(decode.count("cudaStreamSynchronize"), 8,
          "the file still carries the same eight synchronises: the two converted sites keep today's call in their off branch")
    s.eq(decode.count('ck(cudaStreamSynchronize(cs(st_)), "draft");'), 4,
          "all four draft drains stay: draft_many and guess_block hand the pick to the host, draft()'s pair guards cover() and the next host read")
    s.has(decode, 'ck(cudaStreamSynchronize(cs(st_)), "window");',
          "the window drain stays: the logits and fused picks land on the host for the session's sample")
    s.has(decode, 'ck(cudaStreamSynchronize(cs(st_)), "the next card");',
          "hand_on's drain stays: the next card's engine reads the pinned rows")
    for kept, why in (
        ("guesses[of[r]] = h_guesses_[r].token;", "draft_many reads the pick the drain landed, so its drain cannot move"),
        ("return i < block_n_ ? h_block_[i].token : 0;", "guess_block's pick is read by draft() at once"),
        ("*prob = h_guess_->prob;", "draft()'s pick is read by its caller at once"),
    ):
        s.has(decode, kept, f"kept: {why}")

    # --- 6. the flag is printed by both doors and named in the rule sheet (owner order 2026-12-09).
    s.has(defaults, "inline std::string default_decode_event_sync(const Args&) {", "the --defaults row has a reader")
    s.has(defaults, "return default_on_off(hyper::qwen4::decode_event_sync_on());",
          "the row prints the module's own default, not a copy of it")
    s.has(defaults, '{"decode-event-sync", default_decode_event_sync, "environment arm: HYPER_QWEN4_DECODE_EVENT_SYNC=0',
          "the row is registered in the one table")
    s.has(main_cpp, '"  HYPER_QWEN4_DECODE_EVENT_SYNC on: =0 drains st_ whole-stream at keep/keep_step before',
          "--help prints the arm with its compiled default")
    s.has(main_cpp, "follow() takes it only before handing a slot to the follower, so",
          "--help says what it does")
    s.has((SRC / "AGENTS.md").read_text(encoding="utf-8"), "HYPER_QWEN4_DECODE_EVENT_SYNC",
          "the engine's rule sheet names the arm")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
