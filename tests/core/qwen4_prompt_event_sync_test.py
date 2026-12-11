"""tests/core/qwen4_prompt_event_sync_test.py - the prompt path's reuse guards, taken or kept.

TODO.md N2/F8.  runtime/engine/prompt.cpp synchronises a whole stream at 17 sites.  Three of them
guard a buffer whose ordering this file can prove on its own, and behind
HYPER_QWEN4_PROMPT_EVENT_SYNC=1 they become event waits:

  1. the expert staging stream's last copy (up_) - stage_read_join() has returned, so every copy
     this read queued is enqueued; recording there and waiting on st_ means the drain the free
     path already takes before cudaFree() proves both streams, not just the card's;
  2. the group arena's drain - the same stream as the slice drain above, nothing queued between
     the two frees, so the arm asks for one drain where today asks for two;
  3. the rows stream's copies into h_res_ when a read gives up (rs_) - the same shape as 1, on the
     read's own rows stream, whose other user (fetch()) already orders every copy by ev_in_/ev_out_.

The other 14 are true host dependencies and stay, each with its reason in the code.  This test
fails when the arm stops being read, when an event is created per call or left undestroyed, when a
converted site loses its wait or its off-branch, when a kept drain is silently converted (the two
pinned embed refills especially: h_r_ has writers outside a read), and when the flag stops being
printed by --help, --defaults or the engine's rule sheet.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_prompt_event_sync")
    prompt = (SRC / "runtime/engine/prompt.cpp").read_text(encoding="utf-8")
    header = (SRC / "runtime/prompt_event_sync.hpp").read_text(encoding="utf-8")
    engine = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    destroy = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: read once, on by default (2026-12-10), only the exact word "0" disarms it.
    s.has(header, 'std::getenv("HYPER_QWEN4_PROMPT_EVENT_SYNC")', "the arm's variable is read once, in its own header")
    s.has(header, "inline bool prompt_event_sync_on()", "the reader is header-only, as gr_fast_on() is")
    s.has(header, "static const bool on = [] {", "the value is read once, not a call")
    s.has(header, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "on by default: only the exact word 0 keeps today's drains, as the A/B control")
    s.has(prompt, '#include "runtime/prompt_event_sync.hpp"', "the prompt path includes the reader")
    s.has(prompt, "const bool event_sync = qwen4::prompt_event_sync_on();",
          "a read takes the arm once, before any of the sites below")

    # --- 2. the event: created once, a member, dropped by the engine's own destroy list.
    s.has(prompt, "cudaEvent_t prompt_event(void** slot, const char* what) {", "the lazy event helper exists")
    s.has(prompt, "    if (*slot == nullptr) {", "the event is created only while its slot is empty")
    s.eq(prompt.count("cudaEventCreateWithFlags"), 1, "one creation site in the file, inside the helper")
    s.has(engine, "void* ev_prompt_ = nullptr;", "the event is a member, as ev_in_/ev_out_ are")
    s.has(destroy, "ev_prompt_", "ev_prompt_ is in the engine's destroy list, so the arm leaks no event")

    # --- 3. the taken sites, each with today's call kept in its off branch.
    s.has(prompt, 'ck(cudaEventRecord(prompt_event(&ev_prompt_, "the expert staging buffer"), cs(up_)),',
          "the staging stream's last copy is recorded, not drained")
    s.has(prompt, 'ck(cudaStreamWaitEvent(cs(st_), prompt_event(&ev_prompt_, "the expert staging buffer"), 0),',
          "and waited on the card's own stream")
    s.has(prompt, 'ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");',
          "the off branch still drains up_ exactly as before")
    s.has(prompt, "if (!(event_sync && slices_here)) ck(cudaStreamSynchronize(cs(st_)), \"the group arena\");",
          "the group arena's drain is skipped only when the slice drain above already covered st_")
    s.has(prompt, "const bool slices_here = !stage_more_.empty();",
          "the slice test is taken once, so the arena's branch reads the same answer")
    s.has(prompt, "if (host && event_sync) {", "the rows stream's drain is taken only on the host path it guards")
    s.has(prompt, 'ck(cudaEventRecord(prompt_event(&ev_prompt_, "read"), cs(rs_)), "read");',
          "the rows stream's copies are recorded")
    s.has(prompt, 'ck(cudaStreamWaitEvent(cs(st_), prompt_event(&ev_prompt_, "read"), 0), "read");',
          "and waited on st_, whose drain below then proves both streams")
    s.has(prompt, 'ck(cudaStreamSynchronize(cs(rs_)), "read");',
          "the off branch still drains rs_ exactly as before")
    s.eq(prompt.count("prompt_event(&ev_prompt_"), 4,
          "two sites, a record and a wait each: nothing else asks for the event")

    # --- 4. the kept sites: still 17 synchronises, and the ones that must not move are named.
    s.eq(prompt.count("cudaStreamSynchronize"), 17,
          "the file still carries the same 17 synchronises: an arm site keeps today's call in its branch")
    s.eq(prompt.count('cudaStreamSynchronize(cs(st_)), "read"'), 7,
          "the seven read drains on st_ are the host's (start, abort, both marks, end, gave-up, arm drain)")
    s.eq(prompt.count('cudaStreamSynchronize(cs(rs_)'), 3,
          "the rows stream keeps its judge, its next-card hand-off and its exception drain")
    s.eq(prompt.count('ck(cudaStreamSynchronize(cs(st_)), "embed");   // hb\'s last copy has left it'), 2,
          "both pinned embed refills keep today's whole-stream drain: h_r_ has writers outside a read")
    s.has(prompt, "so \"this buffer's last copy\" is not provable from",
          "the grouped refill says why the arm leaves it")
    s.has(prompt, "Stays for the grouped loop's reason",
          "and the second read path says the same")
    for kept, why in (
        ('ck(cudaStreamSynchronize(cs(st_)), "the prefill\'s shrink");', "the phase shrink hands VRAM back to the driver"),
        ('ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");', "the host frees the slices"),
        ('ck(cudaStreamSynchronize(cs(st_)), "the group arena");', "the host frees the arena"),
        ('ck(cudaStreamSynchronize(cs(st_)), "the next card");', "the next card reads the rows"),
    ):
        s.has(prompt, kept, f"kept: {why}")

    # --- 5. the flag is printed by both doors and named in the rule sheet (owner order 2026-12-09).
    s.has(defaults, "inline std::string default_prompt_event_sync(const Args&) {", "the --defaults row has a reader")
    s.has(defaults, "return default_on_off(hyper::qwen4::prompt_event_sync_on());",
          "the row prints the module's own default, not a copy of it")
    s.has(defaults, '{"prompt-event-sync", default_prompt_event_sync, "environment arm: HYPER_QWEN4_PROMPT_EVENT_SYNC=0',
          "the row is registered in the one table")
    s.has(main, '"  HYPER_QWEN4_PROMPT_EVENT_SYNC on: =0 drains the prompt path\'s staging stream and rows',
          "--help prints the arm with its compiled default")
    s.has(main, "stream as whole-stream waits; unset lands them on an event ordered",
          "--help says what it does")
    s.has((SRC / "AGENTS.md").read_text(encoding="utf-8"), "`HYPER_QWEN4_PROMPT_EVENT_SYNC` (`runtime/prompt_event_sync.hpp`) is on by default",
          "the engine's rule sheet names the arm and that it is on by default")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
