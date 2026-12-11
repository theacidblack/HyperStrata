// src/hyper/arch/qwen4/runtime/prompt_event_sync.hpp - the prompt path's event-batched waits, read once,
// on by default (2026-12-10); HYPER_QWEN4_PROMPT_EVENT_SYNC=0 keeps today's drains as the A/B control.
//
// runtime/engine/prompt.cpp holds 17 cudaStreamSynchronize sites (TODO.md N2/F8).  Fourteen of them are true
// host dependencies and stay, each with its reason in the code: a phase shrink hands VRAM back to the driver,
// a read measures free VRAM before it lends or maps some, a mark copies a layer's state to the host, the next
// card reads the rows the host holds, a gave-up read must not leave copies behind, the exception path is the
// same, and a pinned embed buffer's fill cannot be proven from this file alone (h_r_ has writers outside a
// read, which is why the two refills keep today's drain).
//
// Three are guards this file can prove on its own, and the arm takes them:
//   1. the expert staging stream's last copy, at a read's end (up_): stage_read_join() has returned, so every
//      copy this read queued is enqueued; recording there and waiting on st_ means the drain the free path
//      already takes before cudaFree() proves both streams, instead of a second whole-stream drain;
//   2. the group arena's drain: the same stream as the slice drain above with nothing queued between the two
//      frees, so the arm asks for one drain where today asks for two;
//   3. the rows stream's copies into h_res_, when a read gives up (rs_): the same shape as 1, on the read's
//      own rows stream, whose other user (fetch()) already orders every copy with ev_in_/ev_out_.
//
// Off (unset, empty, or any word but "1"), every site is today's code path, statement for statement: each
// arm branch above keeps today's call in its else.  The event exists only while the arm is set: created on
// first use (never a call) into a member engine.hpp declares, and dropped by engine.cpp's own destroy list.
#pragma once

#include <cstdlib>

namespace hyper::qwen4 {

/// The decode arm: read once.  On by default; only the exact word "0" disarms it, keeping today's drains
/// at keep()/keep_step() statement for statement.  runtime/engine/decode.cpp records the compute stream's
/// event there and follow() waits it only before handing a slot to the follower, so follow()'s host scan
/// overlaps the GPU tail the drain used to idle through.  The event is the same member the prompt sites
/// use (ev_prompt_): the two paths never overlap on one engine's thread, and follow() drops the slot to
/// null once it has waited it, so a later prompt read recreates it on first use.
inline bool decode_event_sync_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_DECODE_EVENT_SYNC");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

/// The arm: read once.  On by default; only the exact word "0" disarms it, keeping today's waits
/// statement for statement at the three sites, so the control arm reproduces the pre-port sequence.
inline bool prompt_event_sync_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_PROMPT_EVENT_SYNC");
        // Default on (2026-12-10): the three converted sites keep today's wait in their own else branch,
        // so =0 is the statement-identical control for the A/B; every other value arms it.
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

}  // namespace hyper::qwen4
