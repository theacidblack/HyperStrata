// src/hyper/arch/qwen4/runtime/draft_sync.hpp - when a guess still takes the stream drain before its step.
//
// A guess drains the compute stream twice: once before draft_step(), once after likeliest() so the guess is on
// the host.  The first drain belongs to cover(): cover() maps the attention caches' rows at a kKvGrow boundary
// and may shrink the expert cache for the VRAM, and cache memory must not move under work in flight.  A guess
// does not cross that boundary on its own: the verify pass that built the window already called cover(pos + n),
// so during the draft chain cover() has nothing to map and nothing to shrink, and the drain orders nothing.
//
// The rule, one place so a host test can pin it:
//   a read in flight          -> drain (a cache must never shrink or map under a read in flight)
//   guard not armed           -> drain (the exact path that shipped before this guard)
//   cover() moved cache memory-> drain (a map or a shrink still needs the stream quiet)
//   otherwise                 -> skip (cover() was a no-op, so no cache memory moved in this call)
#pragma once

namespace hyper {

/// True only when the guess may skip the drain before draft_step().  `guard_armed` is HYPER_QWEN4_DRAFT_SYNC=1,
/// `cover_moved` is what that call to cover() did, `read_in_flight` is the engine's own read state.
inline bool draft_pre_drain_skippable(bool guard_armed, bool cover_moved, bool read_in_flight) {
    if (read_in_flight) return false;   // a memory-safety rule, not a tuning choice
    if (!guard_armed) return false;     // unset: one drain a guess, the path before this guard
    return !cover_moved;                // cover() did nothing, so there is nothing for the drain to order
}

}  // namespace hyper
