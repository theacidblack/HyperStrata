// include/strata/core/tail_policy.hpp - when an expert outside VRAM may be left out of a call.
//
// `--tail-skip N` is one number for every call: it drops the router's places N and later, in a prompt read and in a
// decode step alike, and it cannot know that a prompt read pays for the fetch while a decode step may not.  It also
// drops an expert the router weighs heavily, as long as its place is low enough.
//
// `--tail-skip auto` decides per expert and per call from what the call already holds:
//
//   * a prompt read is exact.  A dropped expert there is a whole long context built on a sum that is short, and the
//     read is fast enough (thousands of tokens a second) that the fetch hides.
//   * a decode call may drop, but only an expert the router ranks at place 2 or later AND weighs under the share
//     below.  The first two choices always run: they carry most of the token.
//
// Nothing here is timed and nothing here is learned.  The two thresholds are constants, so the same call makes the
// same decision on every run, and a decode that drops nothing behaves exactly like `--tail-skip 0`.
#pragma once

namespace strata::core {

/// A call of more tokens than this is a prompt read, not a decode step.
inline constexpr int kTailAutoDecodeRows = 8;

/// The router's places below this always run.
inline constexpr int kTailAutoMinPlace = 2;

/// An expert whose weight share is at or above this is fetched, never dropped.
inline constexpr float kTailAutoShare = 0.06f;

/// One expert of one call, as the router left it.
struct TailDrop {
    bool auto_mode = false;  ///< `--tail-skip auto`
    int rows = 1;            ///< tokens in this call
    int place = 0;           ///< the router's place for this token, 0 = first choice
    float share = 1.f;       ///< the weight's share of this token's experts' weight, 0..1
    int requested = 0;       ///< the configured place cap; 0 with auto_mode off means never drop
};

/// True when this expert, already known to be outside VRAM, is left out of this call.
inline bool tail_drops(const TailDrop& d) {
    if (!d.auto_mode) return d.requested > 0 && d.place >= d.requested;
    if (d.rows > kTailAutoDecodeRows) return false;   // a prompt read is exact
    if (d.place < kTailAutoMinPlace) return false;
    if (d.share >= kTailAutoShare) return false;
    if (d.requested > 0 && d.place < d.requested) return false;  // an explicit cap still holds
    return true;
}

}  // namespace strata::core
