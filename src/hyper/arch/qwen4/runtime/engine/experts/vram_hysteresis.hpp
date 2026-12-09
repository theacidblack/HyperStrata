// src/hyper/arch/qwen4/runtime/engine/experts/vram_hysteresis.hpp - the VRAM-squeeze confirmation, pure.
//
// Property: a shrink is warranted only by a squeeze that is real and persistent, never by the first
// sighting of one.  The logged run of 2026-12-09 evicted the expert cache at the start of every
// request (1498 -> 964, 1212 -> 751), with hit rates falling to 61-76% and swaps paying for the
// eviction mid-decode; the decision that caused it is extracted here so a host test pins it without
// a card.  The stash of a single squeeze is the previous answer's tail, or another program's moment.
#pragma once
#include <cstdint>

namespace hyper {
namespace qwen4 {

// Two consecutive sightings of free below the threshold confirm a squeeze; any sighting at or above
// the threshold resets the streak.  Returns whether the shrink may now run.
inline bool squeeze_confirmed(int& streak, int64_t free_mib, int64_t threshold_mib) {
    if (free_mib >= threshold_mib) {
        streak = 0;
        return false;
    }
    return ++streak >= 2;
}

}  // namespace qwen4
}  // namespace hyper