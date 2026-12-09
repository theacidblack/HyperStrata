// src/hyper/arch/qwen4/runtime/engine/experts/vram_hysteresis.hpp - the VRAM-squeeze confirmation, pure.
//
// Property: a shrink is warranted only by a squeeze that is real and persistent, never by the first
// sighting of one.  The logged run of 2026-12-09 evicted the expert cache at the start of every
// request (1498 -> 964, 1212 -> 751), with hit rates falling to 61-76% and swaps paying for the
// eviction mid-decode; the decision that caused it is extracted here so a host test pins it without
// a card.  The stash of a single squeeze is the previous answer's tail, or another program's moment.
#pragma once
#include <cstddef>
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

// The long-context floor.  The healthy runs of 2026-12-09 held 1950..1965 expert slots (about 3.5
// GiB) and decoded at 36..43 t/s; the collapsed run held 1005 (1.81 GiB) and decoded at 2.4 t/s.
// A shrink may not take the cache below 1536 slots, 78 percent of that healthy band and about
// 2.75 GiB at the recorded 1.84 MiB a slot.  That keeps the working set of a long context resident
// while still letting a real squeeze give back the 400-odd slots above it.
inline constexpr int kExpertCacheFloorSlots = 1536;

// The floor decision, pure so a host test pins it without a card.  `want_bytes` is what the squeeze
// asked for; the result is what the cache may actually give.  `mapped_bytes` and `cached_slots` are
// the cache as it stands; the average slot is taken from them because slot sizes differ by trade.
// The flag off returns `want_bytes` unchanged: today's decision, byte for byte.
inline size_t cache_shrink_bytes(size_t want_bytes, size_t mapped_bytes, int cached_slots, bool floor_on) {
    if (!floor_on || cached_slots <= 0 || mapped_bytes == 0) return want_bytes;
    const size_t slot_bytes = mapped_bytes / (size_t) cached_slots;
    const size_t floor_bytes = slot_bytes * (size_t) kExpertCacheFloorSlots;
    if (mapped_bytes <= floor_bytes) return 0;
    const size_t room = mapped_bytes - floor_bytes;
    return want_bytes < room ? want_bytes : room;
}

// The request-boundary rule: the shrink decision runs between requests, never between two prompt
// chunks of one request.  `read_active` is true for the whole read, all its chunks included, so a
// plan made there is refused; the KV-growth path keeps its own shrink inside shrink_cache().
inline size_t plan_cache_shrink(size_t want_bytes, size_t mapped_bytes, int cached_slots, bool floor_on,
                                bool read_active) {
    if (floor_on && read_active) return 0;
    return cache_shrink_bytes(want_bytes, mapped_bytes, cached_slots, floor_on);
}

}  // namespace qwen4
}  // namespace hyper