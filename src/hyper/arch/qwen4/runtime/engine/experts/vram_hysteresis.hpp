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
#include <cstdlib>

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

// HYPER_QWEN4_PREFILL_ROOM (default on; read once).  The floor is a decode-time guarantee: the cache a
// long context decodes on must stay at or above kExpertCacheFloorSlots.  A prompt read borrows the
// same room only for the length of the read, and gives it back at end_read(), so the floor has no
// business refusing the phase swap or the read's staging lend.  On this rig the floor held 2.80 GiB
// through the read, free VRAM fell to 44 MiB under a 192 MiB reserve, widen_stage() could not take
// the wide buffer, the slices were refused and every layer staged in several short rounds: prefill
// 961 -> 650 t/s on the same rig.  =0 restores today's floor-capped behaviour byte for byte.
inline bool prefill_room_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_PREFILL_ROOM");
        return !(v && v[0] == '0');
    }();
    return on;
}

// Whether the floor applies to this shrink.  It does not while the read is borrowing the room
// (`phase` is the engine's read_active_ / phase_shrunk_ state) and the flag is on.  Everywhere else,
// and with the flag off, the floor is the unchanged decision.
inline bool floor_applies(bool floor_on, bool phase_room_on, bool phase) {
    return floor_on && !(phase_room_on && phase);
}

// The staging-slice fund, pure so a host test pins it without a card.  A grouped read overlaps the
// next layer's expert copy with the layer under way only when it holds a second staging slice; funded
// from free VRAM alone that slice almost never exists (the cache takes the card to the reserve at
// load), so every layer staged serially between computes.  The fund keeps the arena lend's own law -
// a quarter of the cache and 768 MiB held back, at most 60% lent - applied to this runner's own cache,
// so the share scales with concurrency and context automatically: one runner at 131k lends a slice,
// eight runners or a 1M context hold too little cache to lend and keep today's serial staging instead
// of failing to start.  `lend` is what free VRAM above `keep` does not cover; the caller shrinks the
// cache by it and the read's restore grows the cache back.
struct SliceFund {
    int slices = 0;
    size_t lend = 0;
};
inline SliceFund slice_fund(size_t free_b, size_t keep, size_t slice_bytes, int want, size_t cache_mapped) {
    SliceFund r;
    if (want <= 0 || slice_bytes == 0) return r;
    const size_t free_above = free_b > keep ? free_b - keep : 0;
    const size_t floor_b = cache_mapped / 4 > (size_t(768) << 20) ? cache_mapped / 4 : (size_t(768) << 20);
    const size_t lend_cap = cache_mapped > floor_b ? std::min(cache_mapped - floor_b, cache_mapped / 5 * 3) : 0;
    const size_t afford = (free_above + lend_cap) / slice_bytes;
    const size_t n = afford < (size_t) want ? afford : (size_t) want;
    r.slices = (int) n;
    const size_t need = n * slice_bytes;
    r.lend = need > free_above ? need - free_above : 0;
    return r;
}

// The floor re-applied at the read's end: bytes the cache must take back before decode resumes, 0
// when it already sits at or above the floor.  The average slot is taken from the cache as it
// stands, as cache_shrink_bytes() takes it.
inline size_t floor_restore_bytes(size_t mapped_bytes, int cached_slots) {
    if (cached_slots <= 0 || mapped_bytes == 0) return 0;
    const size_t slot_bytes = mapped_bytes / (size_t) cached_slots;
    const size_t floor_bytes = slot_bytes * (size_t) kExpertCacheFloorSlots;
    return mapped_bytes < floor_bytes ? floor_bytes - mapped_bytes : 0;
}

}  // namespace qwen4
}  // namespace hyper