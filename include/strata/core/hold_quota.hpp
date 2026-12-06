// include/strata/core/hold_quota.hpp - the arithmetic behind the working-set minimum a RAM hold raises.
// Pure functions only: no Windows headers, no Engine, no CUDA, no model, so a host test can pin the law.
//
// The law, and the trap it replaces.
//
// VirtualLock on Windows can lock at most the process's working-set minimum, so the RAM hold raises the
// minimum before its first lock.  The raise must be the whole set outside VRAM plus the floor that stays
// free.  It must NOT be clamped by the RAM free at that moment: the warm pass has already faulted those
// pages into the process's working set, so they are not "available", and clamping by the leftover asks for
// only the leftovers.  On the reference rig that was 5.9 GiB of a 16.8 GiB set, and VirtualLock then
// stopped at 5.9 GiB with ERROR_WORKING_SET_QUOTA (1453).
//
// The one clamp that is real is the PC's physical RAM less the floor: a minimum past that is refused and
// would only lower the target.  `physical` is 0 when the machine cannot say, and then nothing is clamped.
#pragma once

#include <cstdint>

namespace strata::core {

/// The working-set minimum to ask for, in bytes.
///   base_min      the minimum already in force (GetProcessWorkingSetSizeEx's first value)
///   want          every byte of the set the hold locks (the experts outside VRAM)
///   floor_bytes   the RAM that stays free for the rest of the process
///   physical      the PC's physical RAM, or 0 when unknown
/// Returns base_min + want + floor_bytes, clamped only to physical - floor_bytes, and never below base_min.
inline std::uint64_t hold_working_set_min(std::uint64_t base_min, std::uint64_t want,
                                          std::uint64_t floor_bytes, std::uint64_t physical) {
    const std::uint64_t cap =
        physical ? (physical > floor_bytes ? physical - floor_bytes : 0) : ~std::uint64_t(0);
    if (want > cap) return cap;                     // the set is larger than the PC: ask for all the RAM it has
    const std::uint64_t room = cap - want;
    if (base_min > room) return cap;                // base + want already reaches the cap
    const std::uint64_t left = room - base_min;     // headroom above base_min + want
    return floor_bytes > left ? cap : base_min + want + floor_bytes;
}

/// The RAM a hold may pin for experts outside VRAM, in bytes: the free RAM less the floor
/// that stays free, and never past physical RAM less that floor.
///   free_ram      RAM available now
///   floor_bytes   the RAM that stays free for the rest of the process
///   physical      the PC's physical RAM, or 0 when unknown
/// An outsider (an expert with no use rating) is not pinned at all: it stays in the file
/// mapping, which costs no RAM until a token routes to it.
inline std::uint64_t hold_budget(std::uint64_t free_ram, std::uint64_t floor_bytes,
                                std::uint64_t physical) {
    const std::uint64_t cap =
        physical ? (physical > floor_bytes ? physical - floor_bytes : 0) : ~std::uint64_t(0);
    const std::uint64_t free_less_floor = free_ram > floor_bytes ? free_ram - floor_bytes : 0;
    return free_less_floor < cap ? free_less_floor : cap;
}

}  // namespace strata::core
