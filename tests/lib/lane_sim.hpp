// tests/lib/lane_sim.hpp - a card, simulated from the lane table.
//
// No CUDA call, no driver, no card: the same arithmetic a driver uses to decide how many blocks fit,
// applied to the limits the lane table records.  A test can therefore ask "how many blocks of 1024
// threads at 64 registers does an RTX 3060 hold" on any machine, including one with no NVIDIA card.
#pragma once

#include "strata/core/gpu_lane.hpp"

#include <cstdint>

namespace strata::test {

/// How many blocks of `threads` threads and `regs` registers a lane can keep resident.  `smem` is
/// the dynamic shared memory a block asks for; the static 48 KiB is already inside `smem_sm`.
struct Occupancy {
    int by_blocks = 0;
    int by_threads = 0;
    int by_regs = 0;
    int by_smem = 0;
    int resident = 0;
};

inline Occupancy occupancy(const strata::core::GpuLane& l, int threads, int regs, uint64_t smem) {
    Occupancy o;
    const int regs_sm = 65536;   // the same on every lane the engine builds for
    o.by_blocks = l.blocks_sm > 0 ? l.blocks_sm : 32;
    o.by_threads = threads > 0 ? l.threads_sm / threads : 0;
    o.by_regs = (threads > 0 && regs > 0) ? regs_sm / (threads * regs) : 0;
    o.by_smem = smem == 0 ? o.by_blocks : (int) ((uint64_t) l.smem_sm * 1024 / smem);
    int r = o.by_blocks;
    if (o.by_threads < r) r = o.by_threads;
    if (o.by_regs < r) r = o.by_regs;
    if (o.by_smem < r) r = o.by_smem;
    o.resident = r;
    return o;
}

/// A card of one lane with a VRAM size, for a capacity test.
struct SimCard {
    const strata::core::GpuLane* lane = nullptr;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
};

}  // namespace strata::test
