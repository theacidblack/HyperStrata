// tests/gpu/lane_occupancy_test.cpp - how many blocks each lane really holds.
//
// The failure this prevents is silent: a kernel tuned on an A100 (2048 threads, 163 KiB) either
// launches with one block an SM on an RTX 3060 (1536 threads, 99 KiB) or fails at launch with
// "invalid argument".  The arithmetic below is the driver's own, applied to the lane table.
#include "strata/core/gpu_lane.hpp"
#include "../lib/check.hpp"
#include "../lib/lane_sim.hpp"

using namespace strata::core;
using namespace strata::test;

int main() {
    int n = 0;
    const GpuLane* lanes = gpu_lanes(&n);
    check_eq(n, 12, "twelve lanes are offered");

    for (int i = 0; i < n; ++i) {
        const GpuLane& l = lanes[i];
        char what[160];

        // A block may never opt in to more than its SM holds, and the SM always holds at least one
        // block's worth.  (The 1 KiB the driver reserves is already inside smem_block.)
        snprintf(what, sizeof what, "lane %d: opt-in smem fits the SM", l.cc);
        check(l.smem_block <= (uint64_t) l.smem_sm * 1024, what);

        snprintf(what, sizeof what, "lane %d: static 48 KiB fits the SM", l.cc);
        check(l.smem_sm * 1024 >= 48 * 1024, what);

        // A small block at a sane register count always keeps at least two resident.
        const Occupancy small = occupancy(l, 128, 64, 32 * 1024);
        snprintf(what, sizeof what, "lane %d: 128 threads at 64 regs keep 2 blocks", l.cc);
        check(small.resident >= 2, what);

        // 1024 threads at 255 registers cannot exist on any lane: 1024 * 255 > 65536.
        const Occupancy huge_regs = occupancy(l, 1024, 255, 0);
        snprintf(what, sizeof what, "lane %d: 1024 threads at 255 regs hold no block", l.cc);
        check_eq(huge_regs.resident, 0, what);

        // The block ceiling is never larger than the lane's resident-block limit.
        snprintf(what, sizeof what, "lane %d: resident never exceeds blocks/SM", l.cc);
        check(small.resident <= (l.blocks_sm > 0 ? l.blocks_sm : 32), what);

        // A block that asks for the whole opt-in ceiling gets exactly one block an SM.
        const Occupancy whole = occupancy(l, 256, 64, l.smem_block);
        snprintf(what, sizeof what, "lane %d: the whole opt-in smem is one block", l.cc);
        check(whole.resident <= 1, what);
    }

    // The four families differ in exactly the ways the research found.  32 registers is the deepest a
    // 1024-thread block can be and still share an SM with another: 1024 * 64 already fills the file.
    check_eq(occupancy(*gpu_lane(80), 1024, 32, 0).resident, 2, "8.0 holds two 1024-thread blocks at 32 regs");
    check_eq(occupancy(*gpu_lane(86), 1024, 32, 0).resident, 1, "8.6 holds one 1024-thread block at 32 regs");
    check_eq(occupancy(*gpu_lane(89), 1024, 32, 0).resident, 1, "8.9 holds one 1024-thread block at 32 regs");
    check_eq(occupancy(*gpu_lane(120), 1024, 32, 0).resident, 1, "12.0 holds one 1024-thread block at 32 regs");
    check_eq(occupancy(*gpu_lane(121), 1024, 32, 0).resident, 1, "12.1 holds one 1024-thread block at 32 regs");
    check_eq(occupancy(*gpu_lane(75), 1024, 32, 0).resident, 1, "7.5 holds one 1024-thread block at 32 regs");
    check_eq(occupancy(*gpu_lane(60), 1024, 32, 0).resident, 2, "6.0 holds two 1024-thread blocks at 32 regs");
    // At 64 registers the file itself allows one block of 1024 threads on every lane.
    for (int i = 0; i < n; ++i)
        check_eq(occupancy(lanes[i], 1024, 64, 0).resident, 1, "1024 threads at 64 regs is one block anywhere");

    // The 99 KiB ceiling on 8.6 is one block, and Hopper's 227 KiB is also one block, but Hopper
    // keeps four 48 KiB blocks where 8.6 keeps two.
    check_eq(occupancy(*gpu_lane(86), 256, 64, 48 * 1024).resident, 2, "8.6 keeps two 48 KiB blocks");
    check_eq(occupancy(*gpu_lane(90), 256, 64, 48 * 1024).resident, 4, "9.0 keeps four 48 KiB blocks");
    check_eq(occupancy(*gpu_lane(80), 256, 64, 48 * 1024).resident, 3, "8.0 keeps three 48 KiB blocks");

    // Register pressure is the first thing that costs a block, on every lane.
    for (int i = 0; i < n; ++i) {
        const GpuLane& l = lanes[i];
        const int at64 = occupancy(l, 256, 64, 0).by_regs;
        const int at128 = occupancy(l, 256, 128, 0).by_regs;
        char what[160];
        snprintf(what, sizeof what, "lane %d: 128 regs halves the register blocks", l.cc);
        check(at128 * 2 <= at64 + 1, what);
    }

    // The lane table's shared-memory ceiling is the one the driver reports, not a neighbour's.
    check_eq((long long) gpu_lane(80)->smem_block, 166912, "8.0 opt-in is 163 KiB");
    check_eq((long long) gpu_lane(86)->smem_block, 101376, "8.6 opt-in is 99 KiB");
    check_eq((long long) gpu_lane(89)->smem_block, 101376, "8.9 opt-in is 99 KiB");
    check_eq((long long) gpu_lane(120)->smem_block, 101376, "12.0 opt-in is 99 KiB");
    check_eq((long long) gpu_lane(121)->smem_block, 102400, "12.1 opt-in is 100 KiB");
    check_eq((long long) gpu_lane(90)->smem_block, 232448, "9.0 opt-in is 227 KiB");
    check_eq((long long) gpu_lane(100)->smem_block, 232448, "10.0 opt-in is 227 KiB");
    check_eq((long long) gpu_lane(75)->smem_block, 65536, "7.5 opt-in is 64 KiB");
    check_eq((long long) gpu_lane(70)->smem_block, 98304, "7.0 opt-in is 96 KiB");
    check_eq((long long) gpu_lane(60)->smem_block, 49152, "6.0 has no opt-in above 48 KiB");

    return report("lane_occupancy");
}
