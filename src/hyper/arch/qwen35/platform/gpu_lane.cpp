// src/hyper/arch/qwen35/platform/gpu_lane.cpp - the lane table.  Sources for every number: RAW/audit/gpu-hw-2026-11-30/.
#include "core/gpu_lane.hpp"

#include <cstdio>
#include <string>

namespace hyper::core {
namespace {

// One row per compute capability.  `smem_block` is the opt-in per-block figure the driver reports,
// not the 48 KiB static ceiling (which is the same on every lane and is a compiler limit).
//
// Left to right: cc, family, cards, first toolkit, last toolkit (0.0 = current), smem_block,
// threads_sm, blocks_sm, regs_thread, dp4a, mma_f16, mma_int8, cp_async, bf16, fp8, fp4,
// half2_fast, unified, windows.
constexpr GpuLane kLanes[] = {
    {60, "Pascal (GP100)", "Tesla P100, Quadro GP100", 8, 0, 12, 9, 49152, 64, 2048, 32, 255,
     false, false, false, false, false, false, false, true, false, true},
    {61, "Pascal (GP10x)", "GTX 10-series, Titan Xp, P40/P4/P6, Quadro P*", 8, 0, 12, 9, 49152, 64, 2048, 32, 255,
     true, false, false, false, false, false, false, false, false, true},
    {70, "Volta", "V100, Titan V, Quadro GV100", 9, 0, 12, 9, 98304, 96, 2048, 32, 255,
     true, false, false, false, false, false, false, true, false, true},
    {75, "Turing", "RTX 20-series, GTX 16-series, T4, Quadro RTX", 10, 0, 0, 0, 65536, 64, 1024, 16, 255,
     true, true, false, false, false, false, false, true, false, true},
    {80, "Ampere (data centre)", "A100, A30, A800", 11, 0, 0, 0, 166912, 164, 2048, 32, 255,
     true, true, true, true, true, false, false, true, false, true},
    {86, "Ampere (consumer)", "RTX 30-series, A10/A40, RTX A*, RTX 2050", 11, 1, 0, 0, 101376, 100, 1536, 16, 255,
     true, true, true, true, true, false, false, true, false, true},
    {89, "Ada Lovelace", "RTX 40-series, L4/L40, RTX 4000-6000 Ada", 11, 8, 0, 0, 101376, 100, 1536, 24, 255,
     true, true, true, true, true, true, false, true, false, true},
    {90, "Hopper", "H100, H200, GH200", 11, 8, 0, 0, 232448, 228, 2048, 32, 255,
     true, true, true, true, true, true, false, true, false, true},
    {100, "Blackwell (data centre)", "B100, B200, GB200", 12, 8, 0, 0, 232448, 228, 2048, 32, 255,
     true, true, true, true, true, true, true, true, false, true},
    {103, "Blackwell Ultra", "B300, GB300", 12, 9, 0, 0, 232448, 228, 2048, 32, 255,
     true, true, true, true, true, true, true, true, false, true},
    {120, "Blackwell (consumer)", "RTX 50-series, RTX PRO Blackwell", 12, 8, 0, 0, 101376, 100, 1536, 24, 255,
     true, true, true, true, true, true, true, true, false, true},
    {121, "Grace-Blackwell (GB10)", "DGX Spark, GB10", 12, 9, 0, 0, 102400, 128, 1536, 0, 255,
     true, true, true, true, true, true, true, true, true, false},
};

std::string toolkit_window(const GpuLane& l) {
    std::string s = "CUDA " + std::to_string(l.cuda_first_major) + "." + std::to_string(l.cuda_first_minor);
    if (l.cuda_last_major == 0) return s + " to current";
    return s + " to " + std::to_string(l.cuda_last_major) + "." + std::to_string(l.cuda_last_minor) +
           " (CUDA 13 dropped it)";
}

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

}  // namespace

const GpuLane* gpu_lane(int cc) {
    for (const GpuLane& l : kLanes)
        if (l.cc == cc) return &l;
    return nullptr;
}

const GpuLane* gpu_lanes(int* count) {
    if (count) *count = (int) (sizeof(kLanes) / sizeof(kLanes[0]));
    return kLanes;
}

std::string gpu_lane_line(int cc) {
    const GpuLane* l = gpu_lane(cc);
    if (!l) return {};
    return "sm_" + std::to_string(cc) + "  " + l->family + "  " + l->cards + "  " + toolkit_window(*l);
}

std::string gpu_lane_note(int cc) {
    switch (cc) {
        case 60:
            return "GP100 has no DP4A and no mma.sync: attention and the int8 cache run the portable "
                   "fallback, and half arithmetic is the only fast unit here.";
        case 61:
            return "this lane has no tensor cores, and half arithmetic runs at 1/64 of fp32, so q8_0 "
                   "(DP4A) is the faster cache here, not q4_0.";
        case 70:
            return "Volta has mma.sync m8n8k4 only, no ldmatrix and no cp.async: attention runs the same "
                   "fallback as Pascal, with DP4A for the int8 cache.";
        case 75:
            return "Turing has m16n8k8 tensor steps and ldmatrix, but no cp.async and no int8 mma, so the "
                   "q8_0 cache takes the DP4A tier.";
        case 80:
            return "8.0 holds 2048 threads an SM and 163 KiB of opt-in shared memory; 8.6's 1536 and "
                   "99 KiB do not apply here.";
        case 86:
            return "8.6 holds 1536 threads an SM, so a 1024-thread block is one block an SM, and shared "
                   "memory tops out at 99 KiB.";
        case 89:
            return "8.9 holds 1536 threads an SM; GeForce Ada runs FP32-accumulate tensor math at half "
                   "rate and professional Ada does not.";
        case 90:
            return "Hopper offers 227 KiB of opt-in shared memory, but the engine uses mma.sync rather than "
                   "wgmma, so a large prompt is slower than this card can be.";
        case 100:
            return "a plain sm_100 build has no tcgen05; mma.sync is native here, so nothing is emulated. "
                   "FP4 weights need the a/f target.";
        case 103:
            return "10.3 runs the int8 tensor path at a fraction of 10.0's rate: the q8_0 cache and MMQ "
                   "are correct here, but they are not the fast arm.";
        case 120:
            return "12.0 holds 1536 threads an SM and 99 KiB of shared memory; the 227 KiB figure in older "
                   "documents is a copy of Hopper's and does not apply.";
        case 121:
            return "GB10 shares one memory pool with the CPU: the runtime's free figure under-reports, and "
                   "an overcommit freezes the machine instead of returning an error.";
        default:
            return {};
    }
}

std::string gpu_unknown_lane_text(int cc) {
    std::string text = "sm_" + std::to_string(cc) + " is not a lane this engine builds for; the lanes are ";
    int n = 0;
    const GpuLane* lanes = gpu_lanes(&n);
    for (int i = 0; i < n; ++i) {
        if (i) text += ", ";
        text += "sm_" + std::to_string(lanes[i].cc);
    }
    return text + ". Rebuild with -DCMAKE_CUDA_ARCHITECTURES=<lane> for this card.";
}

std::string gpu_lane_memory_problem(int cc, uint64_t need_bytes, uint64_t free_bytes, uint64_t total_bytes) {
    const GpuLane* l = gpu_lane(cc);
    if (need_bytes == 0 || total_bytes == 0) return {};
    // GB10: cudaMemGetInfo ignores reclaimable pages, so a small free figure is normal and the
    // budget is the pool itself.  85% leaves the driver and the CPU's side of the same memory room.
    if (l && l->unified) {
        const uint64_t budget = total_bytes / 100 * 85;
        if (need_bytes <= budget) return {};
        return "this start needs " + mib(need_bytes) + " and GB10's shared pool is " + mib(total_bytes) +
               ", of which the engine keeps 85% (" + mib(budget) + "); lower --ram-experts-mib or use a shorter context";
    }
    if (free_bytes == 0) return {};
    if (need_bytes <= free_bytes) return {};
    return "this start needs " + mib(need_bytes) + " of VRAM and the card has " + mib(free_bytes) +
           " free of " + mib(total_bytes) + "; close another program, or lower --ram-experts-mib";
}

std::string gpu_start_problem(const GpuStart& s) {
    if (!gpu_lane(s.cc)) return gpu_unknown_lane_text(s.cc);
    return gpu_lane_memory_problem(s.cc, s.need_bytes, s.free_bytes, s.total_bytes);
}

}  // namespace hyper::core
