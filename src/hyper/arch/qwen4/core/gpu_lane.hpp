// include/hyper/core/gpu_lane.hpp - the compute lanes this engine has code for, and what each one can do.
//
// A lane is one compute capability (86 = 8.6).  The engine builds one binary per lane or a list of
// lanes, so every limit below is the LANE's own and never a neighbour's: 8.0 has 163 KiB of opt-in
// shared memory and 2048 threads an SM, 8.6 has 99 KiB and 1536.  Copying one lane's numbers onto
// another is how a kernel that launched on an A100 fails on an RTX 3060 with "invalid argument".
//
// The table is also the answer to "will this card boot at all": a lane the engine does not know, a
// card whose free VRAM cannot hold the weights and the cache, and the one unified-memory lane where
// the runtime's free figure means nothing.  See RAW/audit/gpu-hw-2026-11-30/ for the sources of every
// number here.
#pragma once

#include <cstdint>
#include <string>

namespace hyper::core {

struct GpuLane {
    int cc = 0;                    ///< 86 = compute capability 8.6
    const char* family = "";       ///< "Ampere (consumer)"
    const char* cards = "";        ///< what a user recognises on the box
    int cuda_first_major = 0, cuda_first_minor = 0;  ///< first toolkit whose nvcc lists the arch
    int cuda_last_major = 0, cuda_last_minor = 0;    ///< last toolkit that does; 0.0 = still current
    uint32_t smem_block = 0;       ///< bytes a block may opt in to (cudaDevAttrMaxSharedMemoryPerBlockOptin)
    int smem_sm = 0;               ///< KiB of shared memory an SM holds, for the occupancy a start can expect
    int threads_sm = 0;            ///< resident threads an SM holds
    int blocks_sm = 0;             ///< resident blocks an SM holds
    int regs_thread = 0;           ///< registers a thread may hold
    bool dp4a = false;             ///< __dp4a, the int8 dot product (sm_61+)
    bool mma_f16 = false;          ///< mma.sync f16 with ldmatrix (sm_75+; sm_70 has m8n8k4 only)
    bool mma_int8 = false;         ///< mma.sync.m16n8k32.s8 (sm_80+)
    bool cp_async = false;         ///< cp.async (sm_80+)
    bool bf16 = false;             ///< bf16 arithmetic (sm_80+)
    bool fp8 = false;              ///< e4m3/e5m2 mma (sm_89+)
    bool fp4 = false;              ///< block-scaled FP4 mma (sm_100a/sm_120a)
    bool half2_fast = false;       ///< half-precision arithmetic at full rate (false: 1/64 on Pascal consumer)
    bool unified = false;          ///< CPU and GPU share one memory pool; cudaMemGetInfo under-reports
    bool windows = true;           ///< a Windows driver exists for the lane
};

/// The lane for a compute capability, or nullptr when the engine has none.  sm_72 (Jetson Xavier) and
/// sm_110 (Thor) are deliberately absent: they are not cards the lab offers.
const GpuLane* gpu_lane(int cc);

/// Every lane the engine knows, lowest first, for a message that names them.
const GpuLane* gpu_lanes(int* count);

/// One line naming the lane, its cards and the toolkit window: "sm_86  Ampere (consumer)
/// RTX 30-series, A10/A40, RTX A*  CUDA 11.1 to current".  "" for an unknown lane.
std::string gpu_lane_line(int cc);

/// What a start should expect from this card, in one sentence, or "".  This is the lane's real
/// character, not a defect: a Pascal consumer card has no fast half arithmetic, a Volta card has no
/// int8 tensor cores, GB10 shares its memory with the CPU.
std::string gpu_lane_note(int cc);

/// "" when this card can hold `need_bytes` now, else one sentence with the three numbers.  On the
/// unified-memory lane (GB10) the runtime's free figure ignores reclaimable pages and a small free
/// number is normal, so the test is against 85% of total instead.
std::string gpu_lane_memory_problem(int cc, uint64_t need_bytes, uint64_t free_bytes, uint64_t total_bytes);

/// The few facts a start needs from a lane, in one struct so a caller does not pass five numbers.
struct GpuStart {
    int cc = 0;
    uint64_t need_bytes = 0;    ///< weights + attention cache + scratch
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
};

/// "" when the card can run this start, else the first thing that stops it, in one sentence.
std::string gpu_start_problem(const GpuStart& s);

/// The wording the engine uses for a lane it does not know, shared with the lab's own message.
std::string gpu_unknown_lane_text(int cc);

}  // namespace hyper::core
