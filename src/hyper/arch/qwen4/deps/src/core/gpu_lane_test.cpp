// src/core/gpu_lane_test.cpp - the lane table's own laws.  No GPU, no CUDA: the table is data.
#include "strata/core/gpu_lane.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void expect(bool got, bool want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "gpu_lane_test: FAIL %s\n", what);
    ++failures;
}

const strata::core::GpuLane* lane(int cc) { return strata::core::gpu_lane(cc); }

}  // namespace

int main() {
    using namespace strata::core;

    // Every offered lane exists, and the two the project dropped do not.
    const int lanes[] = {60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120, 121};
    for (const int cc : lanes) expect(lane(cc) != nullptr, true, "a lane is present");
    for (const int cc : {50, 52, 62, 72, 87, 88, 110, 130})
        expect(lane(cc) == nullptr, true, "a lane that is not offered is absent");

    // No lane may claim a limit its neighbour has: the four families differ.
    expect(lane(80)->threads_sm == 2048, true, "8.0 holds 2048 threads");
    expect(lane(86)->threads_sm == 1536, true, "8.6 holds 1536 threads");
    expect(lane(80)->smem_block > lane(86)->smem_block, true, "8.0 has more shared memory than 8.6");
    expect(lane(75)->smem_block == 65536, true, "Turing opts in to 64 KiB");
    expect(lane(90)->smem_block == 232448, true, "Hopper opts in to 227 KiB");
    expect(lane(120)->smem_block == 101376, true, "12.0 opts in to 99 KiB, not Hopper's 227");
    for (const int cc : lanes) {
        expect(lane(cc)->smem_block >= 48u * 1024u, true, "a lane keeps the 48 KiB static floor");
        expect(lane(cc)->regs_thread == 255, true, "every lane allows 255 registers a thread");
        expect(lane(cc)->threads_sm >= 1024, true, "every lane holds at least one 1024-thread block");
    }

    // Instructions arrive in this order and never go backwards.
    expect(lane(60)->dp4a, false, "GP100 has no DP4A");
    expect(lane(61)->dp4a, true, "GP10x has DP4A");
    expect(lane(70)->mma_f16, false, "Volta has m8n8k4 only, not the ldmatrix tier");
    expect(lane(75)->mma_f16, true, "Turing has the tensor step");
    expect(lane(75)->mma_int8, false, "Turing has no m16n8k32 int8");
    expect(lane(80)->mma_int8 && lane(80)->cp_async && lane(80)->bf16, true, "8.0 has int8 mma, cp.async and bf16");
    expect(lane(86)->mma_int8 && lane(86)->cp_async, true, "8.6 has the same three");
    expect(lane(86)->fp8, false, "fp8 starts at 8.9");
    expect(lane(89)->fp8, true, "8.9 has fp8");
    expect(lane(90)->fp8, true, "9.0 has fp8");
    for (const int cc : {60, 61, 70, 75, 80, 86, 89, 90})
        expect(lane(cc)->fp4, false, "no FP4 before Blackwell");
    for (const int cc : {100, 103, 120, 121}) expect(lane(cc)->fp4, true, "Blackwell has FP4");

    // Half arithmetic is fast on GP100 and Volta, and 1/64 on Pascal consumer and Turing consumer.
    expect(lane(60)->half2_fast, true, "GP100 runs half2 at full rate");
    expect(lane(61)->half2_fast, false, "GP104 runs half2 at 1/64");

    // The toolkit window: CUDA 13 dropped everything below 7.5.
    for (const int cc : {60, 61, 70}) {
        expect(lane(cc)->cuda_last_major == 12 && lane(cc)->cuda_last_minor == 9, true, "CUDA 12.9 is the last below 7.5");
    }
    for (const int cc : {75, 80, 86, 89, 90, 100, 103, 120, 121}) {
        expect(lane(cc)->cuda_last_major == 0, true, "the lane is still current");
    }
    expect(lane(120)->cuda_first_major >= 12, true, "RTX 50 needs CUDA 12.8+");
    expect(lane(121)->cuda_first_major >= 12, true, "GB10 needs CUDA 12.9+");

    // GB10 is the one unified-memory lane and the one with no Windows driver.
    expect(lane(121)->unified, true, "GB10 shares memory with the CPU");
    expect(lane(121)->windows, false, "GB10 has no Windows lane");
    for (const int cc : {60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120})
        expect(lane(cc)->unified, false, "only GB10 is unified");

    // Lines and notes.
    expect(gpu_lane_line(86).find("sm_86") != std::string::npos, true, "the line names the lane");
    expect(gpu_lane_line(86).find("CUDA") != std::string::npos, true, "the line names the toolkit");
    expect(gpu_lane_line(72).empty(), true, "an unknown lane has no line");
    expect(!gpu_lane_note(86).empty(), true, "a lane has a note");
    expect(gpu_lane_note(72).empty(), true, "an unknown lane has no note");

    // An unknown card names every lane it could have been.
    const std::string unknown = gpu_unknown_lane_text(72);
    for (const int cc : lanes)
        expect(unknown.find("sm_" + std::to_string(cc)) != std::string::npos, true, "the refusal lists the lanes");

    // Memory: the ordinary lanes compare against free VRAM.
    const uint64_t GiB = 1ull << 30;
    expect(gpu_lane_memory_problem(86, 8 * GiB, 10 * GiB, 12 * GiB).empty(), true, "a request inside free VRAM passes");
    const std::string short_ = gpu_lane_memory_problem(86, 9 * GiB, 4 * GiB, 12 * GiB);
    expect(!short_.empty(), true, "a request over free VRAM is refused");
    expect(short_.find("MiB") != std::string::npos, true, "the refusal names the numbers");
    expect(gpu_lane_memory_problem(86, 0, 0, 0).empty(), true, "an unknown request passes");

    // GB10: free VRAM is not the budget; 85% of the pool is.
    expect(gpu_lane_memory_problem(121, 60 * GiB, 1 * GiB, 128 * GiB).empty(), true, "GB10 ignores a small free figure");
    expect(!gpu_lane_memory_problem(121, 120 * GiB, 1 * GiB, 128 * GiB).empty(), true, "GB10 refuses over its pool");

    // The start wrapper: an unknown lane stops first, then memory.
    GpuStart s;
    s.cc = 72;
    expect(gpu_start_problem(s).find("not a lane") != std::string::npos, true, "an unknown lane stops the start");
    s.cc = 86;
    s.need_bytes = 9 * GiB;
    s.free_bytes = 4 * GiB;
    s.total_bytes = 12 * GiB;
    expect(gpu_start_problem(s).find("VRAM") != std::string::npos, true, "memory stops a known lane");

    if (failures == 0) {
        std::printf("gpu lane ok: %d laws\n", 48);
        return 0;
    }
    std::fprintf(stderr, "gpu lane failed: %d laws\n", failures);
    return 1;
}
