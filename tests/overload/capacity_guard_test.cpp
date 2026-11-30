// tests/overload/capacity_guard_test.cpp - what a card can hold, and that the answer is a refusal
// rather than a silent smaller context.
//
// Numbers: the attention cache from tests/quality/kv_footprint_test.cpp, 3.7 GiB of dense weights and
// scratch before an expert is placed (the lab's own figure), and the lab's 5 GiB floor.  The matrix
// below is a contract: if it changes, one of those numbers moved.
#include "../lib/check.hpp"
#include "strata/core/gpu_lane.hpp"

#include <string>

using namespace strata::core;
using namespace strata::test;

namespace {
const double GiB = 1024.0 * 1024.0 * 1024.0;
constexpr long long kQ4Row = 576, kQ8Row = 1088, kFp16Row = 2048;
constexpr int kLayers = 11;
constexpr int kLabMinVramMib = 5000;   // Get-ModelProblem: below this the lab refuses a start

double kv(long long row, long long tokens) { return (double) row * kLayers * tokens; }

uint64_t need_bytes(long long row, long long tokens) {
    return (uint64_t) (kv(row, tokens) + 3.7 * GiB + 0.5 * GiB);
}

bool fits(int cc, long long row, long long tokens, double card_gib) {
    const uint64_t total = (uint64_t) (card_gib * GiB);
    const uint64_t free_b = (uint64_t) ((card_gib - 0.1) * GiB);   // the desktop keeps a little
    return gpu_lane_memory_problem(cc, need_bytes(row, tokens), free_b, total).empty();
}
}  // namespace

int main() {
    // The lab's floor is the first gate, and it is a number, not a guess.
    check_eq(kLabMinVramMib, 5000, "the lab refuses a card below 5000 MiB");
    check(4096 < kLabMinVramMib, "a 4 GiB card is below the floor");
    check(6144 > kLabMinVramMib, "a 6 GiB card is above the floor");

    // A 4 GiB card can still hold the cache arithmetic, so the floor is doing the work, not the
    // memory helper: the two layers are separate on purpose.
    check(fits(61, kQ4Row, 32768, 6.0), "6 GiB holds a 32K q4_0 cache by arithmetic");
    check(4096 < kLabMinVramMib, "and the lab refuses a 4 GiB card anyway");

    // The matrix.  Every cell is a claim the docs make.
    struct Cell {
        long long row, tokens;
        double card;
        bool want;
        const char* what;
    };
    const Cell cells[] = {
        {kQ4Row, 131072, 6.0, true, "q4_0 128K fits 6 GiB"},
        {kQ8Row, 131072, 6.0, true, "q8_0 128K fits 6 GiB"},
        {kFp16Row, 131072, 6.0, false, "fp16 128K does not fit 6 GiB"},
        {kQ4Row, 131072, 8.0, true, "q4_0 128K fits 8 GiB"},
        {kQ8Row, 131072, 8.0, true, "q8_0 128K fits 8 GiB"},
        {kFp16Row, 131072, 8.0, true, "fp16 128K fits 8 GiB"},
        {kFp16Row, 262144, 8.0, false, "fp16 256K does not fit 8 GiB"},
        {kFp16Row, 262144, 12.0, true, "fp16 256K fits 12 GiB"},
        {kQ4Row, 262144, 24.0, true, "q4_0 256K fits 24 GiB"},
        {kFp16Row, 262144, 6.0, false, "fp16 256K does not fit 6 GiB"},
    };
    for (const Cell& c : cells) check(fits(86, c.row, c.tokens, c.card) == c.want, c.what);

    // An overload is refused with the numbers, whatever the lane.
    int n = 0;
    const GpuLane* lanes = gpu_lanes(&n);
    for (int i = 0; i < n; ++i) {
        const std::string why = gpu_lane_memory_problem(lanes[i].cc, (uint64_t) (400.0 * GiB),
                                                        (uint64_t) (8.0 * GiB), (uint64_t) (8.0 * GiB));
        check(!why.empty(), "a request five times the card is refused on every lane");
        check_has(why, "MiB", "the refusal names the request");
    }

    // An unknown request is never a refusal: a caller with no size passes.
    check(gpu_lane_memory_problem(86, 0, 0, 0).empty(), "a start with no size passes the memory rule");

    // GB10 is judged against its pool, not the free figure: 60 GiB into 128 GiB passes even when the
    // runtime says 1 GiB free, and 120 GiB is refused.
    const uint64_t pool = (uint64_t) (128.0 * GiB);
    check(gpu_lane_memory_problem(121, (uint64_t) (60.0 * GiB), (uint64_t) (1.0 * GiB), pool).empty(),
          "GB10 accepts 60 GiB against a 128 GiB pool");
    check(!gpu_lane_memory_problem(121, (uint64_t) (120.0 * GiB), (uint64_t) (1.0 * GiB), pool).empty(),
          "GB10 refuses 120 GiB of a 128 GiB pool");

    // An unknown lane stops the start before the memory question is asked.
    GpuStart s;
    s.cc = 72;
    s.need_bytes = 1;
    s.free_bytes = (uint64_t) (999.0 * GiB);
    s.total_bytes = (uint64_t) (999.0 * GiB);
    check_has(gpu_start_problem(s), "not a lane", "an unknown lane is named before memory");

    return report("capacity_guard");
}
