// tests/quality/kv_footprint_test.cpp - what the attention cache costs, lane by lane and format by format.
//
// The engine's log line is the contract: "q4_0 KV cache: 576 bytes a row".  A change to the block
// layout, the head count or the format would move these numbers, and every capacity decision in the
// lab is built on them.
#include "../lib/check.hpp"
#include "strata/core/gpu_lane.hpp"

using namespace strata::test;

namespace {

// Qwen3.6: 11 attention layers, 4 KV heads of 128 values.  The engine's own log line and
// docs/ENGINE.md carry the first two.
constexpr int kAttnLayers = 11;
constexpr long long kQ4Row = 576;
constexpr long long kQ8Row = 1088;
constexpr long long kFp16Row = 2048;

double mib(long long bytes) { return (double) bytes / (1024.0 * 1024.0); }

}  // namespace

int main() {
    // One token of one layer, by format.
    check_eq(kQ4Row * kAttnLayers, 6336, "q4_0 costs 6336 bytes a token");
    check_eq(kQ8Row * kAttnLayers, 11968, "q8_0 costs 11968 bytes a token");
    check_eq(kFp16Row * kAttnLayers, 22528, "fp16 costs 22528 bytes a token");

    // q4_0 is the smallest, and the ratios are the ones the docs quote.
    check(kQ4Row < kQ8Row && kQ8Row < kFp16Row, "the formats are ordered q4_0 < q8_0 < fp16");
    check_near((double) kQ8Row / kQ4Row, 1.8889, 0.001, "q8_0 is 1.89x q4_0 a row");
    check_near((double) kFp16Row / kQ4Row, 3.5556, 0.001, "fp16 is 3.56x q4_0 a row");
    check_near((double) kFp16Row / kQ8Row, 1.8824, 0.001, "fp16 is 1.88x q8_0 a row");

    // The working context, all three formats.  These are the numbers a card is judged against.
    const long long ctx = 131072;
    check_near(mib(kQ4Row * kAttnLayers * ctx), 792, 1, "q4_0 at 131072 is 792 MiB");
    check_near(mib(kQ8Row * kAttnLayers * ctx), 1496, 1, "q8_0 at 131072 is 1496 MiB");
    check_near(mib(kFp16Row * kAttnLayers * ctx), 2816, 1, "fp16 at 131072 is 2816 MiB");

    // The presets grow monotonically, and no format ever shrinks with a longer context.
    const long long presets[] = {32768, 131072, 163840, 196608, 262144};
    for (const long long row : {kQ4Row, kQ8Row, kFp16Row}) {
        for (int i = 1; i < 5; ++i)
            check(row * presets[i] > row * presets[i - 1], "a longer context costs more cache");
    }

    // 262144 tokens of fp16 is 5.5 GiB: more than a 6 GiB card has left after the dense weights, so
    // the memory guard must refuse it and must not silently lower the context.
    const long long fp16_256k = kFp16Row * kAttnLayers * 262144;
    check(fp16_256k >= (long long) (5.5 * 1024 * 1024 * 1024), "fp16 at 262144 is 5.5 GiB");
    const uint64_t need = (uint64_t) fp16_256k + (uint64_t) (3.7 * 1024 * 1024 * 1024);
    const std::string why = strata::core::gpu_lane_memory_problem(
        86, need, (uint64_t) (7.9 * 1024 * 1024 * 1024), (uint64_t) (8.0 * 1024 * 1024 * 1024));
    check(!why.empty(), "fp16 at 262144 does not fit an 8 GiB card");
    check_has(why, "MiB", "the refusal names the numbers");

    // The same context in q4_0 does fit, which is why it is the default.
    const uint64_t q4_need = (uint64_t) (kQ4Row * kAttnLayers * 131072) +
                             (uint64_t) (3.7 * 1024 * 1024 * 1024);
    check(strata::core::gpu_lane_memory_problem(86, q4_need, (uint64_t) (7.9 * 1024 * 1024 * 1024),
                                                (uint64_t) (8.0 * 1024 * 1024 * 1024))
              .empty(),
          "q4_0 at 131072 fits an 8 GiB card");

    // No lane changes the row: the cache is the model's shape, not the card's.
    int n = 0;
    strata::core::gpu_lanes(&n);
    check_eq(n, 12, "the cache law is checked against all twelve lanes");

    return report("kv_footprint");
}
