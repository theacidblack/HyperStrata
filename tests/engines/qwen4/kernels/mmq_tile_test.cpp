// tests/engines/qwen4/kernels/mmq_tile_test.cpp
//
// The MMQ tile admission rule (kernels/mmq_tile.hpp).  A tile the card's config table names but this binary has
// no `case` for must resolve to 0, so the engine's decision points (engine.cpp:4472, 5513) take native_mmvq()
// instead of mul_mat_q_case(), whose switch aborts the process on an unknown J (mmq.cuh:1504-1556).
//
// Pure host code: no card, no CUDA context, no ggml headers.

#include "kernels/mmq/mmq_tile.hpp"

#include <cstdint>
#include <cstdio>

using namespace hyper;

namespace {

int failures = 0;

void expect(int got, int want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "mmq_tile: %s (got %d, want %d)\n", what, got, want);
    ++failures;
}

}  // namespace

int main() {
    // The case labels of mul_mat_q_case()'s switch (mmq.cuh:1504-1552), nothing else.
    for (int J = 8; J <= 128; J += 8) expect(mmq_tile_has_case(J) ? 1 : 0, 1, "case label missing");
    const int not_cases[] = {0, 4, 12, 20, 28, 36, 100, 136, -8};
    for (int J : not_cases) expect(mmq_tile_has_case(J) ? 1 : 0, 0, "non-case accepted");

    // No candidate at all: nothing this build can launch.
    expect(mmq_pick_tile(nullptr, 0, 512), 0, "empty candidate list");

    // Every candidate has no kernel for this card.
    const MmqTileCandidate none[] = {{8, 0, 0}, {16, 0, 0}, {32, 0, 0}};
    expect(mmq_pick_tile(none, 3, 512), 0, "candidates without a kernel");

    // The defect this test pins: the chosen tile has no case, so the answer is the native path, never a launch.
    const MmqTileCandidate orphan[] = {{12, 1, 0}};
    expect(mmq_pick_tile(orphan, 1, 512), 0, "a chosen tile with no case must fall back");

    // The chosen tile has the fewest tiles among the Js this switch can launch: 512 columns -> 32
    // (16 tiles) beats 16 (32) and 8 (64), as mul_mat_q_switch_J() decides upstream.
    const MmqTileCandidate normal[] = {{8, 1, 0}, {16, 1, 0}, {32, 1, 0}};
    expect(mmq_pick_tile(normal, 3, 512), 32, "fewest-tiles tile at 512 columns");

    // mul_mat_q_switch_J() takes the J with the fewest tiles: 100 columns -> 64 (2 tiles) beats 32 (4 tiles).
    const MmqTileCandidate fewest[] = {{32, 1, 0}, {64, 1, 0}};
    expect(mmq_pick_tile(fewest, 2, 100), 64, "fewest-tiles tile");

    // An unavailable candidate never wins, even when it would have fewer tiles.
    const MmqTileCandidate mixed[] = {{24, 1, 0}, {64, 1, 0}};
    expect(mmq_pick_tile(mixed, 2, 100), 64, "unavailable tile skipped");

    // One column of tokens still takes a legal tile.
    expect(mmq_pick_tile(normal, 3, 1), 8, "one-column product");

    if (failures != 0) {
        std::fprintf(stderr, "mmq_tile: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mmq_tile: an unavailable tile takes the native path\n");
    return 0;
}
