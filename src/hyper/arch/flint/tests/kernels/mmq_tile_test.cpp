// src/hyper/arch/flint/tests/kernels/mmq_tile_test.cpp
// The MMQ tile test without a card.  Mmq::tile_J is the J_best loop of llama.cpp's mul_mat_q_switch_J (mmq.cuh,
// pinned 3cf03257f219) with the card's facts passed in, so 0 means mul_mat_q_case would reach GGML_ABORT.  mul()
// asks it again at the call site and throws Mmq::NoTile instead; test the answer, not the abort.
//
// Host only: no model, no card, no CUDA call.  Exit 0 prints "mmq_tile_test: PASS".
#include "../../kernels/mmq.hpp"

#include <cstdio>

namespace {

int g_fails = 0;

void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "mmq_tile_test: %s\n", what);
        ++g_fails;
    }
}

}  // namespace

int main() {
    using hyper::Mmq;
    constexpr int kQ8_0 = 8;          // ggml type id
    constexpr int kQ4_0 = 2;
    constexpr int kPtq1_0 = 143;      // the fork-only codec in two published Flint files (TODO.md W11)
    constexpr size_t kLane86Smem = 99 * 1024;   // sm_86's shared memory a block
    constexpr size_t kNoSmem = 0;

    // No shared memory: every J is rejected, the loop leaves J_best 0, mul_mat_q_case would abort.
    need(Mmq::tile_J(kQ8_0, 128, 256, 86, kNoSmem) == 0, "a card with no shared memory has a tile");
    need(Mmq::tile_J(kQ4_0, 256, 2048, 86, kNoSmem) == 0, "Q4_0 has a tile on a card with no shared memory");

    // The owner rig's lane, and a same-major newer minor (a lower-minor image runs there): a tile exists.
    need(Mmq::tile_J(kQ8_0, 128, 256, 86, kLane86Smem) > 0, "Q8_0 has no tile on lane 86");
    need(Mmq::tile_J(kQ8_0, 256, 2048, 86, kLane86Smem) > 0, "Q8_0 has no tile at 2048 values on lane 86");
    need(Mmq::tile_J(kQ8_0, 128, 256, 89, kLane86Smem) > 0, "Q8_0 has no tile on a same-major newer card");

    // Rows not a multiple of 128 take the fallback tiles; they must still answer, not crash.
    need(Mmq::tile_J(kQ8_0, 127, 256, 86, kLane86Smem) >= 0, "a ragged Q8_0 row crashed the tile test");

    // A row that does not end on the type's block boundary is never tiled.
    need(Mmq::tile_J(kQ8_0, 128, 100, 86, kLane86Smem) == 0, "a Q8_0 row of 100 values has a tile");

    // A type id above ggml's enum (PTQ1_0) is refused by id, before any table lookup.
    need(Mmq::tile_J(kPtq1_0, 128, 256, 86, kLane86Smem) == 0, "type 143 was looked up as a tile");
    need(Mmq::tile_J(15, 128, 256, 86, kLane86Smem) == 0, "Q8_K (15) is not built but was given a tile");

    if (g_fails != 0) {
        std::fprintf(stderr, "mmq_tile_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("mmq_tile_test: PASS\n");
    return 0;
}
