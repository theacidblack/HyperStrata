// tests/core/stage_plan_test.cpp - the expert staging path's host decisions, without a card.
//
// The staging path copies each expert into a pinned buffer and then to the card.  Three law of that path decide
// its cost, and none of them needs a driver:
//
//   1. a RAM-pool expert (gate, up and down back to back) is two host copies, its gate and up as one; the control
//      arm (STRATA_STAGE_AB=0) and a mapped expert are three;
//   2. every copy's destination lies inside the chunk's c*step + c*d_bytes bytes of the pinned buffer, and no two
//      destinations overlap;
//   3. the same bytes are asked for either way: an expert's gate, up and down, exactly once each.
//
// It also pins when a round the buffer already holds is not copied again, and how wide the fill is.
//
// The hardware half - the same plan run through real cudaMemcpyAsync calls - is tests/cuda/stage_dma_test.cu.
#include "experts/stage_plan.hpp"

#include "../lib/check.hpp"

#include <cstddef>
#include <cstdio>

namespace {
using strata::test::check;
using strata::test::check_eq;
using strata::poly::StagePiece;
using strata::poly::stage_fill_threads;
using strata::poly::stage_keeps;
using strata::poly::stage_pieces;

// The shapes the plan is exercised on: a Qwen4-sized expert (a 2,039,808-byte slot, gate and up each 1,376,256
// bytes, down 663,552) and a small synthetic one, so a stride bug cannot hide behind one set of numbers.
struct Shape {
    std::size_t step, gu_bytes, u_bytes, d_bytes, gu2;
};

constexpr Shape kQwen4{1'376'256 + 1'376'256, 1'376'256, 1'376'256, 663'552, 1'376'256 + 1'376'256};
constexpr Shape kSmall{512, 192, 192, 128, 384};

std::size_t bytes_of(const StagePiece (&p)[3], int n) {
    std::size_t sum = 0;
    for (int k = 0; k < n; ++k) sum += p[k].bytes;
    return sum;
}

// Every destination inside the chunk and no two overlapping, for every expert of a chunk.
void check_inside(const Shape& s, bool pooled, bool ab, std::size_t c) {
    const std::size_t chunk = c * s.step + c * s.d_bytes;
    bool inside = true, disjoint = true, total = true;
    for (std::size_t j = 0; j < c; ++j) {
        StagePiece p[3];
        const int n = stage_pieces(pooled, ab, j, c, s.step, s.gu2, s.gu_bytes, s.u_bytes, s.d_bytes, p);
        total = total && bytes_of(p, n) == s.gu2 + s.d_bytes;
        for (int a = 0; a < n; ++a) {
            inside = inside && p[a].bytes > 0 && p[a].dst + p[a].bytes <= chunk;
            for (int b = a + 1; b < n; ++b)
                disjoint = disjoint && (p[a].dst + p[a].bytes <= p[b].dst || p[b].dst + p[b].bytes <= p[a].dst);
        }
    }
    check(inside, "every copy lands inside the chunk's bytes");
    check(disjoint, "no two copies of one expert overlap");
    check(total, "one expert's copies move its gate, up and down exactly once");
}

}  // namespace

int main() {
    std::printf("stage_plan_test\n");

    // 1. How many host copies one expert takes.
    {
        const Shape& s = kQwen4;
        StagePiece p[3];
        const int pooled = stage_pieces(true, true, 3, 38, s.step, s.gu2, s.gu_bytes, s.u_bytes, s.d_bytes, p);
        check_eq(pooled, 2, "a pooled expert is two copies with the change on");
        check_eq((long long) p[0].bytes, (long long) s.gu2, "the pooled gate|up copy is gate+up long");
        check_eq((long long) p[1].bytes, (long long) s.d_bytes, "the pooled down copy is down long");
        check_eq((long long) p[0].dst, 3 * (long long) s.step, "the pooled gate|up copy lands at the expert's row");
        check_eq((long long) p[1].dst, 38 * (long long) s.step + 3 * (long long) s.d_bytes,
                 "the pooled down copy lands after every gate|up row");
        check_eq((long long) p[1].src, (long long) s.gu2, "the pooled down copy reads after gate|up in the slot");

        const int control = stage_pieces(true, false, 3, 38, s.step, s.gu2, s.gu_bytes, s.u_bytes, s.d_bytes, p);
        check_eq(control, 3, "the control arm keeps three copies for a pooled expert");
        check_eq((long long) p[0].src, 0, "the control gate copy reads the slot at 0");
        check_eq((long long) p[1].src, (long long) s.gu_bytes, "the control up copy reads after the gate");
        check_eq((long long) p[2].src, (long long) s.gu2, "the control down copy reads after gate and up");

        const int mapped = stage_pieces(false, true, 3, 38, s.step, s.gu2, s.gu_bytes, s.u_bytes, s.d_bytes, p);
        check_eq(mapped, 3, "a mapped expert stays three copies");
        check_eq(p[0].from, 0, "the mapped gate copy reads the gate tensor");
        check_eq(p[1].from, 1, "the mapped up copy reads the up tensor");
        check_eq(p[2].from, 2, "the mapped down copy reads the down tensor");
        check_eq((long long) p[1].dst, 3 * (long long) s.step + (long long) s.gu_bytes,
                 "the mapped up copy lands right after the gate in the row");
    }

    // 2. Nothing leaves the chunk, and nothing overlaps.
    for (const Shape& s : {kQwen4, kSmall})
        for (const bool pooled : {true, false})
            for (const bool ab : {true, false}) {
                check_inside(s, pooled, ab, 1);
                check_inside(s, pooled, ab, 7);
                check_inside(s, pooled, ab, 38);
            }

    // 3. The fill's width: never below four, never above eight, and the engine's own count inside that.
    check_eq(stage_fill_threads(1), 4, "one engine thread still fills with four");
    check_eq(stage_fill_threads(4), 4, "four engine threads is four fillers");
    check_eq(stage_fill_threads(6), 6, "six engine threads is six fillers");
    check_eq(stage_fill_threads(8), 8, "eight engine threads is eight fillers");
    check_eq(stage_fill_threads(11), 8, "eleven engine threads is capped at eight");

    // 4. When the round already in the buffer is this call's, so it is not copied again.
    check(!stage_keeps(false, 5, 5, true, false, 1.0, 100.0), "a call that does not copy ahead keeps nothing");
    check(!stage_keeps(true, 5, 6, true, false, 1.0, 100.0), "another layer's set is not kept");
    check(stage_keeps(true, 5, 5, true, false, 99.0, 1.0), "the same set is kept whatever the router did");
    check(stage_keeps(true, 5, 5, false, false, 1.0, 100.0), "a router inside half the copy's time keeps it");
    check(!stage_keeps(true, 5, 5, false, false, 60.0, 100.0), "a router slower than half the copy's time does not");
    check(stage_keeps(true, 5, 5, false, true, 60.0, 100.0), "a frozen answer keeps what the first token saw");

    return strata::test::report("stage_plan_test");
}
