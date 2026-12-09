// src/hyper/arch/qwen4/experts/stage_plan.hpp - the expert staging path's host decisions, apart from its DMA.
//
// The staging path fills two pinned buffers in turn and copies each to the card while the other one fills, so the
// bytes move once off the CPU and once over the bus.  What decides the cost is not on the card: how many host
// copies one expert takes, how wide the fill is, and whether a round the buffer already holds is this call's.
// Engine::stage() and Engine::moe_rows() call the rules here; tests/core/stage_plan_test.cpp pins them without a
// card, and tests/cuda/stage_dma_test.cu runs the same plan through real copies on one.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>

namespace hyper {

/// HYPER_STAGE_AB=0: the staging path's control arm.  On (the default) a RAM-pool expert is two host copies, its
/// gate and up back to back in the pool and its down next; off, it is three, as before.  Read once, in load().
inline bool stage_ab_enabled() {
    const char* v = std::getenv("HYPER_STAGE_AB");
    return v == nullptr || std::atoi(v) != 0;
}

/// One host copy into the pinned staging buffer: an offset into that buffer, an offset into the source, a length,
/// and which source it reads (0 gate, 1 up, 2 down).
struct StagePiece {
    std::size_t dst;
    std::size_t src;
    std::size_t bytes;
    int from;
};

/// The host copies of the j-th expert of a chunk of `c` experts into the pinned buffer.
///   A RAM-pool expert keeps gate, up and down back to back, so with `ab` its gate and up are one larger copy
///   and its down another; without it, three, as the path did before.
///   A mapped expert's gate, up and down are three tensors in the file, so three copies whatever `ab` is.
/// A chunk's down rows come after all of its gate and up rows, so every destination lies inside the chunk's
/// c*step + c*d_bytes bytes of the buffer.  Returns the number of pieces written to `out`.
inline int stage_pieces(bool pooled, bool ab, std::size_t j, std::size_t c, std::size_t step, std::size_t gu2,
                        std::size_t gu_bytes, std::size_t u_bytes, std::size_t d_bytes, StagePiece (&out)[3]) {
    if (pooled && ab) {
        out[0] = {j * step, 0, gu2, 0};                      // gate and up, back to back in the pool slot
        out[1] = {c * step + j * d_bytes, gu2, d_bytes, 2};  // down
        return 2;
    }
    out[0] = {j * step, 0, gu_bytes, 0};
    out[1] = {j * step + gu_bytes, pooled ? gu_bytes : 0, u_bytes, 1};
    out[2] = {c * step + j * d_bytes, pooled ? gu2 : 0, d_bytes, 2};
    return 3;
}

/// The threads one chunk's fill gets.  The fill is a host copy and it is memory-bound: four threads copied well
/// under this host's measured 12.9 GB/s eight-thread copy rate.  Capped at 8 so a prompt read's fill never spends
/// more threads than the bus can use, and never takes threads the router needs beside it.
inline int stage_fill_threads(int engine_threads) { return std::clamp(engine_threads, 4, 8); }

/// Whether the set the buffer already holds is this call's, so its round is not copied again: the same layer, and
/// either the same experts the copy ahead planned (the set is this call's by construction), or a router so slow
/// that the copy ahead could not have been for this call.  A frozen answer keeps what the first token saw.
inline bool stage_keeps(bool ahead, int held_il, int il, bool same_set, bool freeze, double route_ms,
                        double ahead_ms) {
    return ahead && held_il == il && (same_set || (freeze ? true : 2 * route_ms < ahead_ms));
}

/// How many layers ahead a read may stage: one for each free staging slice beyond the buffer the layer under
/// way holds.  A card that found no second slice keeps 0, and the read stages as it always did.  The lookahead
/// never asks for more slices than `want`; the read's own slice budget is the ceiling.
inline int stage_lookahead_depth(int slices, int want) {
    if (slices < 2 || want < 1) return 0;
    return want <= slices - 1 ? want : slices - 1;
}

/// The wait a staging round owes before it refills a pinned buffer, from the query of that buffer's last upload.
/// A copy that has already left the buffer is no wait at all: the round then blocks on nothing, and the blocking
/// call it skips is a driver round trip the engine thread pays once a round otherwise.  `query` is the event
/// query's answer, 0 for success.
enum class StageWait { kNone, kBlock };
inline StageWait stage_round_wait(int query) { return query == 0 ? StageWait::kNone : StageWait::kBlock; }

/// One step of the read's lookahead: the layer the step runs, the layer whose copy it queues (`next`), the
/// slice that copy uses (`slot`), and the last step whose read of that slice must have recorded its free event
/// before the copy starts (`wait_step`; -1 when the slice has never been used, so there is nothing to wait on).
/// Slots cycle `next % slots`, so a slice is reused only after the step that read it `slots` steps back.
struct StageLookaheadStep {
    int layer, next, slot, wait_step;
};

inline StageLookaheadStep stage_lookahead_step(int step, int layers, int slots) {
    StageLookaheadStep s{step, -1, -1, -1};
    if (step < 0 || slots < 2 || step + 1 >= layers) return s;
    s.next = step + 1;
    s.slot = s.next % slots;
    s.wait_step = s.next - slots >= 0 ? s.next - slots : -1;
    return s;
}

}  // namespace hyper
