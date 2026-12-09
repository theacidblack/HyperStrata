// src/hyper/arch/qwen4/runtime/engine/experts/card_route.hpp - the gate that keeps one decode layer's routing on
// the card.
//
// The host needs the router's 256 scores only to learn which 8 experts a token chose.  It needs them because it has
// to decide, per expert, whether the bytes are in VRAM (run it there), in the pool, or in the file (run it on the
// CPU): moe() cannot be written without the ids.  A layer whose every routed expert already has a VRAM slot is the
// one case where that decision has a single answer for every possible routing, so the ids are not needed on the
// host at all: the card routes the layer, ranks it and reads each pick out of its own slot table (moe_card()),
// and the copy to the host and the fence that waits for it are not taken.
//
// A layer one expert short is the other case: that expert may be chosen, so the host must see the ids, and the
// layer keeps today's path and today's fence, unchanged.
//
// The rule is a pure function with no CUDA and no engine state, so the host lane holds it to a truth table
// (tests/engines/qwen4/model/qwen4_route_card_test.cpp) without a card or a model.
#pragma once

#include <cstdint>

namespace hyper {
namespace qwen4 {

/// Whether a layer may route on the card this call, given the arm and the layer's residency.
/// arm:       HYPER_QWEN4_CARD_ROUTE=1 (default off).
/// n_expert:  the layer's routed experts; slot: their VRAM slots, a null where one has none.
/// rows, used: the call's tokens and the experts a token routes to; card_rows: the rows the card's sum buffer holds.
/// table:     the layer's slot table is on the card (Engine::d_slots_).
inline bool card_route_layer(bool arm, int n_expert, const uint8_t* const* slot, int rows, int used, int card_rows,
                             bool table) {
    if (!arm || !table || n_expert <= 0 || slot == nullptr) return false;
    if (rows <= 0 || used <= 0 || rows * used > card_rows) return false;
    for (int e = 0; e < n_expert; ++e)
        if (slot[e] == nullptr) return false;
    return true;
}

}  // namespace qwen4
}  // namespace hyper
