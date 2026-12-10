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
// A layer one expert short is the other case: on a small card it is every layer, because the cache holds a few
// dozen of a layer's 256 experts.  The mixed lane below takes it: the resident picks run on the card from the slot
// table, each miss's weight is zeroed there, and the host receives only the misses' list.  A layer with no resident
// expert, or the arm off, keeps today's path and today's fence, unchanged.
//
// The rule is a pure function with no CUDA and no engine state, so the host lane holds it to a truth table
// (tests/engines/qwen4/model/qwen4_route_card_test.cpp) without a card or a model.
#pragma once

#include <cstdint>
#include <cstring>

#include "../../tail_policy.hpp"   // runtime/tail_policy.hpp: the host path's own tail rule, called here, never copied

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

// The mixed lane.  card_route_layer() above asks for a layer whose every routed expert is resident, and on an
// 8 GB card no layer of this model ever is: the cache holds a few dozen experts of each layer's 256, so that
// gate is false for every layer and the card path - the per-layer capture and the device route with it - never
// runs.  The mixed lane asks a different question: is there at least one resident expert for the card to
// compute?  A resident pick is dispatched from the card's own slot table and summed there as before; a miss is
// left to the CPU and its weight is zeroed on the card, so the sum carries it as an exact zero in its own place.
// Nothing waits for the whole layer and no layer has to be complete.
//
// Both rules are pure functions with no CUDA and no engine state, so the host lane holds them to a truth table
// (tests/engines/qwen4/host/mixed_route_test.cpp) without a card or a model, and the tail rule at the end of this
// file is held to moe()'s own by tests/engines/qwen4/host/mixed_tail_test.cpp.

/// Whether a layer may route on the card with its misses on the CPU.  Unlike card_route_layer() it does not walk
/// the experts looking for a null slot: a null means a miss the CPU serves, not a reason to demote the layer.  It
/// needs one resident expert (else there is no card work at all), the card's slot table, and room for the picks.
/// arm: HYPER_QWEN4_MIXED_ROUTE (compiled default on); resident: how many of the layer's experts have a slot.
inline bool mixed_route_layer(bool arm, bool table, int n_expert, int rows, int used, int card_rows, int resident) {
    if (!arm || !table || n_expert <= 0) return false;
    if (rows <= 0 || used <= 0 || rows * used > card_rows) return false;
    return resident > 0 && resident < n_expert;   // every expert resident is the old, whole-layer lane
}

/// A pick the card cannot serve: its expert, the weight the router gave it, the call's token, and its place in
/// that token's picks (the router's rank, 0 the first choice).
struct MixedMiss {
    int32_t id = -1;
    float w = 0.f;
    int32_t row = 0;
    int32_t place = 0;
};

/// Three words a miss after the count: its id, its weight's bit pattern, its token.
constexpr int kMixedListPerMiss = 3;

/// The words the host receives for a layer: the count first, then a miss's id, weight and row, at the routing's
/// own order (token, then place).  The count is the first word so the host learns the list's size from the copy
/// itself, without a second sync and without reading a pick the card already served.
inline int mixed_list_words(int misses) { return 1 + kMixedListPerMiss * (misses > 0 ? misses : 0); }

/// Compacts the routed picks whose expert has no VRAM slot, in the order moe() would have collected them
/// (token, then place ascending), so the CPU's contributions keep the order they had on the host path.
/// ids, wts: rr = rows * used picks; slot: the layer's VRAM slots, null for a miss; out: at most cap entries.
/// Returns the count, which may pass cap (the caller's list is sized for the call's picks).
inline int mixed_pick_misses(const int32_t* ids, const float* wts, const uint8_t* const* slot, int rr, int used,
                             MixedMiss* out, int cap) {
    if (ids == nullptr || wts == nullptr || slot == nullptr || rr <= 0 || used <= 0) return 0;
    int n = 0;
    for (int i = 0; i < rr; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || slot[e] != nullptr) continue;   // the card has it
        if (n < cap) out[n] = {e, wts[i], i / used, i % used};
        ++n;
    }
    return n;
}

/// Writes a layer's list into the pinned words the host reads: [count][id, weight bits, row]...
inline void mixed_write_list(int32_t* words, const MixedMiss* misses, int n) {
    if (words == nullptr) return;
    words[0] = n;
    for (int i = 0; i < n; ++i) {
        int32_t bits = 0;
        std::memcpy(&bits, &misses[i].w, sizeof bits);
        words[1 + kMixedListPerMiss * i] = misses[i].id;
        words[2 + kMixedListPerMiss * i] = bits;
        words[3 + kMixedListPerMiss * i] = misses[i].row;
    }
}

// The tail rule.  `--tail-skip N`, `--tail-skip auto` and `--skip-weight W` are moe()'s own options: it applies them
// to the entries whose expert has no VRAM slot, after the resident picks have been taken for the card, so a resident
// expert is never left out - the card computes it and the skip costs nothing.  An expert is dropped only when every
// token of the call that routed it ranks it in the tail (or weighs it under the bar): one token that keeps it keeps
// it for the whole call.  The kept picks keep the router's weights unchanged; there is no renormalisation, so a row
// whose expert was dropped is short by that weight, exactly as moe() leaves it.
//
// The mixed lane must zero nothing extra on the card and must not lose a miss: a miss is already an exact zero in the
// card's sum, so the lane only has to leave a dropped pick out of the host's list.  The rule below is the one place
// this lane reads those options, and it asks runtime/tail_policy.hpp for the decision, so the two lanes cannot drift
// apart on the thresholds.  With no rule set every flag is zero: the identity plan the lane takes today.
struct MixedTailRule {
    int tail_skip = 0;            ///< --tail-skip N: drop place N and later, every token
    bool tail_skip_auto = false;  ///< --tail-skip auto: a decode call only, place 2 and later, under a small share
    float skip_weight = 0.f;      ///< --skip-weight W: in place of the places, by the weight's share
    int rows = 1;                 ///< the call's tokens: the auto rule drops in a decode call, never in a prompt read
};

/// Whether a rule is set at all.  False is tonight's plan: every pick computed, the identity of the unskipped call.
inline bool mixed_tail_armed(const MixedTailRule& r) {
    return r.tail_skip > 0 || r.tail_skip_auto || r.skip_weight > 0.f;
}

/// True when the host path leaves this expert out of the call, known to be outside VRAM.  --skip-weight decides in
/// place of the places and by the weight alone, as moe() reads it; otherwise the shared rule decides.
inline bool mixed_tail_drops(const MixedTailRule& r, int place, float share) {
    if (r.skip_weight > 0.f) return share < r.skip_weight;
    hyper::core::TailDrop d;
    d.auto_mode = r.tail_skip_auto;
    d.rows = r.rows;
    d.place = place;
    d.share = share;
    d.requested = r.tail_skip;
    return hyper::core::tail_drops(d);
}

/// The host path's tail decision for one call's whole routing, as a pure rule: one flag a pick, rr = rows * used
/// picks in moe()'s own order (token, then place), slot the layer's VRAM slots.  A pick whose expert is resident is
/// never dropped, and every other pick is dropped only when all of the call's picks of that expert are (moe()'s
/// tail_drops_all over its host entries).  Returns how many picks are left out.  moe_card() reads the kept misses
/// out of this same flag row, so the lane drops the set moe() would have dropped and computes neither less nor more.
inline int mixed_tail_plan(const int32_t* ids, const float* wts, const uint8_t* const* slot, int rr, int used,
                           const MixedTailRule& r, uint8_t* drop) {
    if (drop == nullptr || rr <= 0 || used <= 0) return 0;
    for (int i = 0; i < rr; ++i) drop[i] = 0;
    if (ids == nullptr || wts == nullptr || !mixed_tail_armed(r)) return 0;
    int dropped = 0;
    for (int i = 0; i < rr; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || (slot != nullptr && slot[e] != nullptr)) continue;   // the card has it, so it is never dropped
        bool keep = false;
        for (int j = 0; j < rr && !keep; ++j) {
            if (ids[j] != e) continue;                                      // another expert's entry for another token
            if (slot != nullptr && slot[ids[j]] != nullptr) continue;       // not a host entry of this call
            const int row = j / used;
            float all = 0.f;
            for (int k = 0; k < used; ++k) all += wts[(size_t) row * used + k];
            keep = !mixed_tail_drops(r, j % used, all > 0.f ? wts[j] / all : 1.f);
        }
        if (!keep) {
            drop[i] = 1;
            ++dropped;
        }
    }
    return dropped;
}

}  // namespace qwen4
}  // namespace hyper
