// src/hyper/arch/qwen4/runtime/engine/experts/brain_slot_gate.hpp - when the brain may change a VRAM slot.
//
// Round 1 (2026-12-11, binary b23969606) refused a brain card fill for the layer on the stack and every
// layer behind it (`ask_vram`: `il <= cur_il`) and let the tick claim an arrived copy only for a layer
// ahead of it (`brain_prefetch`: `s.il <= il` skip).  Both read "ahead" as "this layer has no plan yet".
// That is false for every layer of a pass:
//
//   - `card_moe()` (moe.cpp:1818-1832) uploads the whole `d_slots_` table before the first layer runs,
//     and a mixed layer re-uploads its own row at its turn (moe.cpp:1863-1876, 2298-2311);
//   - the host `moe()` path derives its CPU miss list from `layers_[].slot` after the tick
//     (moe.cpp:997-1013), and the mixed lane's seam does the same (moe.cpp:2157).
//
// So from the first routed layer of a pass to the eval boundary, a cleared victim's slot can be one the
// card still reads, and a claimed fill can make the host's miss list and the card's zeroed `d_scale`
// disagree.  Because `layers_` has one slot table shared by every layer and every caller, the flag is
// not per layer: while a pass is open, NO layer's row is provably unread.  The one point in a pass where
// `layers_[].slot` is nobody's plan is `follow()` - the eval boundary - and `follow()` claims every
// arrived copy itself (decode.cpp:322-331).  A tick may predict, evict host tiers and ask for a
// host-pool claim; it may not change a VRAM slot.
//
// Round 3 (2026-12-11): the same law at the RAM tier.  Round 2 left apply()'s fallbacks live at every
// tick - pool_claim() reassigning a RAM slot mid-pass, brain_evict() freeing one without ever checking
// pool_tick_ - whose safety rested on join timing and pool_victim()'s trial rule, not on the boundary.
// brain_netload() now lists no move while a pass is open, so the tick changes no slot in either tier;
// the port's RAM fallbacks remain the boundary path, unreachable from a real tick.
//
// Pure: no CUDA, no engine state, no allocation, so the host lane holds it to a truth table without a
// card or a model (tests/core/qwen4_brain_fill_after_plan_test.py, section 5).
#pragma once

namespace hyper {
namespace qwen4 {

/// Whether a brain move may change `layers_[il].slot` this call.
/// tick_layer: the layer the conductor is on, as `ask_vram()`/`brain_prefetch()` receive it.  A negative
///             value is the eval boundary, where no host miss list or queued launch holds a slot row.
/// Returns false for every real tick, the tick's own layer, a layer ahead of it and a layer behind it
/// alike: round 1's `il <= cur_il` and `s.il <= il` rules are kept below this one, never in its place.
inline constexpr bool brain_slot_mutation_allowed(int tick_layer) { return tick_layer < 0; }

/// The probe's one line, printed once a process by the first refusal.  Named so a run says which gate
/// refused a fill instead of looking like a silent no-op.
inline const char* brain_slot_refusal_reason() {
    return "pass open: a plan may already hold this layer's slot";
}

}  // namespace qwen4
}  // namespace hyper
