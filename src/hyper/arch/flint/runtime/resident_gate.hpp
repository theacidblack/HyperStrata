// src/hyper/arch/flint/runtime/resident_gate.hpp
//
// A card that holds every expert needs none of the cache's per-token work: no slot can be given away and no
// expert can be on its way in.  These two predicates are that whole decision, kept out of engine.cpp so a host
// test pins it with no card, no CUDA and no model (tests/engines/flint/host/resident_gate_test.cpp).
#pragma once

namespace hyper {

/// Whether the per-token cache work (settle_swaps() then follow()) can do anything at all.  False only when every
/// expert holds a slot (`all_cached`) and none is on its way (`coming`): then follow() finds no candidate to bring
/// in and no slot to give up, and settle_swaps() has no arrival to claim.
constexpr bool cache_work_needed(bool all_cached, bool coming) {
    return !all_cached || coming;
}

/// Whether card_moe() must compare its slot table with the card's copy of it.  `settled`: every expert holds a slot
/// and none is on its way (engine.cpp passes all_cached() && coming_n_ == 0) - no slot can move, so the table the
/// first call copied stands.  Any other cache is checked every call, and the first call always copies the table.
constexpr bool slot_compare_needed(bool settled, bool first_call) {
    return first_call || !settled;
}

}  // namespace hyper
