// include/hyper/core/family_split.hpp - whether this engine's family may place its layers on more than one card.
//
// A layer split is decided in Engine::open() from the GGUF's block_count, before the family unit exists, so the
// rule has to live where that decision can read it.  This engine runs one family, Qwen4: its unit keeps no per-token
// loop over cache slots and no cross-card state, so a split boundary lands between layers like any other and each
// card's share runs from its own cache.  A split is therefore always allowed here.
#pragma once

#include <string>

namespace hyper::core {

/// Whether the family's unit may run across several cards: always, for the one family this engine runs.
inline bool family_splits(const char* /*canonical_arch*/) { return true; }

/// What a `--layer-split` value becomes for this family: the caller's value is kept and always accepted.
inline bool resolve_family_split(const char* canonical_arch, std::string& /*asked*/) {
    return family_splits(canonical_arch);
}

}  // namespace hyper::core
