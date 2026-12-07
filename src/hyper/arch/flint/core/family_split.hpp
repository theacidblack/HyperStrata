// include/hyper/core/family_split.hpp - which families may place their layers on more than one card.
//
// A layer split is decided in Engine::open() from the GGUF's block_count, before the family unit exists, so a
// family that runs on one card must be refused there.  This engine runs Flint only: its 49 blocks are plain
// per-layer state with no loop across a card boundary, so a split is the caller's own choice.  The rule lives
// here, in one place, so open() and the tests read the same answer.
#pragma once

#include <string>

namespace hyper::core {

/// Whether the family's unit may run across several cards.  Flint's does.
inline bool family_splits(const char* canonical_arch) {
    (void) canonical_arch;   // `flint` is the one family this engine runs; an unknown arch is the caller's check
    return true;
}

/// What a `--layer-split` value becomes for this family: the empty string means no split.  `asked` is the
/// caller's value ("auto" or a list), and it is left exactly as passed: every value is a split this engine can
/// run, so there is nothing to refuse or rewrite.
inline bool resolve_family_split(const char* canonical_arch, std::string& asked) {
    (void) asked;
    return family_splits(canonical_arch);
}

}  // namespace hyper::core
