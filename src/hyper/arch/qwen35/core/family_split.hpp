// include/hyper/core/family_split.hpp - which families may place their layers on more than one card.
//
// A layer split is decided in Engine::open() from the GGUF's block_count, before the family unit exists, so a
// family that runs on one card would have to be refused there.  This engine runs no such family: `qwen35moe`
// and `clover_moe` both place their layers across cards, so the answer here is always yes.  The two functions
// stay because open() calls them; a family this engine gained later that cannot split would add its own rule.
#pragma once

#include <string>

namespace hyper::core {

/// Whether the family's unit may run across several cards.  Every architecture this engine runs may.
inline bool family_splits(const char* canonical_arch) {
    (void) canonical_arch;
    return true;
}

/// What a `--layer-split` value becomes for this family: the empty string means no split.  `asked` is the
/// caller's value ("auto" or a list).  Returns false when the caller asked for a split the family cannot run.
inline bool resolve_family_split(const char* canonical_arch, std::string& asked) {
    (void) asked;
    return family_splits(canonical_arch);
}

}  // namespace hyper::core
