// include/hyper/core/family_split.hpp - which families may place their layers on more than one card.
//
// A layer split is decided in Engine::open() from the GGUF's block_count, before the family unit exists, so a
// family that runs on one card must be refused there.  A family with a per-token loop is one: its loop
// applies a core several times over 48 cache slots, and its unit keeps one card's state, so a split
// boundary would land inside the loop (or past the 24 physical blocks of a root-layout file) and the second
// card would run layers with no cache.  The rule lives here, as one table, so open() and the tests read the
// same answer.
#pragma once

#include <cstring>
#include <string>

namespace hyper::core {

/// Whether the family's unit may run across several cards.
inline bool family_splits(const char* canonical_arch) {
    if (canonical_arch == nullptr) return true;      // unknown: the caller's own check decides
    return std::strcmp(canonical_arch, "inkling2") != 0;
}

/// What a `--layer-split` value becomes for this family: the empty string means no split.  `asked` is the
/// caller's value ("auto" or a list).  Returns false when the caller asked for a split the family cannot run.
inline bool resolve_family_split(const char* canonical_arch, std::string& asked) {
    if (family_splits(canonical_arch)) return true;
    if (asked == "auto") asked.clear();               // "auto" means place it automatically: one card
    return asked.empty();
}

}  // namespace hyper::core
