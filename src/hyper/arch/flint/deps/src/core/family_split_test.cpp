// src/core/family_split_test.cpp - which families may run on more than one card, and what --layer-split becomes.
//
// Engine::open() decides the split from the GGUF's block_count before the family unit exists, so the rule has to
// live where that decision can read it and where a host test can pin it.  Inkling 2 is the one-card family: its
// loop applies a core over 48 cache slots, so a split boundary lands inside the loop (or past the 24 physical
// blocks of a root-layout file) and the second card would run layers that have no cache.  A regression here is a
// crash on a two-card machine, which no single-card test would see.
//
// Build: part of ctest (family_split_test).  Standalone: cl /std:c++20 /Iinclude src/core/family_split_test.cpp
#include "strata/core/family_split.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main() {
    using namespace strata::core;

    // The three families the engine carries, by canonical arch name.
    check(!family_splits("inkling2"), "Inkling 2 runs on one card");
    check(family_splits("qwen35moe"), "Qwen3.6 splits");
    check(family_splits("flint"), "Flint splits");
    check(family_splits(nullptr), "an unknown family leaves the decision to its own check");

    // Inkling 2: "auto" becomes no split; an explicit split is refused; the empty value stays empty.
    for (const char* asked : {"auto", ""}) {
        std::string s = asked;
        check(resolve_family_split("inkling2", s), "auto and no value resolve for Inkling 2");
        check(s.empty(), "Inkling 2 never gets a split value");
    }
    for (const char* asked : {"0-11", "0,6,12", "auto,2"}) {
        std::string s = asked;
        check(!resolve_family_split("inkling2", s), "an explicit split is refused for Inkling 2");
    }

    // The other families: every value is kept as given, including "auto".
    for (const char* arch : {"qwen35moe", "flint"}) {
        for (const char* asked : {"auto", "", "0-11", "0,6,12"}) {
            std::string s = asked;
            check(resolve_family_split(arch, s), "a splitting family accepts the value");
            check(s == asked, "and keeps it as given");
        }
    }

    std::printf("family_split_test: %d checks\n", checks);
    return 0;
}
