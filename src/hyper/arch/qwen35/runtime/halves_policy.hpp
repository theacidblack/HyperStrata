// src/hyper/arch/qwen35/runtime/halves_policy.hpp - when the window's two halves may run.
//
// An arch that says its halves path is not exact (window_halves() == false) never runs it.  The
// environment arm HYPER_WINDOW_HALVES asks for the halves anyway, but its VALUE is read: "1" is
// on, "0" is off, unset is off.  Reading presence alone made "=0" turn the arm on, which is the
// repetition bug a mirror of this engine found (two halves write their gated delta state in enqueue
// order, so a greedy answer repeats).
//
// Header-only on purpose: one law, no engine, no card, and the test can call it directly.
#pragma once

#include <cstdlib>
#include <cstring>

namespace hyper {

/// True only for 1, on or true, in any case.  Unset, empty, 0 and false are off.
inline bool env_flag_on(const char* name) {
    const char* v = name ? std::getenv(name) : nullptr;
    if (v == nullptr) return false;
    char low[8];
    std::size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof low; ++n) {
        const char c = v[n];
        low[n] = (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    return std::strcmp(low, "1") == 0 || std::strcmp(low, "on") == 0 || std::strcmp(low, "true") == 0;
}

/// The halves run only when the arch allows them and the arm asks with a true value.
/// An arch that refuses cannot be forced by HYPER_WINDOW_HALVES=1.  HP-3: the env read is
/// cached (window() asks per call; the arm is a startup choice).
inline bool halves_forced(bool arch_halves) {
    static const bool arm = env_flag_on("HYPER_WINDOW_HALVES");
    return arch_halves && arm;
}

}  // namespace hyper
