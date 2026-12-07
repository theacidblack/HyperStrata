// src/hyper/arch/qwen35/runtime/subsystem_log.hpp - the two subsystems that must never share a label: the repeat lookup
// (main.cpp's suffix drafter, no weights) and, in the engines that carry one, the per-layer
// embedding table (streamed rows).  Startup lines
// print once when the subsystem is on; per-request lines come from the counters that did the work.
// HYPER_SUBSYSTEM_LOG=0 silences both.  HYPER_SUBSYSTEM_DEBUG=1 adds a line for a subsystem that is off.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace hyper {

/// Startup and per-request subsystem lines are on by default; "0" silences all of them.
inline bool subsystem_log_enabled() {
    const char* v = std::getenv("HYPER_SUBSYSTEM_LOG");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

/// Off is silent unless this is on, so a default start says only what ran.
inline bool subsystem_debug_enabled() {
    const char* v = std::getenv("HYPER_SUBSYSTEM_DEBUG");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// "lookup: repeat match 2, window 8, guesses 7, no weights", or "lookup: off".  No table is named here:
/// the repeat lookup loads nothing.
inline std::string lookup_start_line(bool on, int match, int window, int guesses) {
    if (!on) return "lookup: off";
    char buf[128];
    std::snprintf(buf, sizeof buf, "lookup: repeat match %d, window %d, guesses %d, no weights", match, window,
                  guesses);
    return buf;
}

/// "lookup: 41 proposals, 33 accepted (80%), 3.2 tokens/step"; empty when this request proposed nothing.
inline std::string lookup_request_line(long long proposals, long long accepted, long long steps) {
    if (proposals <= 0) return std::string();
    const double pct = 100.0 * (double) accepted / (double) proposals;
    const double per_step = steps > 0 ? (double) accepted / (double) steps : 0.0;
    char buf[160];
    std::snprintf(buf, sizeof buf, "lookup: %lld proposals, %lld accepted (%.0f%%), %.1f tokens/step", proposals,
                  accepted, pct, per_step);
    return buf;
}

}  // namespace hyper
