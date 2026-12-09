// src/hyper/arch/qwen4/runtime/engine/experts/cpu_post.hpp - where a layer's CPU experts are posted.
//
// B3: on a token whose experts miss VRAM the host computes them.  The work is posted in moe() and
// joined in moe_add(), so the cached experts' card launches and the split lane run beside it.  The
// early post is the default; HYPER_QWEN4_CPU_POST=0 (or off/no) is the control arm and keeps the
// point the deferred path already used, so a run stays a same-binary A/B.
#pragma once

#include <cstdlib>
#include <cstring>

namespace hyper {
namespace cpu_post {

// On unless the value is an explicit off word.  Unset, empty and every other word ("1", "2") arm
// the move; only "0", "off" and "no" keep today's order, and the same bytes reach the same sum.
inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return true;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

// The environment arm, read once for the process.  A decode pass reads this bool a layer; the
// getenv and the parse happen on the first call, never inside the token loop.
inline bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CPU_POST"));
    return on;
}

// The posting plan for one moe() call.  `defer` is the existing deferred path (post in moe(),
// join in moe_add()); `early` says the posted job goes out before the split lane and the cached
// launches.  A prompt batch, a block pass, a window's two halves and a call with a `first` hook
// keep the blocking path, so the join in moe_add() is still the only wait on a decode token.
struct Plan {
    bool defer;
    bool early;
};

inline Plan plan(bool pipeline, bool block_pass, bool has_first, int rows, int cpu_rows, bool window_halves,
                 bool arm) noexcept {
    const bool defer = pipeline && !block_pass && !has_first && rows <= cpu_rows && !window_halves;
    return Plan{defer, defer && arm};
}

}  // namespace cpu_post
}  // namespace hyper
