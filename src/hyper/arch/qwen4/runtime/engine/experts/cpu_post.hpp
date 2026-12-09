// src/hyper/arch/qwen4/runtime/engine/experts/cpu_post.hpp - where a layer's CPU experts are posted.
//
// B3: on a token whose experts miss VRAM the host computes them.  The work is posted in moe() and
// joined in moe_add(), so the cached experts' card launches and the split lane run beside it.  The
// arm HYPER_QWEN4_CPU_POST=1 moves that post to the earliest point the layer's ids and input rows
// exist, before the split lane and the launches; unset keeps the point the deferred path already
// used, so the arm is a same-binary A/B and its control is that path, unchanged.
#pragma once

#include <cstdlib>

namespace hyper {
namespace cpu_post {

// Only an explicit "1" arms the move.  Unset and every other word ("0", "off", "2", empty) keep
// today's order: the post stays after the launches, and the same bytes reach the same sum.
inline bool parse_armed(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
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
