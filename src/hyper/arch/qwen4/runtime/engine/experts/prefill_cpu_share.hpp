// src/hyper/arch/qwen4/runtime/engine/experts/prefill_cpu_share.hpp - a ceiling on the one CPU worker
// pool a prompt runs beside the card, NOT Strata's CPU-share width rule.
//
// What this file is: HYPER_QWEN4_PREFILL_CPU_SHARE is a thread count.  Workers (experts/cpu_experts.cpp) is
// built once at load from the physical cores of the process's mask (cpu_pool::workers_for) and serves a
// prompt and an answer alike; there is no second pool to spawn, so the arm is a ceiling on that pool, never
// an addition to it.  Its value decides how many host workers run and nothing else: it never decides which
// experts the CPU takes.
//
// What it is not: Strata's PREFILL_CPU_SHARE_NT.  That knob is a width, "the most tokens of a chunk one
// expert may route and still be the CPU share's to take" (RAW/ref/strata-src/engine/src/prefill/
// prefill.cpp:740), and with PREFILL_CPU_SHARE_MAX it sizes which experts the CPU share takes and for which
// chunk.  Its sm_89 pair, NT=32 with MAX=6144 (nv_defaults.cpp:123-124), measured -26% 3K follow-up TTFT
// on an RTX 4090.  That number belongs to the width rule, which lives in prefill_share_width.hpp and is
// read only by moe_rows() (runtime/engine/experts/rows.cpp); it is never a claim about a thread count.
//
//   HYPER_QWEN4_PREFILL_CPU_SHARE  unset or empty -> 32 (kDefault)
//                                  "0"            -> 0, the control arm: today's auto count
//                                  N > 0          -> N
//
// workers() takes min(asked, the machine's logical processors, the count the pool would size by itself), so
// the arm holds the pool at or below its own rule: 32 on this engine's pool is that same pool, a smaller
// number is a smaller pool.  An explicit --threads is the operator's own count and the arm is not read for
// it; an unreadable value keeps 32.  Read once where the pool is sized, never on a call path.
#pragma once

#include <algorithm>

namespace hyper {
namespace prefill_cpu_share {

/// This arm's default count.  A thread count only; Strata's width rule is prefill_share_width.hpp.
inline constexpr int kDefault = 32;

/// The variable this arm reads; --defaults and --help name the one name.
inline constexpr const char* kEnv = "HYPER_QWEN4_PREFILL_CPU_SHARE";

/// The arm's own value: unset or empty keeps kDefault, "0" is the control arm, a positive count is the
/// ceiling.  Anything else (junk, a negative) is not a count this engine runs and keeps kDefault.
inline int parse(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return kDefault;
    if (value[0] == '0' && value[1] == '\0') return 0;   // the control arm: today's auto count
    int n = 0;
    const char* p = value;
    for (; *p >= '0' && *p <= '9'; ++p) {
        if (n > 4096) return kDefault;   // above any machine this engine runs on: not a count
        n = n * 10 + (*p - '0');
    }
    if (n <= 0) return kDefault;
    return *p == '\0' || *p == '\n' ? n : kDefault;
}

/// The count the pool runs: 0 (the control arm) keeps `auto_count`; a positive ceiling is clamped to the
/// machine's processors and to what the pool itself would size, so no second pool starts and no worker sits
/// above a core the one rule would use.  `hardware` <= 0 means the probe failed: the pool's count rules.
inline int workers(int asked, int auto_count, int hardware) noexcept {
    if (auto_count <= 0) auto_count = 1;
    if (asked <= 0) return auto_count;
    const int hw = hardware > 0 ? hardware : asked;
    return std::max(1, std::min(asked, std::min(hw, auto_count)));
}

}  // namespace prefill_cpu_share
}  // namespace hyper
