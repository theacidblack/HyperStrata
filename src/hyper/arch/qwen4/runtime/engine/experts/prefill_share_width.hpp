// src/hyper/arch/qwen4/runtime/engine/experts/prefill_share_width.hpp - Strata's PREFILL_CPU_SHARE_NT
// expert-width rule, at the one place this engine picks a non-resident expert's side (moe_rows()).
//
// Strata's knob is a width, not a thread count (RAW/ref/strata-src/engine/src/prefill/prefill.cpp:740):
// STRATA_PREFILL_CPU_SHARE_NT is "the most tokens of a chunk one expert may route and still be the CPU
// share's to take".  Per expert, the chunk's route count is compared with NT: at most NT tokens, and the
// CPU share may take it (cheapest first, as before).  STRATA_PREFILL_CPU_SHARE_MAX is the chunk limit: a
// chunk up to MAX tokens is staged after its routing, so the share exists for it; a chunk from MAX up
// streams every expert the card lacks.  The sm_89 table sets NT=32 with MAX=6144
// (RAW/ref/strata-src/engine/src/core/nv_defaults.cpp:123-124), and that pair measured -26% 3K follow-up
// TTFT on an RTX 4090.  The -26% belongs to this width; it is not a claim about any thread count
// (HYPER_QWEN4_PREFILL_CPU_SHARE is only a ceiling on the one expert pool, prefill_cpu_share.hpp).
//
// This engine's decision is moe_rows() (runtime/engine/experts/rows.cpp): spare_ holds the routed experts
// the card has no slot for, sorted by the call's route count, and on_cpu_ marks the CPU's share of them.
// Today the share takes round(share x every spare expert), with no bound on how many of the chunk's
// tokens routed to one.  This arm adds Strata's width: with NT > 0 the CPU may take only the experts at
// most NT of the chunk's tokens routed to, and only a chunk up to MAX is the share's at all.  The share's
// size is still round(share x every expert the card would stream), so the width narrows the list and
// never widens it (Strata's take = min(cand.size(), round(share x nstream)), prefill.cpp:6587).
//
//   HYPER_QWEN4_PREFILL_CPU_SHARE_NT  unset or empty -> 0, today's decision byte for byte (no width)
//                                     "0"            -> 0, the control arm: the same decision as unset
//                                     N in 1..256    -> N, Strata's width
// Junk, a negative and anything above 256 are not a width this engine runs and read as 0.
//
// Strata's own default is 8 (the pool's MAXT, prefill.cpp:755), not 32.  This arm starts from this
// engine's unbounded decision so an A/B moves one variable: 0 must stay today's path, never an implicit 8.
#pragma once

#include <algorithm>
#include <cstdlib>

#include "runtime/engine/experts/cpu_share.hpp"

namespace hyper {
namespace prefill_share_width {

/// The variable this arm reads; --defaults and --help name the one name.
inline constexpr const char* kEnv = "HYPER_QWEN4_PREFILL_CPU_SHARE_NT";

/// Off.  A positive value is Strata's width; 0 is today's decision, with or without the variable set.
inline constexpr int kDefault = 0;

/// Strata's clamp on the width (prefill.cpp cpu_share_nt(): above it an expert's rows cost more to bring
/// back than to stream).  The rdna23 384 is not this engine.
inline constexpr int kMaxNt = 256;

/// STRATA_PREFILL_CPU_SHARE_MAX as the sm_89 table sets it: the chunk limit the width belongs to.
inline constexpr int kChunkMax = 6144;

/// The sm_89 table's width, the one measured at -26% 3K follow-up TTFT (nv_defaults.cpp:123).
inline constexpr int kStrataNt = 32;

/// The arm's own value: unset or empty keeps 0, "0" is the control arm, 1..256 is the width.  Anything
/// else (junk, a negative, a number above the clamp) is not a width this engine runs and reads as 0.
inline int parse(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return kDefault;
    if (value[0] == '0' && value[1] == '\0') return 0;   // the control arm: today's decision
    int n = 0;
    const char* p = value;
    for (; *p >= '0' && *p <= '9'; ++p) {
        if (n > kMaxNt) return kDefault;   // above the clamp: not a width
        n = n * 10 + (*p - '0');
    }
    if (n <= 0 || n > kMaxNt) return kDefault;
    return *p == '\0' || *p == '\n' ? n : kDefault;
}

/// The width this process runs, read once.  A call reads one int, never the environment.
inline int nt() noexcept {
    static const int value = parse(std::getenv(kEnv));
    return value;
}

/// The chunk's side of the rule: a chunk up to MAX tokens is staged after its routing, so the CPU share
/// exists for it; a chunk from MAX up streams every expert and has no share to give.  An arm that is off
/// owns no chunk and answers no, so the caller keeps today's path.
inline bool chunk_in_share(int chunk, int width) noexcept {
    return width > 0 && chunk > 0 && chunk <= kChunkMax;
}

/// One expert's side of the rule: at most `width` of the chunk's tokens routed to it, and at least one.
/// A width of 0 (the arm off) admits every expert the chunk routed to, which is today's decision.
inline bool admits(int routed_tokens, int width) noexcept {
    if (routed_tokens <= 0) return false;
    return width <= 0 || routed_tokens <= width;
}

/// The CPU's expert count under the width: the share's size is round(share x every expert the card would
/// stream), and the width can only cut it down to the experts it admits, which the caller sorted
/// cheapest first.  Strata: take = min(cand.size(), llround(share x nstream)).
inline int take(double share, int streamed, int admitted) noexcept {
    if (streamed <= 0 || admitted <= 0) return 0;
    return std::min(admitted, cpu_share::partition(share, streamed));
}

}  // namespace prefill_share_width
}  // namespace hyper
