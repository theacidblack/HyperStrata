// src/hyper/arch/qwen4/runtime/engine/experts/prefill_chunk.hpp - HYPER_QWEN4_PREFILL_CHUNK, the prompt
// chunk widen arm (prefill S2, RAW/ref/qwen4-upstream-2026-12-10/prefill-f1f2-design.md section 3).
//
// What this is: today's prompt chunk is 1024 rows (--prompt-batch's default, qwen4::kChunkDefault).  S2 is
// the explicit A/B of a 2048-row chunk.  This arm names that A/B as an environment value so one binary
// runs both arms with one variable changed, instead of relaunching under a different --prompt-batch:
//
//   HYPER_QWEN4_PREFILL_CHUNK  unset, empty or "0" -> 1024, today's chunk byte for byte
//                              "1024".."4096"       -> that many rows a prompt call; 1024 is today's, any
//                                                       larger value widens the chunk
//                              anything else        -> refused by name at load (parse() below)
//
// The arm only widens: a value under 1024 is refused, because smaller chunks already have their own
// owners (--prompt-batch, HYPER_QWEN4_CHUNK_AUTO) and an env that silently shrank the chunk would move
// the GPU/CPU split in moe_rows() under a reader who only asked to widen it.  A value over 4096 is
// refused, because 4096 is the largest prompt batch this engine already allocates for: load.cpp refuses
// --prompt-batch outside 1..4096, and alloc() sizes every buffer from rows_ = min(prompt_batch,
// max_context) after that bound is checked (shared_scratch(), the MMQ tables and the pinned row buffers
// in load/alloc.cpp; read_rows_ and the grouped read's arena in prompt.cpp are likewise computed from
// rows_).  So 1024..4096 here needs no allocation beyond today's legal --prompt-batch path - the cost is
// the known ~1.4 MiB of VRAM a token (runtime/engine.hpp) taken from the expert cache, which is the A/B's
// trade to measure, never a silent overflow past a fixed buffer.  Junk, a sign, trailing text and a
// number too long to count are refused by name too: an arm a load quietly ignored would report the
// control arm's number under the widened arm's name.
//
// Precedence, applied once in alloc() after chunk-auto and before rows_ is set: a value over 1024 sets
// opt_.prompt_batch (and caps opt_.window to it, as chunk-auto does), so an explicit arm wins over both
// --prompt-batch and HYPER_QWEN4_CHUNK_AUTO for that load.  Unset, "0" and "1024" touch neither.
//
// Gate (design section 3): same tokens as the control arm under HYPER_SPEC_FIXED=1 +
// HYPER_FREEZE_EXPERTS=1 - token parity on the RTS prompt, not byte-equal logits, because rows_ moves
// the GPU/CPU split in moe_rows() and with it the sum order.  Unmeasured stays PENDING.
#pragma once

#include <cstdlib>

#include "runtime/engine/experts/chunk_auto.hpp"

namespace hyper {
namespace prefill_chunk {

/// The variable this arm reads; --defaults and --help name the one name.
inline constexpr const char* kEnv = "HYPER_QWEN4_PREFILL_CHUNK";

/// Today's chunk: qwen4::kChunkDefault (chunk_auto.hpp).  Aliased, never copied, so a change there
/// moves this arm's default and the printed --defaults row with it.
inline constexpr int kDefault = qwen4::kChunkDefault;

/// The largest prompt batch this engine allocates for today (load.cpp's --prompt-batch bound, 1..4096).
/// The arm clamps nothing to it: a value above it is refused by name, because rows_ past it would size
/// buffers no legal load has ever sized.
inline constexpr int kMax = 4096;

/// The arm's answer: the row count to run, and the refusal to throw when the value is not one this
/// engine runs.  A refusal carries kDefault in rows so no caller can widen by accident on a bad value.
struct Decision {
    int rows = kDefault;
    const char* refusal = nullptr;
};

/// The arm's own value, exact digits only.  Unset, empty and "0" keep kDefault with no refusal (the
/// control arm, today's chunk); 1024..4096 is the chunk; anything else names its refusal.
inline Decision parse(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return {};
    if (value[0] == '0' && value[1] == '\0') return {};
    int n = 0;
    bool over = false;
    for (const char* p = value; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9')
            return {kDefault, "HYPER_QWEN4_PREFILL_CHUNK is refused: an exact row count 1024..4096 "
                              "(0 or unset keeps 1024)"};
        if (n > kMax)
            over = true;   // past the bound already: keep checking digits, never multiply unbounded
        else
            n = n * 10 + (*p - '0');
    }
    if (over || n > kMax)
        return {kDefault, "HYPER_QWEN4_PREFILL_CHUNK is refused: above 4096 rows, the largest prompt "
                          "batch this engine allocates for"};
    if (n < kDefault)
        return {kDefault, "HYPER_QWEN4_PREFILL_CHUNK is refused: below 1024 rows; this arm only widens "
                          "today's chunk (--prompt-batch and HYPER_QWEN4_CHUNK_AUTO size smaller ones)"};
    return {n, nullptr};
}

/// Only a value over today's chunk widens it.  1024 and the control arm leave the load's own
/// --prompt-batch / chunk-auto decision untouched.
inline bool widens(int rows) noexcept { return rows > kDefault; }

/// The arm as this process runs it, read once.  A load reads one Decision, never the environment again.
inline Decision decision() noexcept {
    static const Decision d = parse(std::getenv(kEnv));
    return d;
}

}  // namespace prefill_chunk
}  // namespace hyper
