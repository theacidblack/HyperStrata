// src/hyper/arch/qwen4/drafter/draft_drain.hpp - when a guess may skip the drain before draft_step()
// past what the sync arm already allows.
//
// The pre-draft drain orders the previous guess's KV write against the next guess's read of those rows: a
// guess writes its draft row at pos+1+i into the attention cache, and the next guess attends over the rows
// already in its KV window.  When the next guess reads the row the previous guess wrote, the drain is the
// only thing that keeps the read from seeing a half-written row, so it is required.  HYPER_QWEN4_DRAFT_SYNC=1
// is the control arm and is left exactly as shipped (runtime/draft_sync.hpp): it skips the drain only when
// cover() moved no cache memory.  This arm adds one rule on top of that, off by default:
//
//   HYPER_QWEN4_DRAFT_DRAIN_SKIP=1, when the next guess does NOT read the previous draft's rows, the write
//   and the read touch different rows and the drain orders nothing, so it may be skipped even when cover()
//   did move memory.  The moment the next guess reads the previous draft's row again, the drain is required
//   and the skip is refused.
//
// Safety, in one dependency: the skip is allowed only on `prev_rows_read_next_guess == false`.  That flag is
// the engine's own answer to "does this guess's attention window contain the previous guess's draft row?";
// when it is false there is no write-read edge between the two guesses for the drain to order.  `read_in_flight`
// stays a memory-safety rule and always drains.  Both arms unset keeps the shipped path: one drain a guess.
#pragma once

#include <cstdlib>

#include "runtime/draft_sync.hpp"

namespace hyper {

/// The two arms, read once at construction (as guesses.hpp reads HYPER_SPEC_FIXED once): an engine holds one of
/// these for its life and passes .skip/.sync into draft_drain_skippable_chain().
struct DraftDrainArms {
    bool skip = false;  ///< HYPER_QWEN4_DRAFT_DRAIN_SKIP=1: the extra skip, off by default
    bool sync = false;  ///< HYPER_QWEN4_DRAFT_SYNC=1: the control arm
    DraftDrainArms() {
        const char* s = std::getenv("HYPER_QWEN4_DRAFT_DRAIN_SKIP");
        skip = s != nullptr && s[0] == '1' && s[1] == '\0';
        const char* y = std::getenv("HYPER_QWEN4_DRAFT_SYNC");
        sync = y != nullptr && y[0] == '1' && y[1] == '\0';
    }
};

/// True when the guess may skip the drain before draft_step().  `sync_armed` is HYPER_QWEN4_DRAFT_SYNC=1 (the
/// control arm), `skip_armed` is HYPER_QWEN4_DRAFT_DRAIN_SKIP=1 (this arm), `cover_moved` is what that call to
/// cover() did, `read_in_flight` is the engine's own read state, and `prev_rows_read_next_guess` is whether the
/// coming guess attends over the previous guess's draft row.
inline bool draft_drain_skippable_chain(bool skip_armed, bool sync_armed, bool cover_moved, bool read_in_flight,
                                        bool prev_rows_read_next_guess) {
    if (read_in_flight) return false;   // memory safety: a read in flight always drains
    if (sync_armed) {
        // The control arm: unchanged from the shipped guard, so a run with both set is comparable to the sync arm.
        return draft_pre_drain_skippable(true, cover_moved, read_in_flight);
    }
    if (!skip_armed) return draft_pre_drain_skippable(false, cover_moved, read_in_flight);   // shipped: drain
    // This arm: safe only when the next guess reads no row the previous draft wrote.
    if (cover_moved) return false;
    return !prev_rows_read_next_guess;
}

}  // namespace hyper
