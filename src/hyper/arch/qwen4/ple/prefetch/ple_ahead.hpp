// src/hyper/arch/qwen4/ple/prefetch/ple_ahead.hpp - one decode step's PLE rows, issued now and
// collected later: the row list for a span of token positions is hashed at issue, its pages are
// queued for prefetch and its row copies are queued for warming, and the floats are gathered only
// when the caller collects - in the reference shape, at the PLE layer, after the embedding and
// layer 0 have run (the reference form issues the rows at
// the top of forward and collects them just before the layer that holds PLE).
//
// The table this guards streams at 43.2-45.1 KiB a decode token (16 rows, 1,152 useful bytes;
// ARCH.md "PLE read is 43.2-45.1 KiB a decode token"). Issuing early hides the host gather behind
// that token's embedding and layer 0 work; it moves no fewer bytes.
//
// Invariants, stated because violating either one is a defect, not a tuning choice:
//   - No residency. A handle must never hold a resident copy of the table, in RAM or in VRAM.
//     It holds only this step's row ids and the unique page ids those rows name. The pages stay
//     in the OS file cache behind the mapping and remain evictable: a read-only mapping is not residency.
//   - Token order. Rows are stored in token order: position pos first, then pos + 1, and so on,
//     each position's heads head-slowest (bigram heads first, then the trigram), exactly the order
//     ple_rows_for_context produces and the PLE block consumes. collect() never reorders them; the
//     floats land in the caller's buffer in that same token order.
//
// Arm: HYPER_QWEN4_PLE_AHEAD, default OFF. The arm is read once, at issue, into the handle
// (never per row). Nothing calls this module yet: no caller is wired, so every existing path is
// unchanged byte for byte until a same-binary A/B turns the arm on.
//
// Ownership: the handle does not own the table. The PleTable must outlive every collect().
#pragma once

#include "../qwen4_ple.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace hyper::qwen4 {

/// The arm's pure parse: true only for an explicit truthy word (1, on, yes, true, any case).
/// Unset, empty, 0, off, no and every other word are OFF - the default is OFF.
bool ple_ahead_arm_enabled(const char* value);

/// The arm as sampled now. ple_ahead_issue() samples it once, at issue, into the handle.
bool ple_ahead_armed();

/// The non-blocking poll's three states. Checking never waits and never starts work.
enum class PleAheadPoll {
    kEmpty,   ///< nothing outstanding: never issued, refused, failed, or already collected
    kPending, ///< issued, but the prefetch/warm queueing has not finished
    kReady,   ///< prefetch and warm copies are queued; collect() may gather now
};

/// One decode step's issued PLE work. Plain data, so a host test can build each poll state and
/// read the row list back. `rows` is positions * n_head row ids in token order (see the header
/// invariant); `pages` is the unique first-touch page list behind them, in the order the gather
/// first needs them. No field holds table bytes beyond the bounded row cache the table itself
/// owns after warming.
struct PleAheadIssue {
    PleTable* table = nullptr;   ///< borrowed, never owned
    int64_t pos = 0;             ///< absolute position of the first issued token
    int positions = 0;           ///< token positions issued (the `rows` argument)
    int n_head = 0;
    int head_dim = 0;
    bool armed = false;          ///< HYPER_QWEN4_PLE_AHEAD as sampled at issue
    bool issued = false;         ///< ple_ahead_issue() accepted and queued the work
    bool queued = false;         ///< the queueing finished: prefault and warm are in the pool
    bool collected = false;      ///< ple_ahead_collect() already gathered this handle
    bool failed = false;         ///< issue or collect refused or failed; `error` names why
    std::vector<uint32_t> rows;  ///< row ids, token order, head-slowest within a position
    std::vector<uint64_t> pages; ///< unique pages those rows name, first-touch order
    std::string error;           ///< the named refusal or failure; empty while all is well
};

/// The pure row-list builder ple_ahead_issue() uses: the row ids for `rows` consecutive positions
/// starting at `pos`, in token order. `tokens` is indexed by absolute sequence position
/// (tokens[p] is the token at p, as rows_for_token takes it), so each position's two predecessors
/// come from the same array and a position before the array starts hashes with absent (-1)
/// predecessors. False on invalid arguments; `out_rows` is cleared first either way.
bool ple_ahead_rows_for(const PleTableMeta& meta, const int32_t* tokens, int rows, int64_t pos,
                        std::vector<uint32_t>& out_rows);

/// ISSUE NOW: hash the row list for `rows` tokens starting at absolute position `pos` (`tokens` is
/// indexed by absolute position, as ple_ahead_rows_for documents), queue the page prefetch
/// (PleTable::prefault_async) and the row copies (PleTable::warm_rows_async, empty cache slots
/// only), and return the handle. Refuses by name in the handle's `error`, with
/// issued=false, when the table is not open, when the table is not mapped (the streaming
/// read-only mapping is required; the positioned path keeps its own ahead() batching), when
/// HYPER_QWEN4_PLE_AHEAD is off, or when the arguments are invalid.
PleAheadIssue ple_ahead_issue(PleTable& table, const int32_t* tokens, int rows, int64_t pos);

/// COLLECT LATER: gather exactly the rows issue() queued, on the caller's thread, into `out`
/// (positions * n_head * head_dim floats) in token order. Refused by name when no issue is
/// outstanding or the handle was already collected. False, with the table's own last_error(),
/// when the gather itself fails.
bool ple_ahead_collect(PleAheadIssue& issue, float* out);

/// The non-blocking poll: kEmpty, kPending or kReady from the handle's state alone. It never
/// waits for the pool; collect() is the completion point, exactly as gather() follows
/// warm_rows_async() today.
PleAheadPoll ple_ahead_ready(const PleAheadIssue& issue);

}  // namespace hyper::qwen4
