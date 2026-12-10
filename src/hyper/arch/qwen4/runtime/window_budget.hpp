// runtime/window_budget.hpp - the shared arithmetic behind a speculative window's scratch, its
// snapshot slots and its replay keys.  Pure functions only: no Engine, no CUDA, no model, so the bookkeeping can be
// pinned by a host test.
//
// Three rules live here.
//
// 1. The scratch a window needs does not depend on --window.  The recurrent-state snapshots and the window's logits
//    are allocated before the expert cache is sized, so a larger window used to leave the card holding fewer
//    experts.  Which experts run on the card and which on the CPU decides a layer's sums to the last bit, so
//    changing --window changed the answer for the same request.  The scratch is therefore sized for the widest
//    window the engine takes, whatever window runs; a smaller window only uses fewer of those rows.
//
//    The snapshots are capped at kSnapPlaces for every model, not only where snaps_spread() is true: every arch's
//    snapshot kernels take a bit for each row of a call (snap_of()/snap_slot()), so a cap of three is all any
//    window needs, and keep() replays the rows above the highest one it kept.  That cap is the same number a dense
//    model's default window of four already needed, so the default window's footprint does not move; the widest
//    window no longer costs four extra records of recurrent state.
//
// 2. The snapshots cover all but the last token of a window.  keep(n) restores the state after the highest snapshot
//    below n, then replays the tokens after it; when that snapshot is the one after token n-1, there is nothing to
//    replay.  A window of t at position p gives row r position p + r exactly once (Engine::shift_rows() is the one
//    shift).
//
// 3. run() and step() number their recordings in disjoint blocks.  step() may have two rows a sequence, so its
//    block is 2*(batch+1) long, not batch+1.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>

namespace hyper::core {

/// The widest window Engine::Options accepts (engine.cpp refuses above this).
inline constexpr int kWindowMax = 8;

/// The window the scratch is sized for.  Every --window gets the widest, so the expert cache and its GPU/CPU split
/// are the same for a window of 1, 4 or 8 and the answer cannot depend on --window.  `requested` is named so the
/// call sites say which window they are being handed; it deliberately does not decide the size.
inline int window_scratch_window(int requested) {
    (void) requested;
    return kWindowMax;
}

/// The recurrent-state snapshot places a run allocates: each token but the last when there is a place for each, else
/// the cap, spread over the window.  Sized for window_scratch_window(), not for --window.  The cap applies to every
/// model: the snapshot kernels take a bit for any row, so three records serve the widest window as they serve a
/// window of four, and the default window's footprint stays where it was.
inline int window_snap_places(int requested, bool spread, int snap_cap) {
    (void) spread;   // every arch's kernels leave a state after any row of a call; the cap is the same for all
    const int places = window_scratch_window(requested) - 1;
    return std::min(places, snap_cap);
}

/// The rows of logits a run allocates: the widest window, or step()'s rows when they are more.
inline size_t window_logit_rows(int requested, int batch, bool batch_mtp) {
    return std::max((size_t) window_scratch_window(requested), (size_t) ((batch_mtp ? 2 : 1) * (batch + 1)));
}

/// The VRAM a run's window scratch takes: window_snap_places() records of the recurrent state and
/// window_logit_rows() rows of logits.  The same for every --window by construction.
inline size_t window_scratch_bytes(int requested, size_t rec_n, size_t n_vocab, bool spread, int snap_cap, int batch,
                                   bool batch_mtp) {
    const size_t places = (size_t) window_snap_places(requested, spread, snap_cap);
    return places * rec_n * sizeof(float) + window_logit_rows(requested, batch, batch_mtp) * n_vocab * sizeof(float);
}

/// The snapshots a window of t takes: all but the last token when there is a place for each, else `places` of them,
/// spread over the window with both ends anchored: the first token always, and the last snapshot-able token
/// (index most-1) always.  A bit a token.
/// Anchoring matters (2026-12-10 latency audit): the old spread i*most/places put the last place at row 4 of
/// an 8-window, so keep(8) — a fully accepted window, the path MTP exists for — restored the state after token
/// 4 and replayed 3 already-correct tokens through every layer.  Anchored at both ends the worst replay is
/// ceil((most-1)/(places-1)) instead of most - last_place, and the full-accept replay falls to 1.
inline unsigned window_snap_bits(int t, int places) {
    const int most = t - 1;
    if (most <= 0 || places <= 0) return 0u;
    if (most <= places) return (1u << most) - 1u;
    if (places == 1) return 1u;   // one place must stay at token 0: keep(1) needs a snapshot at or below row 0
    unsigned bits = 0;
    for (int i = 0; i < places; ++i) bits |= 1u << (i * (most - 1) / (places - 1));
    return bits;
}

/// keep(n): the highest snapshot at or below n-1, as "the tokens the restored state is after".  Equal to n means the
/// state after token n-1 was kept, so nothing is replayed.
inline int window_keep_from(int t, int n, int places) {
    const unsigned left = window_snap_bits(t, places) & ((1u << n) - 1u);
    return (int) std::bit_width(left);
}

/// keep(n): the record of snap_ the restored state comes from, or -1 when there is none.
inline int window_keep_slot(int t, int n, int places) {
    const unsigned left = window_snap_bits(t, places) & ((1u << n) - 1u);
    return left ? (int) std::popcount(left) - 1 : -1;
}

/// The recordings run() and step() number their launches by.  run() takes [0, window) for a whole call, then
/// [window, 3*window) for a window's two halves; step() takes [3*window, 3*window + 2*(batch+1)) for its rows (a
/// sequence's token and, with a guess, the row after it).  The old size, 3*window + batch + 1, overlapped step()'s
/// upper rows with the halves' recordings once a sequence had a guess and batch was not tiny.
inline size_t window_replay_slots(int window, int batch) {
    return (size_t) (3 * window) + (size_t) (2 * (batch + 1)) + 1;
}

}  // namespace hyper::core
