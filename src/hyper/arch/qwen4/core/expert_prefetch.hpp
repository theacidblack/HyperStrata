// include/hyper/core/expert_prefetch.hpp - the in-flight book for a predicted copy.
//
// WHAT THIS IS.  The host-side half of the asynchronous expert prefetch: a fixed pool of copy entries, an exact
// in-flight set keyed by (layer, expert), and one release path per exit.  It holds no CUDA state and allocates
// nothing after resize(), so the rules that matter - dedupe, pool accounting, release once on every path - are
// testable with no card (see expert_policy_test.cpp, checks 37-42).
//
// WHO USES IT.  Engine::follow_loop() asks for an entry before it fills a pinned buffer; the engine's own thread
// marks the copy ready and releases the entry once the slot has been claimed; a copy that failed, a dropped
// prediction, an eviction, a cache shrink and a reset each release exactly one entry, once.
//
// THE ENTRY IS A LIFETIME, NOT A BUFFER.  `loading` means a copy is on a stream for this (layer, expert) and the
// pinned buffer and its destination slot must not be reused.  `ready` is set at the point of use, after the copy's
// event is known done and before the slot is claimed; release() follows at once.  A second acquire() of a key
// that is already loading or ready is a dedupe: it returns kPrefetchDup and no new copy may be issued.
//
// EVICTION WHILE IN FLIGHT.  The engine keeps the destination slot until the copy lands.  `coming_` marks the
// expert on its way, so the trade loop cannot choose that slot for another swap, and note_evicted() is never
// called on the destination while a copy is in flight.  A shrink or a resize calls settle_swaps() first, so no
// entry is in flight when the entries are released.  This header therefore has no "cancel" API: cancel is a
// release of a `loading` entry, and it is only reached on a failed copy or a reset, which is stated where it is
// called.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace hyper::core {

/// The most entries a pool may hold.  Four is the default (round 4): enough to overlap two layers' predicted
/// experts while the follower fills the next, small enough that the pinned bytes stay a few MiB.
inline constexpr int kPrefetchMaxEntries = 8;
inline constexpr int kPrefetchDefaultEntries = 4;

/// acquire()'s answers, beside a real entry index (0..capacity-1).
inline constexpr int kPrefetchNone = -1;   ///< every entry is held
inline constexpr int kPrefetchDup = -2;    ///< this (layer, expert) is already in flight; do not copy again

/// A fixed pool of copy entries and the exact set of (layer, expert) in flight through it.
class PrefetchBook {
public:
    /// Size the pool once.  `entries` is clamped to 1..kPrefetchMaxEntries.  `entry_bytes` is one expert's bytes,
    /// so the pool's bound is entries * entry_bytes; the engine allocates the pinned buffers to match.
    void resize(int entries, std::size_t entry_bytes) {
        const int n = std::clamp(entries, 1, kPrefetchMaxEntries);
        entries_.assign((std::size_t) n, Entry{});
        entry_bytes_ = entry_bytes;
        clear_counters();
    }

    /// Free every entry that holds one, exactly once, and forget the in-flight set.  The state stays sized.
    void release_all() {
        for (Entry& e : entries_) {
            if (e.state == free_state) continue;
            e.state = free_state;
            e.layer = -1;
            e.expert = -1;
            ++released_;
        }
    }

    /// A resize, a shrink or the engine's end: same single release sweep, and the counters start over.
    void reset() {
        release_all();
        clear_counters();
    }

    int capacity() const { return (int) entries_.size(); }
    std::size_t entry_bytes() const { return entry_bytes_; }
    /// The pool's byte bound: entries * one expert's bytes.
    std::size_t pool_bytes() const { return entries_.size() * entry_bytes_; }

    /// The entry that holds (layer, expert), or kPrefetchNone.
    int find(int layer, int expert) const {
        for (int i = 0; i < (int) entries_.size(); ++i) {
            const Entry& e = entries_[(std::size_t) i];
            if (e.state != free_state && e.layer == layer && e.expert == expert) return i;
        }
        return kPrefetchNone;
    }

    /// Reserve an entry for a copy of (layer, expert).  Returns its index, kPrefetchDup when that key is already
    /// in flight (deduped), or kPrefetchNone when every entry is held.  A returned index is `loading` until
    /// mark_ready() or release().
    int acquire(int layer, int expert) {
        if (layer < 0 || expert < 0) return kPrefetchNone;
        if (find(layer, expert) != kPrefetchNone) {
            ++deduped_;
            return kPrefetchDup;
        }
        for (int i = 0; i < (int) entries_.size(); ++i) {
            Entry& e = entries_[(std::size_t) i];
            if (e.state != free_state) continue;
            e.state = loading;
            e.layer = layer;
            e.expert = expert;
            ++issued_;
            const int live = in_flight();
            if (live > peak_) peak_ = live;
            return i;
        }
        return kPrefetchNone;
    }

    /// The copy's event is done and the slot is about to be claimed.  Still in flight until release().
    void mark_ready(int index) {
        if (index < 0 || index >= (int) entries_.size()) return;
        Entry& e = entries_[(std::size_t) index];
        if (e.state == loading) {
            e.state = ready;
            ++completed_;
        }
    }

    /// The entry is free: the slot was claimed, or the copy failed, or the pool is reset.  Idempotent in the
    /// sense that a second call is counted and changes nothing - a double free can never corrupt the pool.
    void release(int index) {
        if (index < 0 || index >= (int) entries_.size()) return;
        Entry& e = entries_[(std::size_t) index];
        if (e.state == free_state) {
            ++double_releases_;
            return;
        }
        e.state = free_state;
        e.layer = -1;
        e.expert = -1;
        ++released_;
    }

    /// The entry of (layer, expert), released, if it holds one.  Used by a path that knows the key, not the index.
    void release_key(int layer, int expert) {
        for (int i = 0; i < (int) entries_.size(); ++i) {
            const Entry& e = entries_[(std::size_t) i];
            if (e.state != free_state && e.layer == layer && e.expert == expert) {
                release(i);
                return;
            }
        }
    }

    bool holds(int index) const {
        return index >= 0 && index < (int) entries_.size() && entries_[(std::size_t) index].state != free_state;
    }

    bool is_ready(int index) const {
        return index >= 0 && index < (int) entries_.size() && entries_[(std::size_t) index].state == ready;
    }

    int layer_of(int index) const {
        return index >= 0 && index < (int) entries_.size() ? entries_[(std::size_t) index].layer : -1;
    }
    int expert_of(int index) const {
        return index >= 0 && index < (int) entries_.size() ? entries_[(std::size_t) index].expert : -1;
    }

    /// Entries that are loading or ready.
    int in_flight() const {
        int n = 0;
        for (const Entry& e : entries_)
            if (e.state != free_state) ++n;
        return n;
    }

    // ---- counters, per request -------------------------------------------------------------------------
    //
    // issued_ahead: copies issued through the pool this request; completed: their events reported done;
    // deduped: acquire() calls that found the key already in flight and issued nothing; peak: the most entries
    // held at one time; stall_ms: the main stream's measured wait on a copy event (fed by the engine from CUDA
    // event pairs, never a CPU clock).

    long long issued_ahead() const { return issued_; }
    long long completed() const { return completed_; }
    long long deduped() const { return deduped_; }
    long long released_count() const { return released_; }
    long long double_releases() const { return double_releases_; }
    int in_flight_peak() const { return peak_; }
    double stall_ms() const { return stall_ms_; }

    void add_stall_ms(double ms) {
        if (ms > 0.0) stall_ms_ += ms;
    }

    /// The request boundary: the per-request numbers go, the pool keeps its entries.
    void reset_request() {
        issued_ = completed_ = deduped_ = released_ = double_releases_ = 0;
        peak_ = in_flight();
        stall_ms_ = 0.0;
    }

    /// The invariants a host test can assert: every held entry names a real key, and no key is held twice.
    bool valid() const {
        for (int i = 0; i < (int) entries_.size(); ++i) {
            const Entry& a = entries_[(std::size_t) i];
            if (a.state == free_state) continue;
            if (a.layer < 0 || a.expert < 0) return false;
            for (int j = i + 1; j < (int) entries_.size(); ++j) {
                const Entry& b = entries_[(std::size_t) j];
                if (b.state == free_state) continue;
                if (a.layer == b.layer && a.expert == b.expert) return false;
            }
        }
        return true;
    }

private:
    enum : std::uint8_t { free_state = 0, loading = 1, ready = 2 };
    struct Entry {
        int layer = -1;
        int expert = -1;
        std::uint8_t state = free_state;
    };

    void clear_counters() {
        issued_ = completed_ = deduped_ = released_ = double_releases_ = 0;
        peak_ = in_flight();
        stall_ms_ = 0.0;
    }

    std::vector<Entry> entries_;
    std::size_t entry_bytes_ = 0;
    long long issued_ = 0;
    long long completed_ = 0;
    long long deduped_ = 0;
    long long released_ = 0;
    long long double_releases_ = 0;
    int peak_ = 0;
    double stall_ms_ = 0.0;
};

}  // namespace hyper::core
