// src/hyper/arch/qwen4/cache/kv_host/prefetch.hpp - the host KV tier's lookahead prefetch scheduler.
//
// BasinKV (PolyStrata commit 654eab8) keeps the authoritative KV in pinned host RAM and a small window on
// the card, and it issues the next selection's block copies on a background stream while the current token
// computes (the OasisKV lookahead).  This is the host half of that idea for this engine, written as pure
// bookkeeping so it can be tested with no card: given the block ids a QSA selection names and a VRAM
// staging capacity of N blocks, it decides which blocks to prefetch, in what order, which resident block
// each new fetch evicts, and which needed block is not resident yet.
//
// It holds no bytes and touches no device.  The caller owns the staging area and the copies; this class only
// answers: what to fetch now (fetch, oldest request first), what to evict to make room (evict, oldest
// resident first), and, at attention time, which selected blocks are here (ready) and which are not (late).
// A late block is reported, never treated as present: the caller reads it from host or fetches it now, so a
// block needed before its prefetch lands can never be silently read from a stale slab row.
//
// Residency is an LRU list, oldest first.  A prefetch of an already resident block is a no-op (a block is
// never fetched twice), and a block already in flight is not queued again.  Eviction is deterministic: the
// oldest resident block loses its slot, ties broken by insertion order.  A duplicate id in one selection is
// counted once.
#ifndef KV_HOST_PREFETCH_HPP
#define KV_HOST_PREFETCH_HPP

#include <cstddef>
#include <vector>

namespace hyper {
namespace kv_host {

// One block lookup: O(N).  The staging window is small (a slab of blocks, not a context), so the list walk
// is cheaper than a map and keeps the class allocation-free after construction.
class PrefetchScheduler {
public:
    // What a prefetch call issues.  fetch: blocks to copy into staging now, in issue order.  evict: resident
    // blocks whose slot is reused by a fetch, oldest first.  A block that could not be placed (capacity 0, or
    // every slot still in flight) is simply not in either list: the caller's own claim path still serves it.
    struct Plan {
        std::vector<int> fetch;
        std::vector<int> evict;
    };

    // What a need call finds.  ready: selected blocks resident in staging (touched as used, LRU order moved to
    // newest).  late: selected blocks that are not resident, whether in flight or never fetched; the caller
    // must serve these from host and never read a stale slab row.
    struct Need {
        std::vector<int> ready;
        std::vector<int> late;
    };

    // capacity: how many blocks the VRAM staging area holds (>= 0; 0 fetches nothing and every need is late).
    explicit PrefetchScheduler(int capacity) : capacity_(capacity > 0 ? capacity : 0) {}

    int capacity() const { return capacity_; }
    int resident_count() const { return static_cast<int>(resident_.size()); }
    int pending_count() const { return static_cast<int>(pending_.size()); }

    bool resident(int block) const { return resident_index(block) >= 0; }
    bool pending(int block) const { return contains(pending_, block); }

    // Resident blocks, oldest first.  The tail is the most recently used.
    const std::vector<int>& order() const { return resident_; }

    // Schedule a prefetch of `n` selected block ids.  A block already resident or pending is skipped, so a
    // re-selected block is never fetched twice.  A new block claims a staging slot; when the area is full the
    // oldest resident block is evicted and named in the plan.  Ids < 0 are ignored.
    Plan prefetch(const int* blocks, int n) {
        Plan plan;
        for (int i = 0; i < n; ++i) {
            const int b = blocks[i];
            if (b < 0) continue;
            if (resident(b) || pending(b)) continue;
            // Make room.  A pending block already reserved its slot, so only resident blocks are victims.
            while (static_cast<int>(resident_.size()) + static_cast<int>(pending_.size()) >= capacity_ &&
                   !resident_.empty()) {
                plan.evict.push_back(resident_.front());
                resident_.erase(resident_.begin());
            }
            if (static_cast<int>(resident_.size()) + static_cast<int>(pending_.size()) >= capacity_) continue;
            pending_.push_back(b);
            plan.fetch.push_back(b);
        }
        return plan;
    }
    Plan prefetch(const std::vector<int>& blocks) { return prefetch(blocks.data(), static_cast<int>(blocks.size())); }

    // A prefetched block landed in staging: move it from in-flight to resident (newest).  Landing a resident
    // block is a no-op; landing an unknown block still installs it, so a caller that fetched outside the
    // scheduler stays consistent.  If the area is unexpectedly full, the oldest resident block is dropped.
    void land(int block) {
        if (block < 0 || capacity_ <= 0) return;
        if (resident(block)) {
            remove(pending_, block);
            return;
        }
        remove(pending_, block);
        while (static_cast<int>(resident_.size()) >= capacity_ && !resident_.empty())
            resident_.erase(resident_.begin());
        resident_.push_back(block);
    }

    // Install every in-flight block, in issue order.
    void land_all() {
        std::vector<int> in_flight;
        in_flight.swap(pending_);
        for (int b : in_flight) land(b);
    }

    // Resolve a selection at attention time: report which blocks are resident now and which are not.  A late
    // block is never silently read; the caller serves it from host or reports it.  Duplicates count once.
    Need need(const int* blocks, int n) {
        Need out;
        for (int i = 0; i < n; ++i) {
            const int b = blocks[i];
            if (b < 0) continue;
            const int r = resident_index(b);
            if (r >= 0) {
                // Touch: move to the newest end so the LRU evicts the coldest block first.
                if (r != static_cast<int>(resident_.size()) - 1) {
                    resident_.erase(resident_.begin() + r);
                    resident_.push_back(b);
                }
                if (!contains(out.ready, b)) out.ready.push_back(b);
            } else if (!contains(out.late, b)) {
                out.late.push_back(b);
            }
        }
        return out;
    }
    Need need(const std::vector<int>& blocks) { return need(blocks.data(), static_cast<int>(blocks.size())); }

    void reset() {
        resident_.clear();
        pending_.clear();
    }

private:
    static bool contains(const std::vector<int>& v, int b) {
        for (int x : v)
            if (x == b) return true;
        return false;
    }
    static void remove(std::vector<int>& v, int b) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (v[i] == b) {
                v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
    }
    int resident_index(int block) const {
        for (std::size_t i = 0; i < resident_.size(); ++i)
            if (resident_[i] == block) return static_cast<int>(i);
        return -1;
    }

    int capacity_;
    std::vector<int> resident_;  // oldest first
    std::vector<int> pending_;   // in flight, issue order
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_PREFETCH_HPP
