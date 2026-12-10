// runtime/net_load/executor.cpp - see executor.hpp.
//
// The walk is the whole design: the planner's order, one pass, a budget that stops the pass rather
// than skipping an entry, and a slot dependency that may pull one listed eviction forward.  Anything
// the pass did not reach stays in the queue in the same order, so the next call continues it.
#include "runtime/net_load/executor.hpp"

namespace hyper::net_load {
namespace {

int tier_cap(const TierCapacity& c, Home h) {
    switch (h) {
        case Home::Vram: return c.vram_slots;
        case Home::Ram: return c.ram_slots;
        default: return c.nvme_slots;
    }
}

bool tier_full(const TierCapacity& c, int used, Home h) {
    const int cap = tier_cap(c, h);
    return cap >= 0 && used >= cap;   // a negative cap means the tier holds every expert
}

unsigned long long move_bytes(const LiveRecord& r, const ExecLimits& lim) {
    return r.bytes != 0 ? r.bytes : lim.slot_bytes;
}

// The record's measured cost wins; the limit's default is only for a record the engine never timed.
double move_ms(const LiveRecord& r, const ExecLimits& lim) {
    return r.fetch_ms > 0.0 ? r.fetch_ms : lim.copy_ms;
}

int home_index(Home h) { return static_cast<int>(h); }

}  // namespace

void Executor::open(int experts, int cap) {
    experts_ = experts > 0 ? experts : 0;
    cap_ = cap > 0 ? cap : 0;
    queue_.clear();
    queue_.reserve(static_cast<std::size_t>(cap_));
    used_[0] = used_[1] = used_[2] = 0;
}

void Executor::seed(const LiveRecord* rec, int n_rec) {
    used_[0] = used_[1] = used_[2] = 0;
    if (rec == nullptr) return;
    for (int i = 0; i < n_rec; ++i) ++used_[home_index(rec[i].tier)];
}

int Executor::find_queued(int layer, int expert) const {
    for (int k = 0; k < static_cast<int>(queue_.size()); ++k) {
        if (queue_[static_cast<std::size_t>(k)].done) continue;
        const Move& m = queue_[static_cast<std::size_t>(k)].move;
        if (m.layer == layer && m.expert == expert) return k;
    }
    return -1;
}

// The earliest queued move the planner listed that takes an expert out of `tier`.  Only a listed
// move is used: the executor never chooses an expert to give up, it only reorders two moves the
// planner already asked for, so an eviction frees the slot a promotion is about to take.
int Executor::first_leaving(Home tier, int skip) const {
    for (int k = 0; k < static_cast<int>(queue_.size()); ++k) {
        if (k == skip) continue;
        const QMove& q = queue_[static_cast<std::size_t>(k)];
        if (q.done) continue;
        if (q.move.from == tier && q.move.to != tier) return k;
    }
    return -1;
}

// 1: copied and the record moved.  0: the entry left the queue without a copy (already at target,
// or the record no longer sat at `from`).  -1: not this call (budget, a full tier, a refusal); the
// entry stays queued and the caller stops the walk, which is what keeps the order.
int Executor::apply_one(int pos, LiveRecord* rec, int n_rec, const ExecLimits& lim, CopyPort& port,
                        ExecResult& r) {
    QMove& q = queue_[static_cast<std::size_t>(pos)];
    const Move m = q.move;
    const int idx = index_of(m);
    if (!valid(idx, n_rec)) {
        q.done = true;
        ++r.stale;
        return 0;
    }
    LiveRecord& at = rec[idx];
    if (at.tier == m.to) {   // the record already sits where the plan wanted: nothing to copy
        q.done = true;
        ++r.stale;
        return 0;
    }
    if (at.tier != m.from) {  // the record moved under the plan; the next pass re-prices it
        q.done = true;
        ++r.stale;
        return 0;
    }
    if (lim.byte_budget != 0 && r.bytes_moved + move_bytes(at, lim) > lim.byte_budget) return -1;
    if (lim.ms_budget > 0.0 && r.ms_used + move_ms(at, lim) > lim.ms_budget) return -1;

    unsigned long long bytes = 0;
    double ms = 0.0;
    Home placed = m.to;   // a path that reports nothing leaves the request as the record's answer
    if (!port.apply(m, &bytes, &ms, &placed)) {
        ++r.refused;   // the copy path refused; a hardware failure is not a plan failure
        return -1;
    }
    // The record follows the slot the path actually filled, not the tier the planner asked for.  A brain
    // Preload to VRAM carried by a host pool claim is a Ram expert, and saying Vram here is what made the
    // next tick re-ask for the same move (adaptive-systems-audit, F1).
    at.tier = placed;
    if (used_[home_index(m.from)] > 0) --used_[home_index(m.from)];
    ++used_[home_index(placed)];
    q.done = true;
    ++r.completed;
    r.bytes_moved += bytes;
    r.ms_used += ms;
    return 1;
}

void Executor::compact() {
    std::size_t w = 0;
    for (std::size_t k = 0; k < queue_.size(); ++k)
        if (!queue_[k].done) queue_[w++] = queue_[k];
    queue_.resize(w);
}

ExecResult Executor::execute(const Move* moves, int n_moves, LiveRecord* rec, int n_rec, const ExecLimits& lim,
                             CopyPort& port) {
    ExecResult r{};
    if (!opened()) {
        r.deferred = n_moves > 0 ? n_moves : 0;
        r.queued = queued();
        return r;
    }
    // The arm off leaves the hands idle: no queue, no copy, and the report says the moves wait.
    // Reading it here means a control run sees the planner's list and the counter and copies nothing.
    if (!netload_exec_on()) {
        r.deferred = n_moves > 0 ? n_moves : 0;
        r.queued = queued();
        return r;
    }

    // Enqueue this call's list behind whatever is still waiting.  An expert already queued keeps
    // his place and takes the newest plan, because the newer pass saw more evidence than the older
    // one; a second entry for one expert would let him travel to two tiers.
    int overflow = 0;
    for (int i = 0; i < n_moves; ++i) {
        const Move& m = moves[i];
        if (!valid(index_of(m), n_rec)) {
            ++r.stale;
            continue;
        }
        const int q = find_queued(m.layer, m.expert);
        if (q >= 0) {
            queue_[static_cast<std::size_t>(q)].move = m;
            queue_[static_cast<std::size_t>(q)].done = false;
            continue;
        }
        if (static_cast<int>(queue_.size()) >= cap_) {
            ++overflow;
            continue;
        }
        QMove e{};
        e.move = m;
        queue_.push_back(e);
    }

    int k = 0;
    while (k < static_cast<int>(queue_.size())) {
        if (queue_[static_cast<std::size_t>(k)].done) {
            ++k;
            continue;
        }
        const Move m = queue_[static_cast<std::size_t>(k)].move;
        const int idx = index_of(m);
        if (!valid(idx, n_rec) || rec[idx].tier != m.from) {
            queue_[static_cast<std::size_t>(k)].done = true;
            ++r.stale;
            ++k;
            continue;
        }
        // A promotion needs a slot.  If the tier is full, the slot comes from the earliest listed
        // move out of that tier: the eviction is applied now, before the promotion, which is the
        // rule that an expert is never in two tiers and a slot is never used twice.
        if (tier_full(lim.slots, used_[home_index(m.to)], m.to)) {
            const int e = first_leaving(m.to, k);
            if (e < 0) break;   // no listed way to free a slot: the promotion waits in order
            const int got = apply_one(e, rec, n_rec, lim, port, r);
            if (got < 0) break;
            if (got > 0) ++r.evictions_first;
            continue;           // do not advance: the promotion may apply now
        }
        if (apply_one(k, rec, n_rec, lim, port, r) < 0) break;
        ++k;
    }

    compact();
    r.queued = queued();
    r.deferred = r.queued + overflow;
    r.vram_used = used_[home_index(Home::Vram)];
    r.ram_used = used_[home_index(Home::Ram)];
    r.nvme_used = used_[home_index(Home::Nvme)];
    return r;
}

}  // namespace hyper::net_load
