// runtime/net_load/executor.hpp - the net-load system's hands: it runs the brain's move list.
//
// The owner's design (2026-12-09): one planner decides (experts/brain/tier_plan.hpp, plan_tiers()),
// and this executor only carries that list out - load to VRAM, evict, demote to RAM, spill to NVMe -
// inside the call's byte and millisecond budget.  It never chooses a tier and never invents a move;
// what is not paid for this call stays queued, in the planner's order, for the next call.  The KPI
// the whole system is judged by is the expert hit rate (hit_rate.hpp).
//
// The bytes themselves are copied by the engine's existing paths (experts/stage_copy.cpp, the
// follower in runtime/engine/experts.cpp).  CopyPort is that path as an interface, so every rule
// below runs on the host with no card, no model and no file.
//
// Rules, enforced here:
//   - never block the step: a move that cannot be paid for or was refused is left for the next
//     call, and the call returns what it did;
//   - the order is the planner's list: a move that cannot be paid for now holds back its
//     successors, so no cheaper move ever overtakes a higher-value one;
//   - one expert is in one tier: a queued move applies only while its record still sits at `from`,
//     and the record's `tier` is written only when the copy lands;
//   - an eviction frees its slot before a promotion uses it: a promotion into a full tier first
//     drains the earliest queued move the planner listed out of that tier, then applies;
//   - an NVMe spill happens only when the planner listed one.  The executor never spills to make
//     room, because which bytes leave the card is a decision, and decisions are the brain's.
//
// The records are the planner's own LiveRecord array, flat as the engine keeps them:
// index = layer * experts + expert.  The planner writes `target`; this file writes `tier` when a
// copy lands, so the two fields differ exactly while a move is still queued.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_EXECUTOR_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_EXECUTOR_HPP_

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "experts/brain/tier_plan.hpp"

namespace hyper::net_load {

using expert_brain::Home;
using expert_brain::LiveRecord;
using expert_brain::Move;
using expert_brain::TierCapacity;

/// The engine's copy path, one expert at a time.  The engine implementation maps (layer, expert,
/// from, to) onto its own copy: a resident RAM slot to a VRAM slot, a file read to a slot, a slot
/// write back to the host pool, or an NVMe append.  False means the path refused (no slot to write,
/// no pool entry, a failed read); the executor leaves that move queued and stops the walk.
class CopyPort {
public:
    virtual ~CopyPort() = default;
    /// Copy one move.  On true, `bytes` is what moved and `ms` is what it cost; both are reported
    /// by the path, never estimated here, so the budget is spent on measured cost.
    ///
    /// `placed` is where the bytes actually landed, which is not always `m.to`: the engine carries a
    /// brain Preload to VRAM with a host pool claim, so that move lands in RAM.  The path writes the
    /// real Home here; the executor records that tier, not the request.  A port that does not write it
    /// (a legacy impl or a null pointer) leaves the caller's own fallback in place, which is `m.to`.
    virtual bool apply(const Move& m, unsigned long long* bytes, double* ms, Home* placed = nullptr) = 0;
};

/// What one call may spend.  A zero byte budget or a non-positive millisecond budget means that
/// bound is unbounded for this call; the planner normally fills both from PlanLimits.
struct ExecLimits {
    unsigned long long byte_budget = 0;
    double ms_budget = 0.0;
    TierCapacity slots;               // physical slots a tier holds; a negative value is unbounded
    unsigned long long slot_bytes = 0;  // one expert's bytes when its record carries none
    double copy_ms = 0.0;             // one move's predicted cost when its record measured none
};

/// What the call did, and where the queue stands after it.
struct ExecResult {
    int completed = 0;        // moves applied this call, in list order
    int deferred = 0;         // moves left for the next call, still in order
    int refused = 0;          // the copy path said no; that move and its successors stayed queued
    int stale = 0;            // the record had already left `from`; the move was dropped, not applied
    int evictions_first = 0;  // promotions served by draining a listed eviction ahead of them
    int queued = 0;           // moves queued after the call, including ones enqueued this call
    unsigned long long bytes_moved = 0;
    double ms_used = 0.0;
    int vram_used = 0;        // experts in each tier after the call, the by-tier answer
    int ram_used = 0;
    int nvme_used = 0;
};

/// The default arm: the executor runs.  HYPER_QWEN4_NETLOAD_EXEC=0 (off/no) makes the hands idle and
/// the moves stay queued, so the planner and the counter can be observed without any copy.  This one
/// constant is the compiled default; runtime/cli/defaults.hpp prints it.
inline constexpr bool kEnvNetloadExecDefault = true;

/// Read the arm once per process, the same idiom as tier_plan_on(): a run cannot change it and a
/// per-step call must not read the environment.
inline bool netload_exec_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_NETLOAD_EXEC");
        if (v == nullptr || v[0] == '\0') return kEnvNetloadExecDefault;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

/// One queue, one engine lane.  open() allocates once; execute() never allocates and never blocks.
class Executor {
public:
    /// The moves a lane may keep queued.  A full queue is reported (deferred, not dropped) rather
    /// than grown: the planner re-prices a move it sees again, so nothing is lost by waiting.
    static constexpr int kQueueCap = 256;

    /// Size the queue and the expert layout.  `experts` is one layer's expert count, so a record's
    /// index is layer * experts + expert.  Opening again reprocesses nothing and clears the queue.
    void open(int experts, int cap = kQueueCap);

    bool opened() const { return experts_ > 0; }
    bool enabled() const { return netload_exec_on(); }

    /// Take the planner's list for this call and execute as much of it as the budget pays for.
    /// rec[0..n_rec) is the planner's flat record array; a move whose index is outside it is
    /// dropped as stale.  The queue is kept across calls, so a move deferred here runs next time.
    ExecResult execute(const Move* moves, int n_moves, LiveRecord* rec, int n_rec, const ExecLimits& lim,
                       CopyPort& port);

    /// Count the tiers as they stand now, once, before the first execute().  The planner's records
    /// are the truth; this only starts the slot accounting from them, since the executor is the
    /// one component that moves an expert afterwards.
    void seed(const LiveRecord* rec, int n_rec);

    int queued() const { return static_cast<int>(queue_.size()); }
    int queued_capacity() const { return cap_; }
    int used(Home h) const { return used_[static_cast<int>(h)]; }
    /// Drop the queue (a cache resize or a freeze invalidates every pending move).  The tier counts
    /// are kept; seed() after a resize.
    void clear_queue() { queue_.clear(); }

private:
    struct QMove {
        Move move;
        bool done = false;  // applied this call; compacted away at the end
    };

    int index_of(const Move& m) const { return m.layer * experts_ + m.expert; }
    bool valid(int idx, int n_rec) const { return idx >= 0 && idx < n_rec; }
    int find_queued(int layer, int expert) const;
    int first_leaving(Home tier, int skip) const;
    // 1 copied, 0 resolved without a copy (already at target, or stale), -1 not this call.
    int apply_one(int pos, LiveRecord* rec, int n_rec, const ExecLimits& lim, CopyPort& port, ExecResult& r);
    void compact();

    std::vector<QMove> queue_;
    int cap_ = 0;
    int experts_ = 0;
    int used_[3] = {0, 0, 0};  // by Home: Nvme, Ram, Vram
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_EXECUTOR_HPP_
