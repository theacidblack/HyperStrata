// src/hyper/arch/qwen4/experts/brain/tier_plan.hpp - the one expert tier planner.
//
// The owner's design (2026-12-09): the expert tier manager is ONE planner, not five subsystems.  One pass over
// the live expert records decides, together and from the same byte figures, where each expert lives (VRAM, host
// RAM or NVMe), how many VRAM slots that leaves, the batch this call runs and the staging MiB behind it.  The
// separate decisions are what let one of them spend the byte another needed.
//
// This file is the decision only: no CUDA, no Engine, no model, no file I/O, no allocation.  The caller owns the
// records, the output array and the scratch index; the function is a pure read of those and a pure write to the
// records' `target` field, the move list and the returned TierPlan.  That keeps it host-testable and keeps the
// hot path free of malloc and of disk.
//
// The rule is competition, not thresholding: VRAM is filled by descending predicted value density until no slot
// is left, then RAM, then NVMe.  An expert is promoted before the router asks because his record already carries
// a predicted next use (see note_use / note_idle).
//
// HYPER_QWEN4_TIER_PLAN=0 restores today's separate behaviour: the engine keeps calling tiers/conductor/preload
// and cache_size, which stay compiled and reachable in their own files.  The compiled default lives in
// kEnvTierPlanDefault alone so the parser, --defaults and this planner can never disagree.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_TIER_PLAN_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_TIER_PLAN_HPP

#include <cstddef>
#include <cstdlib>
#include <cstring>

// The compiled default lives once, in runtime/cli/defaults.hpp.
namespace hyper::cli {
extern const bool kEnvTierPlanDefault;
}  // namespace hyper::cli

namespace hyper::expert_brain {

/// Where one routed expert lives.  Ordered cheap-to-move first so a comparison is also a rank: an expert is
/// moved up by a larger Home and down by a smaller one.
enum class Home : unsigned char { Nvme = 0, Ram = 1, Vram = 2 };

inline const char* home_name(Home h) {
    return h == Home::Vram ? "vram" : (h == Home::Ram ? "ram" : "nvme");
}

/// One expert's live session record, updated in place every token by the caller.
///
/// `tier` is where the expert is now; `target` is where the newest pass wants him.  They differ only until the
/// move list executes, so the next pass can see an unpaid move and price it again.  `predict` is the predicted
/// next-use weight in [0, 1] (the currency every move is ranked by); `fetch_ms` is the measured cost of moving
/// this expert, so the planner can honour a millisecond budget instead of a move count.  Nothing here touches a
/// file: persistence of heat lives in heat_map.cpp, deliberately off the hot path.
struct LiveRecord {
    int layer = 0;
    int expert = 0;
    Home tier = Home::Nvme;          // where the expert is now
    Home target = Home::Nvme;        // where the planner wants him (set by plan_tiers)
    unsigned long long last_use = 0; // engine tick of the last routing hit
    unsigned int uses = 0;           // routing hits since the record was created
    unsigned long long bytes = 0;    // this expert's bytes; 0 means use PlanLimits::slot_bytes
    double fetch_ms = 0.0;           // measured cost to move him; <= 0 means the planner default
    float predict = 0.0f;            // predicted next use, 0..1
};

/// A routing hit: one more use, the tick moves, and the prediction rises toward certainty.
/// alpha is the EWMA weight of the newest evidence (a quarter by default, the conductor's scale).
inline void note_use(LiveRecord& r, unsigned long long tick, float alpha = 0.25f) {
    ++r.uses;
    r.last_use = tick;
    float a = alpha < 0.f ? 0.f : (alpha > 1.f ? 1.f : alpha);
    r.predict += a * (1.f - r.predict);
    if (r.predict > 1.f) r.predict = 1.f;
}

/// A token that did not route him: the prediction fades by `keep` (0..1).  A cold expert's value then falls
/// below a hot one's and the next pass demotes him without a second rule.
inline void note_idle(LiveRecord& r, float keep = 0.98f) {
    float k = keep < 0.f ? 0.f : (keep > 1.f ? 1.f : keep);
    r.predict *= k;
}

/// Physical slot ceilings, one row a tier.  A negative value means the tier holds every expert (NVMe is the
/// bottom of the ladder and normally unbounded).  The free-byte figures below still bind: capacity is what the
/// hardware could hold, free bytes are what is left to spend now.
struct TierCapacity {
    int vram_slots = -1;
    int ram_slots = -1;
    int nvme_slots = -1;
};

/// What each tier has free at the moment of the decision.  A zero means the caller could not measure it and is
/// read as "no room", never as free.
struct TierFree {
    unsigned long long vram = 0;
    unsigned long long ram = 0;
    unsigned long long nvme = 0;
};

/// The planner's numbers.  reserve is the VRAM kept from CUDA/the display; floor is the minimum that must stay
/// free after anything the planner spends, so a staging buffer is never squeezed to zero by a slot.  slot_bytes
/// is one expert slot and row_bytes is one batch row's staging scratch (2048 hidden values twice, 16 KiB).
struct PlanLimits {
    unsigned long long reserve_bytes = 0;  // "reserve": VRAM never spent, CUDA/display/scratch growth
    unsigned long long floor_bytes = 0;    // "floor": VRAM that must remain free after the planner spends
    unsigned long long slot_bytes = 0;     // one expert slot; 0 disables slot planning
    unsigned long long row_bytes = 0;      // one batch row's staging scratch; 0 disables batch planning
    int max_batch = 1024;                  // the largest a prompt chunk runs (policy.cpp's prompt batch)
    int decode_batch = 128;                // a decode step's rows (policy.cpp's decode batch)
    bool decode = false;                   // this call is a decode step, so the batch floor is decode_batch
    double ms_budget = 0.0;                // copy milliseconds this call may spend; <= 0 plans no move
    double copy_ms = 0.146;                // measured cost of one expert move, the budget's unit
    double ms_deadline = 0.0;              // reserved: the decider's own cost bound, unused by this pass
};

/// One planned expert move, highest value first in the list.
struct Move {
    int layer = 0;
    int expert = 0;
    Home from = Home::Nvme;
    Home to = Home::Nvme;
    float value = 0.f;  // predicted value per byte, the rank
};

/// The planner's answer for one call.
struct TierPlan {
    bool planned = false;      // false: no scratch, the caller keeps today's separate behaviour
    int vram_slots = 0;        // slots the byte figures allowed this pass
    int vram_used = 0;         // slots actually occupied (never less than min(n, vram_slots))
    int ram_used = 0;          // host pool slots occupied
    int nvme_used = 0;         // experts left on disk
    int batch = 0;             // rows this call runs
    int staging_mib = 0;       // staging the batch needs, rounding up
    int n_moves = 0;           // moves in the list, within the budget
    int n_deferred = 0;        // target changes the budget could not pay for this call
    double ms_used = 0.0;      // the copy milliseconds the listed moves cost
};

/// Caller-owned scratch: one int per expert, allocated once by the caller.  The planner never allocates, so a
/// missing or short buffer is reported (planned == false) instead of being grown behind the caller's back.
struct Scratch {
    int* order = nullptr;
    int cap = 0;
};

/// The entry point.  Pure: reads rec[0..n), cap, free, lim and scratch; writes rec[i].target, out[0..out_cap)
/// and the result.  Never allocates, never reads the clock or the environment.
///
/// Tier assignment: rank every expert by predicted value per byte (predict / bytes) descending, ties by (layer,
/// expert) ascending, then fill VRAM slots, then RAM slots, then NVMe.  Because the rank covers every expert and
/// the slot count is min(capacity, n, bytes that fit), every allocated slot is occupied and any expert left below
/// VRAM exists only because every slot above him was taken.  Hence no idle slot while a below-tier expert exists;
/// the only unspent VRAM is less than one slot.
///
/// Batch: the largest batch whose staging fits in what the slots left of the spendable VRAM, capped by max_batch
/// and, when peel_to_floor runs, not below decode_batch (slots are released until the floor fits).  A decode step
/// reserves its 128 rows first and fills the remaining bytes with slots; if even 128 rows do not fit it runs what
/// does.  staging_mib is ceil(batch * row_bytes / MiB).
///
/// Moves: the ordered rank is walked once; every expert whose target differs from his current tier is a move, in
/// descending value order, until the accumulated fetch cost would pass lim.ms_budget.  The rest are counted in
/// n_deferred and stay on the list for the next call, never dropped.
TierPlan plan_tiers(LiveRecord* rec, int n, const TierCapacity& cap, const TierFree& free, const PlanLimits& lim,
                    Move* out, int out_cap, const Scratch& scratch);

/// The compiled default, in one place: the planner is on, so the engine uses one pass instead of the five
/// separate subsystems.  Kept in runtime/cli/defaults.hpp.
/// Read the arm once per process.  HYPER_QWEN4_TIER_PLAN=0 (or off/no) is the control: the engine keeps today's
/// separate behaviour and this file is not called.  Unset or empty keeps the compiled default.
inline bool tier_plan_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_TIER_PLAN");
        if (v == nullptr || v[0] == '\0') return hyper::cli::kEnvTierPlanDefault;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_TIER_PLAN_HPP
