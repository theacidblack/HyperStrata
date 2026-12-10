// src/hyper/arch/qwen4/experts/brain/tier_plan.cpp - the one expert tier planner, as pure arithmetic.
//
// One pass answers four questions that used to have four owners: where each expert lives, how many VRAM slots
// that leaves, what batch the call runs and how much staging sits behind it.  They are answered together so a
// batch cannot take the byte a slot needed and a slot cannot take the byte the batch needed.
//
// No CUDA, no Engine, no model, no file I/O, no allocation: the caller owns the records, the output and the
// scratch index.  That is what lets the host test pin every rule without a card, and what keeps the hot path
// free of malloc and disk.
#include "experts/brain/tier_plan.hpp"

#include <algorithm>

namespace hyper::expert_brain {

namespace {

constexpr unsigned long long kMib = 1024ull * 1024ull;

// Predicted value per byte.  Bytes are the expert's own when the record carries them, else the slot size; a
// record with no byte count at all is priced as one byte so two sparse records still compare on prediction.
inline float density_of(const LiveRecord& r, unsigned long long slot_bytes) {
    unsigned long long bytes = r.bytes != 0 ? r.bytes : slot_bytes;
    if (bytes == 0) bytes = 1;
    return r.predict / (float) bytes;
}

// A capacity of -1 (or any negative) means the tier holds every expert.  Anything else is a hard count.
inline int cap_or(int slots, int n) { return slots < 0 ? n : (slots > n ? n : slots); }

// What is left of the spendable VRAM after `slots` slots are paid for.  Never underflows: a slot set larger
// than the spendable bytes leaves nothing, not a wrapped huge number.
inline unsigned long long room_after(int slots, unsigned long long disposable, unsigned long long slot_bytes) {
    unsigned long long spent = (unsigned long long) slots * slot_bytes;
    return disposable > spent ? disposable - spent : 0;
}

inline int rows_for(unsigned long long room, unsigned long long row_bytes, int cap) {
    if (row_bytes == 0) return cap < 1 ? 1 : cap;
    unsigned long long rows = room / row_bytes;
    if (rows > (unsigned long long) (cap < 0 ? 0 : cap)) rows = (unsigned long long) (cap < 1 ? 1 : cap);
    return rows < 1 ? 1 : (int) rows;
}

inline int mib_for(int batch, unsigned long long row_bytes) {
    unsigned long long bytes = (unsigned long long) (batch < 0 ? 0 : batch) * row_bytes;
    unsigned long long mib = (bytes + kMib - 1) / kMib;
    return mib > 0x7fffffffull ? 0x7fffffff : (int) mib;
}

}  // namespace

TierPlan plan_tiers(LiveRecord* rec, int n, const TierCapacity& cap, const TierFree& free, const PlanLimits& lim,
                    Move* out, int out_cap, const Scratch& scratch) {
    TierPlan plan{};
    if (rec == nullptr || n < 0) return plan;
    // The caller's index is the planner's only scratch.  Without room for every expert the pass cannot rank
    // them, so it reports itself unplanned and the caller keeps the separate subsystems instead of guessing.
    if (n > 0 && (scratch.order == nullptr || scratch.cap < n)) return plan;
    plan.planned = true;

    // Spendable VRAM: free, less the reserve, less the floor.  A negative difference is zero, never a wrap.
    const unsigned long long held = lim.reserve_bytes + lim.floor_bytes;
    const unsigned long long disposable = free.vram > held ? free.vram - held : 0;

    // Slot ceiling from the byte figures, then the physical and expert-count ceilings.  This is the whole
    // competition: the largest set of slots the card can hold right now.
    int vram_slots = lim.slot_bytes != 0 ? (int) (disposable / lim.slot_bytes) : 0;
    if (vram_slots > cap_or(cap.vram_slots, n)) vram_slots = cap_or(cap.vram_slots, n);
    if (vram_slots > n) vram_slots = n;
    if (vram_slots < 0) vram_slots = 0;

    // Rank every expert by predicted value per byte, descending; ties keep (layer, expert) ascending so the same
    // stream always lands on the same plan.  std::sort on the caller's buffer allocates nothing.
    for (int i = 0; i < n; ++i) scratch.order[i] = i;
    if (n > 1) {
        std::sort(scratch.order, scratch.order + n, [&](int a, int b) {
            const float da = density_of(rec[a], lim.slot_bytes);
            const float db = density_of(rec[b], lim.slot_bytes);
            if (da != db) return da > db;
            if (rec[a].layer != rec[b].layer) return rec[a].layer < rec[b].layer;
            return rec[a].expert < rec[b].expert;
        });
    }

    // Batch and staging decide how many slots are left, and slots decide what room the batch has.  A decode step
    // reserves its 128 rows first and fills the remaining bytes with slots; a prompt chunk takes the slots first,
    // then the largest batch that fits beside them, releasing slots until the 128-row working set is safe.
    int batch = 0;
    if (lim.decode) {
        const int need = lim.decode_batch > 0 ? lim.decode_batch : 1;
        const unsigned long long need_bytes = (unsigned long long) need * lim.row_bytes;
        while (vram_slots > 0 && room_after(vram_slots, disposable, lim.slot_bytes) < need_bytes) --vram_slots;
        const unsigned long long room = room_after(vram_slots, disposable, lim.slot_bytes);
        batch = rows_for(room, lim.row_bytes, need);
    } else {
        int b = rows_for(room_after(vram_slots, disposable, lim.slot_bytes), lim.row_bytes, lim.max_batch);
        const int floor_batch = lim.decode_batch > 0 ? lim.decode_batch : 1;
        while (vram_slots > 0 && b < floor_batch) {
            --vram_slots;
            b = rows_for(room_after(vram_slots, disposable, lim.slot_bytes), lim.row_bytes, lim.max_batch);
        }
        batch = b;
    }
    if (batch < 1) batch = 1;

    // Fill the ladder.  VRAM first from the top of the rank, then RAM from what is left, then NVMe, which is the
    // bottom and takes everyone else.  Every VRAM and RAM slot handed out is occupied by an expert, so the only
    // unspent bytes in either tier are fewer than one slot.
    int ram_slots = lim.slot_bytes != 0 ? (int) (free.ram / lim.slot_bytes) : 0;
    if (ram_slots > cap_or(cap.ram_slots, n)) ram_slots = cap_or(cap.ram_slots, n);
    if (ram_slots > n - vram_slots) ram_slots = n - vram_slots;
    if (ram_slots < 0) ram_slots = 0;

    plan.vram_slots = vram_slots;
    plan.vram_used = vram_slots;
    plan.ram_used = ram_slots;
    for (int rank = 0; rank < n; ++rank) {
        LiveRecord& r = rec[scratch.order[rank]];
        if (rank < vram_slots) r.target = Home::Vram;
        else if (rank < vram_slots + ram_slots) r.target = Home::Ram;
        else r.target = Home::Nvme;
    }
    plan.nvme_used = n - vram_slots - ram_slots;
    plan.batch = batch;
    plan.staging_mib = mib_for(batch, lim.row_bytes);

    // Moves in the same rank order, so the highest predicted value lands first.  The budget is milliseconds, not
    // a move count: each move costs its own measured fetch_ms, or the engine's 0.146 ms when the record has none.
    // A move the budget cannot pay for now stays a target change for the next pass; it is deferred, never dropped.
    plan.n_moves = 0;
    plan.n_deferred = 0;
    plan.ms_used = 0.0;
    if (out == nullptr) out_cap = 0;
    for (int rank = 0; rank < n; ++rank) {
        LiveRecord& r = rec[scratch.order[rank]];
        if (r.target == r.tier) continue;
        const double cost = r.fetch_ms > 0.0 ? r.fetch_ms : (lim.copy_ms > 0.0 ? lim.copy_ms : 0.0);
        const bool fits = cost > 0.0 && plan.ms_used + cost <= lim.ms_budget + 1e-9;
        if (!fits || plan.n_moves >= out_cap) {
            ++plan.n_deferred;
            continue;
        }
        Move& m = out[plan.n_moves++];
        m.layer = r.layer;
        m.expert = r.expert;
        m.from = r.tier;
        m.to = r.target;
        m.value = density_of(r, lim.slot_bytes);
        plan.ms_used += cost;
    }
    return plan;
}

}  // namespace hyper::expert_brain
