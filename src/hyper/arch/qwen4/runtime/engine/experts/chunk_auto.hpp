// src/hyper/arch/qwen4/runtime/engine/experts/chunk_auto.hpp - the prompt chunk's size from the memory budget.
//
// Property: a prompt chunk bigger than the VRAM it may use does not read faster, it evicts the expert cache
// and re-uploads it.  The shipped chunk is a fixed --prompt-batch (1024); a card whose free VRAM plus the
// cache slots it may lend cannot hold that chunk's buffers plus the stream ring should choose a smaller one,
// and a card with room should choose a larger one.  The rule is pure so a host test pins it without a card:
// the engine only supplies a free-VRAM probe, the per-token buffer bytes, the ring bytes and the cache's
// borrowable slots, and receives the chunk and the loan it must give back after the prompt.
#pragma once

#include <cstddef>
#include <cstdlib>

namespace hyper {
namespace qwen4 {

// The candidates, smallest first: the bisection below assumes this order.  256 is the floor a chunk may take
// (below it the per-layer launch cost dominates), 2048 the ceiling the fixed default can reach without a
// second prompt buffer.
inline constexpr int kChunkCandidates[] = {256, 512, 1024, 2048};
inline constexpr int kChunkCandidateCount = (int) (sizeof(kChunkCandidates) / sizeof(kChunkCandidates[0]));

// Today's chunk, the value --prompt-batch has with no flag.  The fallback returns this, never 0.
inline constexpr int kChunkDefault = 1024;

// The arm, off by default.  HYPER_QWEN4_CHUNK_AUTO=1 enables it; every other value, unset included, leaves
// the fixed --prompt-batch path byte for byte.  This is the compiled constant --defaults prints.
// (Remediation 2026-12-10: this read true while the comment said off; with ~100 MiB free at load the rule
// picks the 256 floor chunk and lends expert-cache slots to the stream ring - a slower prefill by design.)
inline constexpr bool kChunkAutoDefault = false;

// The hard reserve kept free of the chunk's budget: about the 8 GB lane's 1/32, and above the 180-200 MiB the
// engine's recorded launches and library workspaces took in a first request.  Named once; the policy and the
// startup line read it, so the reserve can never be two numbers.
inline constexpr int kChunkReserveMiB = 256;

// How much of the borrowable expert-cache set a prompt may lend for its stream ring.  90% leaves the call's
// own resident experts and a tenth of the borrowable set in place, so a lend can never empty the cache the
// routing under the prompt is still reading.
inline constexpr int kChunkLendPercent = 90;

inline constexpr size_t kChunkMiB = size_t(1) << 20;

inline bool chunk_auto_on() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CHUNK_AUTO");
        return !v || !*v ? kChunkAutoDefault : (v[0] == '1' && v[1] == '\0');
    }();
    return on;
}

// The cache slots a prompt may borrow: every resident slot the current call's routing does not need.  A slot a
// call routes to is excluded before any cap is taken, so the lend never evicts it.
inline size_t chunk_borrowable_slots(int cached_slots, int needed_slots) {
    if (cached_slots <= 0 || needed_slots >= cached_slots) return 0;
    return (size_t) (cached_slots - (needed_slots > 0 ? needed_slots : 0));
}

// The cap on the borrowable set, 90% of it by default.  Rounded down: the cap can only shrink the lend.
inline size_t chunk_lend_cap_slots(size_t borrowable_slots) {
    return borrowable_slots * (size_t) kChunkLendPercent / 100u;
}

// What the engine hands the rule.  row_bytes is the scratch a token of the chunk takes; ring_bytes is the
// stream ring's staging buffer.  They share one budget: cost(chunk) = chunk * row_bytes + ring_bytes, never
// two separate allowances.
struct ChunkAutoInput {
    size_t free_bytes = 0;    // cudaMemGetInfo's free VRAM at the decision
    size_t total_bytes = 0;   // its total, for the nonsense test
    size_t row_bytes = 0;     // the chunk's buffers, a token
    size_t ring_bytes = 0;    // the stream ring, a chunk
    size_t slot_bytes = 0;    // one expert-cache slot, for turning a loan into slots
    int cached_slots = 0;     // the expert cache as it stands
    int needed_slots = 0;     // slots the current call's routing needs
};

struct ChunkAutoDecision {
    int chunk = kChunkDefault;
    size_t budget_bytes = 0;   // what the chosen chunk costs (buffers + ring)
    size_t lend_bytes = 0;     // the part of it borrowed from the expert cache
    int lend_slots = 0;        // lend_bytes in slots, rounded up, never above the cap
    size_t reserve_bytes = kChunkReserveMiB * kChunkMiB;   // left free, never spent
    bool fallback = false;     // the probe failed; today's chunk stands
    const char* reason = "";   // one machine-readable reason
};

inline size_t chunk_cost_bytes(int chunk, const ChunkAutoInput& in) {
    return (size_t) chunk * in.row_bytes + in.ring_bytes;
}

// The largest candidate whose buffers plus ring fit the free VRAM above the reserve plus the lend cap.
// Bisection over kChunkCandidates; a budget below the smallest candidate still returns 256 (never 0, never a
// crash) with the reserve kept free: the loan stops at the cap, so the reserve is not spent to reach it.
inline ChunkAutoDecision choose_prompt_chunk(const ChunkAutoInput& in) {
    ChunkAutoDecision d;
    d.reserve_bytes = (size_t) kChunkReserveMiB * kChunkMiB;
    // A probe that failed, returned 0, or claimed more than the card owns is nonsense: today's chunk and a
    // reason, never a silent zero.
    if (in.total_bytes == 0 || in.free_bytes == 0 || in.free_bytes > in.total_bytes) {
        d.chunk = kChunkDefault;
        d.fallback = true;
        d.reason = "free-VRAM probe nonsense";
        return d;
    }
    const size_t own = in.free_bytes > d.reserve_bytes ? in.free_bytes - d.reserve_bytes : 0;
    const size_t borrowable = chunk_borrowable_slots(in.cached_slots, in.needed_slots);
    const size_t cap_slots = chunk_lend_cap_slots(borrowable);
    const size_t cap_bytes = in.slot_bytes > 0 ? cap_slots * in.slot_bytes : 0;
    const size_t budget = own + cap_bytes;

    int lo = 0, hi = kChunkCandidateCount, best = -1;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (chunk_cost_bytes(kChunkCandidates[mid], in) <= budget) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    d.chunk = best >= 0 ? kChunkCandidates[best] : kChunkCandidates[0];
    d.budget_bytes = chunk_cost_bytes(d.chunk, in);
    size_t lend = d.budget_bytes > own ? d.budget_bytes - own : 0;
    if (lend > cap_bytes) lend = cap_bytes;   // the reserve and the cap both stand
    d.lend_bytes = lend;
    if (in.slot_bytes > 0 && lend > 0) {
        const size_t slots = (lend + in.slot_bytes - 1) / in.slot_bytes;
        d.lend_slots = (int) (slots > cap_slots ? cap_slots : slots);
    }
    d.reason = best >= 0 ? "fits the budget" : "below the smallest candidate, the floor stands";
    return d;
}

// The loan's book: every lent slot is given back after the prompt, on the success path and on every abort,
// so the refill count equals the lend count.  Kept pure so the equality is a property, not a hope.
struct ChunkLendLedger {
    int lent = 0;
    int refilled = 0;
    void lend(int slots) { lent += slots < 0 ? 0 : slots; }
    void refill(int slots) { refilled += slots < 0 ? 0 : slots; }
    bool balanced() const { return lent == refilled; }
    int outstanding() const { return lent - refilled; }
};

}  // namespace qwen4
}  // namespace hyper
