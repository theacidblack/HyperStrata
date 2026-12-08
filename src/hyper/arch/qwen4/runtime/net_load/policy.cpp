// runtime/net_load/policy.cpp - see policy.hpp.
//
// One pass of pure arithmetic.  Every subtraction is guarded so a measured value
// the hardware reports that is smaller than expected degrades to zero instead of
// wrapping; every share is clamped to what the model can use.  The policy never
// asks an operator: it reads the card, the host and the model and returns the
// distribution the engine should use.
//
// The order of the decision is the order the constraints bind: the dense floor is
// placed first and is never taken, the KV is placed next (VRAM if it fits, else the
// host), then the expert VRAM cache, and last the RAM pool that turns the expert
// predictor on.  A reason names the one constraint that stopped the next share
// from growing.
#include "runtime/net_load/policy.hpp"

namespace hyper::net_load {
namespace {

// 1024 MiB is the margin held back from host RAM so the OS, the page cache and the
// engine's own scratch are never pushed to swap; 512 MiB is the floor on a small
// host, where 1024 MiB would starve the pool entirely.
constexpr unsigned long long kRamMarginMib = 1024;
constexpr unsigned long long kRamMarginFloorMib = 512;

// When the KV cannot stay in VRAM, a fixed 16 MiB slab holds the selected set the
// decode step reads; the rest of the context lives in the host arena.
constexpr unsigned long long kKvSlabMib = 16;

// The measured fast prefill size; the larger row count is used only when the whole
// routed set is already on the card and the batch has nothing to wait on.
constexpr int kPromptBatch = 1024;
constexpr int kPromptBatchRoom = 2048;

// Under memory pressure, a smaller decode batch keeps the working set inside the
// smaller VRAM window; 64 rows is the shipped floor on this engine.
constexpr int kDecodeBatch = 128;
constexpr int kDecodeBatchTight = 64;

// The reference rig measures 200 us a layer; one 100 us step buys one layer of
// lookahead, which is why the full pool lands on depth 2.
constexpr unsigned long long kLayerUs = 200;

// True when a + b + c fits inside total without wrapping.  Bails before each add
// so an input larger than total can never subtract into a wrap.
bool within(unsigned long long total, unsigned long long a, unsigned long long b,
            unsigned long long c) {
    if (a > total) return false;
    unsigned long long t = total - a;
    if (b > t) return false;
    t -= b;
    return c <= t;
}

unsigned long long min_u64(unsigned long long a, unsigned long long b) {
    return a < b ? a : b;
}

unsigned long long ram_margin(unsigned long long ram_avail) {
    const unsigned long long full = kRamMarginMib * kMib;
    const unsigned long long floor = kRamMarginFloorMib * kMib;
    if (ram_avail < full * 2ull) return floor;
    return full;
}

}  // namespace

unsigned long long clamp_u64(unsigned long long v, unsigned long long lo,
                             unsigned long long hi) {
    // An inverted range is a caller bug; returning lo is the only value inside it
    // and keeps the result deterministic rather than undefined.
    if (lo > hi) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

int reserve_mib(unsigned long long vram_total) {
    // Unknown capacity keeps the smallest fixed reserve; pretending a big card is
    // small is safe, the other way is not.
    if (vram_total == 0) return 128;

    const unsigned long long mib = vram_total / kMib;
    if (mib >= 16384) {
        // 16 GiB and up: about 1/24 of the card, a full GiB on a 24 GiB card.
        return static_cast<int>(clamp_u64(mib / 24ull, 512ull, 1024ull));
    }
    if (mib >= 8192) {
        // 8..16 GiB: 256..384 MiB.
        return static_cast<int>(clamp_u64(mib / 32ull, 256ull, 384ull));
    }
    // Small cards: leave 128..192 MiB, never a fraction of the card that matters.
    return static_cast<int>(clamp_u64(mib / 32ull, 128ull, 192ull));
}

int expert_prefetch_depth(unsigned long long expert_bytes,
                          unsigned long long layer_us_est) {
    // Nothing to prefetch when there is no pool of bytes to draw from.
    if (expert_bytes == 0) return 0;
    // No layer clock: take the maximum lookahead rather than refusing to guess.
    if (layer_us_est == 0) return 4;
    // One 100 us step a layer, at least two layers of lookahead, at most four.
    return static_cast<int>(clamp_u64(layer_us_est / 100ull, 2ull, 4ull));
}

Plan plan_memory(const Hardware& hw, const ModelNeeds& needs) {
    Plan plan;
    plan.prompt_batch = kPromptBatch;
    plan.decode_batch = kDecodeBatch;
    plan.heat_map = true;
    plan.reason = "";

    const unsigned long long reserve_bytes =
        static_cast<unsigned long long>(reserve_mib(hw.vram_total)) * kMib;

    // The dense floor is never taken.  With an unknown total the policy cannot
    // refuse; with a known one, a floor that cannot fit even with the reserve is
    // an honest "does not fit" and every movable share stays zero.
    bool dense_fits = true;
    if (hw.vram_total != 0) dense_fits = within(hw.vram_total, needs.dense_bytes, 0, reserve_bytes);
    if (!dense_fits) {
        plan.vram_reserve_mib = reserve_mib(hw.vram_total);
        plan.reason = "does not fit";
        return plan;
    }

    plan.vram_reserve_mib = reserve_mib(hw.vram_total);

    // Does the whole KV fit in VRAM beside the dense floor and the reserve?  If it
    // does, it stays resident; if not, only the selected slab stays and the whole
    // context moves to the host arena.
    bool kv_in_vram = true;
    if (hw.vram_total != 0)
        kv_in_vram = within(hw.vram_total, needs.dense_bytes, needs.kv_bytes, reserve_bytes);

    unsigned long long kv_host = 0;
    unsigned long long kv_vram = needs.kv_bytes;
    if (!kv_in_vram) {
        kv_vram = kKvSlabMib * kMib;
        kv_host = needs.kv_bytes;
    }

    // VRAM experts: what is left after the dense floor, the reserve and the KV
    // slab.  vram_free is the free bytes at the decision; cap it at the total so a
    // stale or optimistic reading cannot overcommit the card.  Never subtract into
    // a wrap.
    unsigned long long free_bytes = hw.vram_free != 0 ? hw.vram_free : hw.vram_total;
    if (hw.vram_total != 0 && free_bytes > hw.vram_total) free_bytes = hw.vram_total;
    unsigned long long vram_experts = 0;
    if (free_bytes > reserve_bytes) {
        unsigned long long left = free_bytes - reserve_bytes;
        if (left > kv_vram) {
            left -= kv_vram;
            if (left > needs.dense_bytes) vram_experts = left - needs.dense_bytes;
        }
    }
    if (vram_experts > needs.expert_bytes) vram_experts = needs.expert_bytes;
    plan.vram_experts = vram_experts;

    // Host RAM: a margin stays back, the KV is served first when it is on the host
    // (correctness), and the expert pool takes what remains.
    const unsigned long long ram_avail =
        hw.ram_avail != 0 ? hw.ram_avail : hw.ram_total;
    const unsigned long long margin = ram_margin(ram_avail);
    const unsigned long long usable = ram_avail > margin ? ram_avail - margin : 0;

    unsigned long long ram_experts = 0;
    if (!kv_in_vram) {
        kv_host = min_u64(needs.kv_bytes, usable);
        const unsigned long long after_kv = usable - kv_host;
        ram_experts = min_u64(needs.expert_bytes, after_kv);
    } else {
        ram_experts = min_u64(needs.expert_bytes, usable);
    }
    plan.kv_host = kv_host;
    plan.ram_experts = ram_experts;

    // Prefetch follows the pool that exists: the expert pool when it is on, else
    // the host KV arena.  Nothing to prefetch only when neither is present.
    if (ram_experts > 0) {
        plan.expert_prefetch_depth =
            expert_prefetch_depth(ram_experts, kLayerUs);
    } else if (kv_host > 0) {
        plan.expert_prefetch_depth =
            expert_prefetch_depth(needs.kv_bytes, kLayerUs);
    } else {
        plan.expert_prefetch_depth = 0;
    }

    // A tighter decode batch keeps a smaller VRAM window; the larger prefill batch
    // is safe only when the routed set is fully resident.
    if (vram_experts >= needs.expert_bytes && needs.expert_bytes > 0) {
        plan.prompt_batch = kPromptBatchRoom;
    }
    if (kv_host > 0) plan.decode_batch = kDecodeBatchTight;

    // The one binding constraint, in the order the shares were placed.
    if (needs.expert_bytes > 0 && vram_experts >= needs.expert_bytes) {
        plan.reason = "experts fit in VRAM";
    } else if (kv_host > 0 && ram_experts > 0) {
        plan.reason = "experts stream from disk: RAM bound";
    } else if (kv_host > 0) {
        plan.reason = "kv on host: RAM bound";
    } else if (ram_experts == 0) {
        plan.reason = "no ram pool";
    } else if (ram_experts >= needs.expert_bytes) {
        plan.reason = "full ram pool";
    } else {
        plan.reason = "ram pool bound by RAM";
    }

    return plan;
}

}  // namespace hyper::net_load
