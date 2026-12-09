// src/hyper/arch/qwen4/attention/qsa/tier.cpp - the Qwen4 indexer cache split's plan, host only.
//
// The arithmetic is in the header's types; this file is the one place that decides the split from a
// budget.  It allocates nothing and touches no device: the caller reads the plan and sizes its own host
// tier and VRAM ring.
//
// The three raw tiers fill in order: the VRAM ring (at least one QSA window), the pinned host arena, the
// NVMe spill.  A short host or NVMe budget is not a refusal; it only leaves rows unbacked, which is a
// restore-speed cost, not a correctness one, because a raw key is read once when its block is pooled.
//
// The figures below are one sequence's.  A raw key belongs to a (sequence, layer, position), so the store
// keeps one ring window and one arena pages set for every sequence that binds, each sized from the same
// budgets: `ram_budget_bytes` is the arena of one sequence, and a run with N sequences holds N of them.
// The caller that sizes its store from this plan must pass a budget it is willing to spend per sequence.
#include "tier.hpp"

namespace hyper::qwen4 {

int ring_rows(const IdxPlan& p) {
    return p.ok ? p.raw_ring_rows : 0;
}

const char* idx_plan_refuse_name(const IdxPlan& p) {
    return p.ok ? nullptr : (p.refuse ? p.refuse : "refused");
}

IdxPlan plan(int max_ctx, int layers, int ratio, int fmt_bytes_per_key, size_t vram_budget_bytes,
             size_t ram_budget_bytes, size_t nvme_budget_bytes) {
    IdxPlan p;
    if (max_ctx < 0) {
        p.refuse = "max_ctx";
        return p;
    }
    if (layers <= 0) {
        p.refuse = "layers";
        return p;
    }
    if (ratio < 1) {
        p.refuse = "ratio";
        return p;
    }
    if (fmt_bytes_per_key <= 0) {
        p.refuse = "key_bytes";
        return p;
    }

    p.n_ctx = max_ctx;
    p.layers = layers;
    p.ratio = ratio;
    p.key_bytes = fmt_bytes_per_key;

    const size_t layers_s = (size_t) layers;
    const size_t key_s = (size_t) fmt_bytes_per_key;
    const size_t row_cost = layers_s * key_s;  // bytes of one raw row across every layer
    const int64_t blocks = ((int64_t) max_ctx + ratio - 1) / ratio;

    p.window_rows = ratio * kQsaTopBlocks;
    p.raw_host_bytes = layers_s * (size_t) max_ctx * key_s;
    p.pooled_vram_bytes = layers_s * (size_t) blocks * key_s;

    // An empty context has nothing to keep.
    if (max_ctx == 0) {
        p.ok = true;
        return p;
    }

    // The minimum ring covers one QSA window, or the whole context when the context is shorter than a
    // window (a small context fits at once, so all of it is resident).
    int min_ring = p.window_rows;
    if (min_ring > max_ctx) min_ring = max_ctx;
    const size_t min_ring_bytes = layers_s * (size_t) min_ring * key_s;

    // The budget must hold the pooled keys plus one window ring before anything else can be planned.
    if (vram_budget_bytes < p.pooled_vram_bytes + min_ring_bytes) {
        p.refuse = "vram_budget";
        return p;
    }

    // Tier 1: grow the ring with the VRAM budget, never past the whole raw set.
    const size_t ring_budget = vram_budget_bytes - p.pooled_vram_bytes;
    size_t ring = ring_budget / row_cost;
    if (ring > (size_t) max_ctx) ring = (size_t) max_ctx;
    if (ring < (size_t) min_ring) ring = (size_t) min_ring;
    p.raw_ring_rows = (int) ring;
    p.raw_ring_bytes = layers_s * ring * key_s;

    // Tier 2: the pinned host arena takes the rows the ring no longer holds, up to its budget.  One arena
    // a sequence: the store repeats this share for every sequence it opens, so N sequences hold N of them.
    size_t remaining = (size_t) max_ctx - ring;
    size_t ram_rows = ram_budget_bytes / row_cost;
    if (ram_rows > remaining) ram_rows = remaining;
    remaining -= ram_rows;
    p.raw_ram_rows = (int) ram_rows;
    p.raw_ram_bytes = layers_s * ram_rows * key_s;

    // Tier 3: the NVMe spill takes what the arena cannot, up to its budget.  Anything past both is
    // unbacked: the store may still accept those rows and serve them from the ring before they age out.
    size_t nvme_rows = nvme_budget_bytes / row_cost;
    if (nvme_rows > remaining) nvme_rows = remaining;
    remaining -= nvme_rows;
    p.raw_nvme_rows = (int) nvme_rows;
    p.raw_nvme_bytes = layers_s * nvme_rows * key_s;
    p.raw_unbacked_bytes = layers_s * remaining * key_s;

    p.crops = (max_ctx + p.raw_ring_rows - 1) / p.raw_ring_rows;
    p.ok = true;
    return p;
}

}  // namespace hyper::qwen4
