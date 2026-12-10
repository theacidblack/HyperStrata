// src/hyper/arch/qwen4/cache/kv_host/kv_slab.hpp - the hot KV slab's size, on the host, with no card.
//
// The slab is one pool of VRAM holding one 256 MiB slab PER admitted sequence (owner order
// 2026-12-10, superseding K3's shared-pool law): kv_tier.hpp partitions it into one contiguous slot
// range a sequence (base = seq * (slots / sequences), quota = slots / sequences), and the pool is
// sized so every range is a full 256 MiB working set - four runners hold 1,024 MiB of slab, eight
// hold 2,048 MiB, never silently fewer.  The price is expert-cache room; the budget clamp and the
// refusal below say so by number instead of shrinking a sequence's range.
//
// This file holds only the arithmetic, so a host test can pin it without a card, a model or the engine:
//   * the admitted count comes from the config's concurrency (Options::batch + 1, the value --defaults
//     prints as "concurrency"), never from the batch count plus one on its own;
//   * at one sequence every byte and every index is what the old code produced (see the comment on
//     plan_slab's floor, and kv_slab_count_test.cpp for the proof);
//   * a pool that cannot give every admitted sequence one QSA call's blocks is refused by name with
//     the three numbers, never silently served to fewer sequences.
#ifndef KV_HOST_KV_SLAB_HPP
#define KV_HOST_KV_SLAB_HPP

#include <algorithm>
#include <cstddef>
#include <string>

namespace hyper {
namespace kv_host {

// The owner's concurrency cap (AGENTS.md: at most 8; model/qwen4.cpp refuses a larger run by name before
// alloc).  It is the number of arena sets, row tables and page tables the tier can hold.
inline constexpr int kSlabSequenceCap = 8;

// One sequence's slab: 256 MiB.  That is the figure the single-sequence auto path has always allocated,
// and it is several turns of a QSA selection on this model: one call selects 513 blocks, about
// 12.7 MiB at 131072 q4_0.  The pool's floor is this constant times the admitted sequences.
inline constexpr std::size_t kSlabFloorBytes = std::size_t(256) << 20;

// The slab's shape for one run.  block_bytes is one slab slot: one block of every attention layer, i.e.
// layers * slot_bytes.  per_token_all_layers is one token's KV across those same layers, so
// per_token_all_layers * max_context is the whole context's KV.  blocks_a_call is the blocks one QSA
// call must place inside a single sequence's range: qwen4::kQsaTopBlocks (512) plus the trailing block.
struct SlabShape {
    std::size_t per_token_all_layers = 0;
    int max_context = 0;
    std::size_t block_bytes = 0;
    int blocks_a_call = 0;
};

// What the card can give the pool.  spare_bytes is free VRAM less the weights' reserve, as the caller
// reads it from cudaMemGetInfo; measured false means no free figure was available and the flat floor is
// the answer (the old fallback).  pinned_bytes is an operator's exact pool size (--kv-host-mib above 1,
// or --kv-slab-mib), 0 when the pool is computed.
struct SlabBudget {
    std::size_t spare_bytes = 0;
    bool measured = false;
    bool vram_first = false;         // HYPER_KV_SLAB_VRAM_FIRST=1: the whole context's KV in VRAM
    std::size_t pinned_bytes = 0;
};

// The answer.  slab_bytes is the whole pool; quota is the slots one sequence owns (slots / sequences),
// which is what the tier builds each sequence's page table on.  needed_bytes is the whole context's KV
// for every admitted sequence - the amount the pool would hold if VRAM were free - so `clamped` says
// the pool is the budget's answer rather than the full requirement.
struct SlabPlan {
    int sequences = 1;
    std::size_t needed_bytes = 0;
    std::size_t slab_bytes = 0;
    std::size_t slots_per_layer = 0;
    std::size_t quota = 0;
    bool clamped = false;
    bool refused = false;
    std::string refusal;
};

namespace slab_detail {

inline std::string mib(std::size_t bytes) { return std::to_string((bytes + 1048575u) >> 20); }

}  // namespace slab_detail

// The admitted sequence count from the config's concurrency.  One sequence is the default and the only
// value that existed before the tier could hold more (Options::batch 0, --concurrency 1).
inline int slab_sequences(int concurrency) {
    if (concurrency < 1) return 1;
    return concurrency > kSlabSequenceCap ? kSlabSequenceCap : concurrency;
}

// Size the one pool and check that it can carry every admitted sequence.
//
// Per-sequence slabs (owner order 2026-12-10): the floor and the cap scale with the admitted
// count, so every sequence's range is a full 256 MiB working set:
//   floor_total = 256 MiB * sequences, cap = min(needed, floor_total), and
//   * pinned pool:   pinned_bytes, the operator's exact total, unchanged;
//   * no free data:  floor_total;
//   * auto:          clamp(spare/2, floor_total, cap), then never more than the spare;
//   * vram-first:    clamp(spare/2, floor_total, needed), then never more than the spare.
// Single-sequence identity holds by construction: at sequences == 1 floor_total == cap == 256 MiB,
// so the byte count, kv_slots_ and every slot index are the ones the old code produced.
inline SlabPlan plan_slab(const SlabShape& shape, const SlabBudget& budget, int concurrency) {
    SlabPlan p;
    p.sequences = slab_sequences(concurrency);
    if (concurrency > kSlabSequenceCap) {
        // Never silently serve fewer than the config asked for.
        p.refused = true;
        p.refusal = "the qwen4 KV slab admits at most " + std::to_string(kSlabSequenceCap) +
                    " sequences (the concurrency cap); this run asked for " + std::to_string(concurrency) +
                    " (--concurrency " + std::to_string(concurrency) + ")";
        return p;
    }
    const std::size_t n_seq = (std::size_t) p.sequences;
    p.needed_bytes = shape.per_token_all_layers * (std::size_t) shape.max_context * n_seq;
    // One 256 MiB slab per admitted sequence: the pool's floor and cap both scale by the count, so
    // quota (slots / sequences) is a full slab for every sequence.  The total still never exceeds
    // the whole admitted context's KV, and a short context caps below the per-sequence floor.
    const std::size_t floor_total = kSlabFloorBytes * n_seq;
    const std::size_t cap_bytes = std::min(p.needed_bytes, floor_total);

    std::size_t slab = 0;
    if (budget.pinned_bytes != 0) {
        slab = budget.pinned_bytes;
    } else if (!budget.measured) {
        slab = floor_total;
    } else if (budget.vram_first) {
        slab = std::max(budget.spare_bytes / 2, floor_total);
        if (slab > p.needed_bytes) slab = p.needed_bytes;
        if (budget.spare_bytes != 0 && slab > budget.spare_bytes) slab = budget.spare_bytes;
    } else {
        // Half the spare goes to KV and the other half stays for the expert cache: an expert miss costs
        // far more than a KV block miss while coverage is below 70% (the old trade, unchanged).
        slab = budget.spare_bytes / 2;
        if (slab < floor_total) slab = floor_total;
        if (slab > cap_bytes) slab = cap_bytes;
        // Never ask the card for more than it has free: the floor is a preference, the budget is a limit.
        if (budget.spare_bytes != 0 && slab > budget.spare_bytes) slab = budget.spare_bytes;
    }
    p.slab_bytes = slab;
    p.clamped = slab < p.needed_bytes;

    // The pool must hold one QSA call's blocks for every admitted sequence: each sequence owns a
    // contiguous range and a call may not reach outside it, so a pool that cannot give each one
    // blocks_a_call slots refuses by name.  Refusing is the point: shrinking the pool silently would
    // serve fewer sequences than the config asked for, and shrinking a sequence's range would answer
    // from blocks it does not have.
    const std::size_t block_bytes = shape.block_bytes;
    const std::size_t one_call_bytes = block_bytes * (std::size_t) shape.blocks_a_call * n_seq;
    if (block_bytes == 0 || shape.blocks_a_call < 1 || slab < one_call_bytes) {
        const std::size_t fit = block_bytes == 0
                                    ? 0
                                    : slab / (block_bytes * (std::size_t) std::max(1, shape.blocks_a_call));
        p.refused = true;
        p.refusal = "the qwen4 KV slab: " + std::to_string(p.sequences) + " sequences were asked for, they need " +
                    slab_detail::mib(one_call_bytes) + " MiB of slab for one QSA call each (" +
                    std::to_string(shape.blocks_a_call) + " blocks x " + std::to_string(block_bytes) +
                    " bytes a block), but the budget allows " + slab_detail::mib(slab) +
                    " MiB of slab; " + std::to_string(fit) +
                    " sequences fit at this budget (lower --concurrency to " + std::to_string(fit) +
                    " or raise --kv-slab-mib)";
        p.slots_per_layer = block_bytes == 0 ? 0 : slab / block_bytes;
        p.quota = p.slots_per_layer / n_seq;
        return p;
    }

    // 513 is the old floor on the slot count (one call must fit).  Since the admission check above
    // guarantees slab / block_bytes >= 513 * sequences, the max() never changes an admitted figure.
    p.slots_per_layer = std::max((std::size_t) shape.blocks_a_call, slab / block_bytes);
    p.quota = p.slots_per_layer / n_seq;
    return p;
}

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_KV_SLAB_HPP
