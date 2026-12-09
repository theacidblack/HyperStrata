// src/hyper/arch/qwen4/attention/qsa/tier.hpp - host plan for the Qwen4 indexer cache split.
//
// The indexer cache has two halves with different read patterns.  The pooled block keys are read every
// token by the score kernel, so they stay resident in VRAM for the whole context.  The raw per-token keys
// are written once and reread only when a block is pooled, so they live in a small VRAM ring plus a
// pinned host arena, with a cold spill on NVMe when the host arena fills.
//
// This file is pure bookkeeping: no card, no CUDA, no allocation.  It says how many rows each half of
// the raw store gets at a context, in a format, over a layer count, and whether a VRAM budget can hold
// the resident half.
//
// One layer's raw array is `n_ctx` keys; its pooled array is `ceil(n_ctx / ratio)` keys.  A key is
// qsa_key_bytes(kQsaDim, fmt) wide: q4_0 72, q8_0 136, f16 256 for the 128-wide indexer key.  Both arrays
// use the same per-key width, so the format scales every byte figure by the same factor.
//
// The three raw tiers fill in order: the VRAM ring first (one QSA window minimum, grown with the VRAM
// budget), then the pinned host arena with `ram_budget_bytes`, then the NVMe spill with
// `nvme_budget_bytes`.  A raw key is appended once and read once when its four-row block is pooled, so a
// tier that is short only costs a re-read or a loss of restore speed, never a wrong answer - the plan
// therefore refuses only when the pooled keys plus one ring do not fit VRAM.
#pragma once

#include <cstddef>
#include <cstdint>

#include "../qwen4_qsa.hpp"

namespace hyper::qwen4 {

/// The indexer cache's VRAM split.  `ok` false means the budget could not hold the resident half; the
/// named `refuse` says which figure failed.  `raw_host_bytes` is the full raw key set; `raw_ring_bytes`,
/// `raw_ram_bytes` and `raw_nvme_bytes` are the three tiers the store keeps, and `raw_unbacked_bytes` is
/// the part no tier holds when the RAM and NVMe budgets run out.  `crops` is how many times the ring's
/// contents must be replaced to walk the whole context (ceil(n_ctx / ring)), a bookkeeping count.
struct IdxPlan {
    size_t raw_host_bytes = 0;      ///< the full raw key set: layers * n_ctx * key_bytes
    size_t raw_ring_bytes = 0;      ///< the VRAM ring: layers * raw_ring_rows * key_bytes
    size_t raw_ram_bytes = 0;       ///< the pinned host arena: layers * raw_ram_rows * key_bytes
    size_t raw_nvme_bytes = 0;      ///< the NVMe spill: layers * raw_nvme_rows * key_bytes
    size_t raw_unbacked_bytes = 0;  ///< rows no tier holds: layers * unbacked rows * key_bytes
    size_t pooled_vram_bytes = 0;   ///< the pooled block keys kept in VRAM: layers * blocks * key_bytes
    int crops = 0;                  ///< ring rotations over the context: ceil(n_ctx / ring), 0 when empty

    // Bookkeeping the caller reads back through ring_rows() and idx_plan_refuse_name().
    int n_ctx = 0;         ///< the context the plan was built for
    int layers = 0;        ///< QSA layers covered
    int ratio = 0;         ///< compress_ratios: tokens a pooled key
    int key_bytes = 0;     ///< bytes of one indexer key in the chosen format
    int window_rows = 0;   ///< one QSA window in raw rows: kQsaTopBlocks * ratio (2048 at the shipped ratio)
    int raw_ring_rows = 0; ///< recent raw rows kept in VRAM, one layer
    int raw_ram_rows = 0;  ///< raw rows kept in the host arena, one layer
    int raw_nvme_rows = 0; ///< raw rows spilled to NVMe, one layer
    bool ok = false;
    const char* refuse = nullptr;  ///< the named reason `ok` is false, else nullptr
};

/// The recent raw rows that stay in VRAM for one layer.  0 for an empty or refused plan, else at least one
/// QSA window (kQsaTopBlocks * ratio rows) and never more than the context.
int ring_rows(const IdxPlan& p);

/// The refusal name, or nullptr when the plan is usable.
const char* idx_plan_refuse_name(const IdxPlan& p);

/// Plan the split for `max_ctx` tokens over `layers` QSA layers at `ratio` tokens a pooled key, a key
/// `fmt_bytes_per_key` wide, with a VRAM budget of `vram_budget_bytes` for the resident half, a pinned
/// host budget of `ram_budget_bytes` for the warm arena and `nvme_budget_bytes` for the cold spill.
///
/// The pooled keys always take their full bytes.  The raw ring starts at one QSA window and grows with the
/// VRAM budget up to the whole raw set; the remaining rows go to the host arena up to the RAM budget and
/// then to NVMe up to the NVMe budget, and any rows past both are reported in raw_unbacked_bytes.  A bad
/// argument is refused by name (max_ctx, layers, ratio, key_bytes); a VRAM budget that cannot hold the
/// pooled keys plus one window ring is refused as vram_budget.  A short RAM or NVMe budget is never a
/// refusal: it only moves rows into the tier below.
IdxPlan plan(int max_ctx, int layers, int ratio, int fmt_bytes_per_key, size_t vram_budget_bytes,
             size_t ram_budget_bytes = 0, size_t nvme_budget_bytes = 0);

}  // namespace hyper::qwen4
