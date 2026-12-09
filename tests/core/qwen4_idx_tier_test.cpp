// tests/core/qwen4_idx_tier_test.cpp - the Qwen4 indexer cache split's host plan.
//
// The pooled block keys stay in VRAM and are read every token; the raw per-token keys live in a host tier
// with a small VRAM ring.  The dangerous parts are the byte arithmetic and the refusals: the pooled figure
// must be layers * blocks * key bytes, the ring must hold at least one QSA window, a budget that cannot
// hold the pooled keys plus one ring must refuse by name rather than plan a short ring, and a bigger
// context must never cost fewer bytes.  These are pinned at both shipped contexts, in all three formats,
// on plain host arithmetic: no card, no model, no CUDA, no I/O.
#include "../lib/check.hpp"
#include "attention/qsa/tier.hpp"

#include <cstdint>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::qwen4::IdxPlan;
using hyper::qwen4::kQsaDim;
using hyper::qwen4::kQsaTopBlocks;
using hyper::qwen4::QsaCacheFmt;
using hyper::qwen4::idx_plan_refuse_name;
using hyper::qwen4::plan;
using hyper::qwen4::qsa_key_bytes;
using hyper::qwen4::ring_rows;

constexpr int kLayers = 11;
constexpr int kRatio = 4;
constexpr size_t kBudgetFull = (size_t) 1 << 40;  // more than any context needs: the ring holds it all

struct Fmt {
    QsaCacheFmt fmt;
    const char* name;
    int key_bytes;
};

// The three formats and the per-key widths the header's qsa_key_bytes produces for a 128-wide key.
const Fmt kFmts[3] = {
    {QsaCacheFmt::kQ4_0, "q4_0", 72},
    {QsaCacheFmt::kQ8_0, "q8_0", 136},
    {QsaCacheFmt::kF16, "f16", 256},
};

// Case 1: the per-key widths the plan is built on match the real layout, and the header agrees.
void test_key_bytes() {
    check_eq(kQsaDim, 128, "key bytes: the indexer key is 128 wide");
    for (int i = 0; i < 3; ++i) {
        check_eq(qsa_key_bytes(kQsaDim, kFmts[i].fmt), kFmts[i].key_bytes, "key bytes: header matches the table");
    }
}

// Case 2: at both contexts and all three formats, the plan's byte figures are the real layout's.
void test_byte_table() {
    const int contexts[2] = {131072, 1048576};
    for (int c = 0; c < 2; ++c) {
        const int ctx = contexts[c];
        const int64_t blocks = ((int64_t) ctx + kRatio - 1) / kRatio;
        for (int f = 0; f < 3; ++f) {
            const size_t kb = (size_t) kFmts[f].key_bytes;
            const IdxPlan p = plan(ctx, kLayers, kRatio, kFmts[f].key_bytes, kBudgetFull);

            check(p.ok, "table: a full budget is planned");
            check(idx_plan_refuse_name(p) == nullptr, "table: a planned split has no refusal");
            check_eq((long long) p.raw_host_bytes,
                     (long long) (size_t) kLayers * (size_t) ctx * kb,
                     "table: raw host bytes = layers * n_ctx * key_bytes");
            check_eq((long long) p.pooled_vram_bytes,
                     (long long) (size_t) kLayers * (size_t) blocks * kb,
                     "table: pooled VRAM bytes = layers * blocks * key_bytes");
            check_eq(p.key_bytes, kFmts[f].key_bytes, "table: the plan carries the key width");
            check_eq(p.layers, kLayers, "table: the plan carries the layer count");
        }
    }
}

// Case 3: the ring covers at least one QSA window and never leaves the context.
void test_ring_covers_window() {
    const int contexts[2] = {131072, 1048576};
    const int window = kRatio * kQsaTopBlocks;  // 2048 raw rows: the whole top-2048 token window
    check_eq(window, 4 * kQsaTopBlocks, "ring: a window is 4 * kQsaTopBlocks rows");
    for (int c = 0; c < 2; ++c) {
        const IdxPlan p = plan(contexts[c], kLayers, kRatio, kFmts[0].key_bytes, kBudgetFull);
        check(p.ok, "ring: planned");
        check_eq(p.window_rows, window, "ring: the plan names the window rows");
        check(ring_rows(p) >= window, "ring: the ring covers a window");
        check(ring_rows(p) <= contexts[c], "ring: the ring stays inside the context");
        check_eq((long long) p.raw_ring_bytes,
                 (long long) (size_t) kLayers * (size_t) ring_rows(p) * (size_t) p.key_bytes,
                 "ring: ring bytes = layers * ring rows * key bytes");
        check(p.crops >= 1, "ring: a full context takes at least one crop");
    }
}

// Case 4: a budget that fits exactly the pooled keys plus one window plans a window-sized ring; one byte
// less refuses by name.  This is the boundary the caller relies on.
void test_budget_boundary() {
    const int ctx = 131072;
    const size_t kb = (size_t) kFmts[0].key_bytes;
    const size_t blocks = (size_t) (ctx / kRatio);
    const size_t pooled = (size_t) kLayers * blocks * kb;
    const size_t window = (size_t) (kRatio * kQsaTopBlocks);
    const size_t window_ring = (size_t) kLayers * window * kb;

    const IdxPlan fits = plan(ctx, kLayers, kRatio, kFmts[0].key_bytes, pooled + window_ring);
    check(fits.ok, "boundary: exactly pooled + one ring is accepted");
    check_eq(ring_rows(fits), (int) window, "boundary: the ring is exactly one window");
    check_eq(fits.crops, ctx / (int) window, "boundary: crops = n_ctx / one window");

    const IdxPlan short_by_one = plan(ctx, kLayers, kRatio, kFmts[0].key_bytes, pooled + window_ring - 1);
    check(!short_by_one.ok, "boundary: one byte short is refused");
    check_eq((long long) ring_rows(short_by_one), 0, "boundary: a refused plan has no ring");
    check(short_by_one.refuse != nullptr, "boundary: a refused plan names its reason");
    check(idx_plan_refuse_name(short_by_one) != nullptr &&
              std::string(idx_plan_refuse_name(short_by_one)) == "vram_budget",
          "boundary: the refusal names the VRAM budget");

    // Zero budget and a budget below the pooled keys alone both refuse.
    check(!plan(ctx, kLayers, kRatio, kFmts[0].key_bytes, 0).ok, "boundary: zero budget is refused");
    check(!plan(ctx, kLayers, kRatio, kFmts[0].key_bytes, pooled).ok, "boundary: pooled alone is refused");
}

// Case 5: bigger context, never fewer bytes.  Both halves grow monotonically.
void test_monotone() {
    for (int f = 0; f < 3; ++f) {
        const IdxPlan small = plan(131072, kLayers, kRatio, kFmts[f].key_bytes, kBudgetFull);
        const IdxPlan big = plan(1048576, kLayers, kRatio, kFmts[f].key_bytes, kBudgetFull);
        check(big.raw_host_bytes >= small.raw_host_bytes, "monotone: raw host bytes grow with context");
        check(big.pooled_vram_bytes >= small.pooled_vram_bytes, "monotone: pooled VRAM bytes grow with context");
        check(ring_rows(big) >= ring_rows(small), "monotone: the ring never shrinks with context");
    }
}

// Case 6: each bad argument is refused by its own name and yields no ring.
void test_bad_args() {
    struct Bad {
        int ctx, layers, ratio, kb;
        const char* name;
    };
    const Bad cases[4] = {
        {-1, kLayers, kRatio, 72, "max_ctx"},
        {131072, 0, kRatio, 72, "layers"},
        {131072, kLayers, 0, 72, "ratio"},
        {131072, kLayers, kRatio, 0, "key_bytes"},
    };
    for (int i = 0; i < 4; ++i) {
        const IdxPlan p = plan(cases[i].ctx, cases[i].layers, cases[i].ratio, cases[i].kb, kBudgetFull);
        check(!p.ok, "bad args: refused");
        check_eq(ring_rows(p), 0, "bad args: no ring");
        check(p.refuse != nullptr && std::string(p.refuse) == cases[i].name, "bad args: the refusal names the field");
    }
}

// Case 7: an empty context plans cleanly and costs nothing.
void test_empty_context() {
    const IdxPlan p = plan(0, kLayers, kRatio, 72, 0);
    check(p.ok, "empty: a zero context is planned, not refused");
    check_eq((long long) p.raw_host_bytes, 0, "empty: no raw host bytes");
    check_eq((long long) p.pooled_vram_bytes, 0, "empty: no pooled bytes");
    check_eq((long long) p.raw_ring_bytes, 0, "empty: no ring bytes");
    check_eq(p.crops, 0, "empty: no crops");
    check_eq(ring_rows(p), 0, "empty: no ring rows");
}

}  // namespace

int main() {
    test_key_bytes();
    test_byte_table();
    test_ring_covers_window();
    test_budget_boundary();
    test_monotone();
    test_bad_args();
    test_empty_context();
    return hyper::test::report("qwen4_idx_tier_test");
}
