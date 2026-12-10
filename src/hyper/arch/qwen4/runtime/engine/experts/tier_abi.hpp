// runtime/engine/experts/tier_abi.hpp - the tier plan, the residency row and the tier-aware combine.
//
// WHY.  A decode step routes 8 experts a token, and on this rig only part of the expert table is resident, so
// the grouped path's rows come from three places: the card, a peer, or the mapped host copy.  The plan that
// says which is which is built once a layer by the first compute launch (the gate/up launch), from the
// routing ids and one device-resident residency word an expert, and then read by the down launch and by the
// combine without a round trip.  This header is the contract those three share.  It is deliberately free of
// CUDA types so a host test can hold the layout, and so the next package (mapped CPU results) codes against
// it rather than against a kernel's parameter list.
//
// THE ARM.  HYPER_QWEN4_TIER_PLAN_DEVICE: unset or an off word (0/off/no) keeps today's plan and today's
// combine, byte for byte.  Any other word arms the plan.  The name carries DEVICE because the pre-existing
// HYPER_QWEN4_TIER_PLAN (experts/brain/tier_plan.hpp, default on) already names the host tier planner; one
// variable for two meanings would make an A/B impossible.  Off by default: nothing here runs unasked.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hyper::qwen4::tier {

// The tier of one (expert, token) entry.  A tier is where the entry's down row is READ from by the combine.
inline constexpr int32_t kVram = 0;   // computed here, resident on this card
inline constexpr int32_t kPeer = 1;   // a peer's VRAM, read over the peer link
inline constexpr int32_t kCpu = 2;    // the mapped host copy, read over PCIe
inline constexpr int32_t kDone = -1;  // resolved already; the combine skips it

// The delta-update limits.  320 entries is the launch-argument array a kernel takes (2,560 bytes, inside the
// 4 KiB parameter space beside the plan pointers).  Above 256 changed entries a single span copy is cheaper
// than 4-16 bytes of parameter per change, so the split is there and the span moves in 16 KiB pieces.
inline constexpr int kMaxArgEntries = 320;             // the launch-argument array's capacity
inline constexpr int kArgUpdateMax = 256;              // changed entries at or below this travel as arguments
inline constexpr std::size_t kSpanPiece = 16u * 1024u; // a span copy's largest piece, bytes

// One entry: an expert applied to one token.  The arrays are parallel and indexed by entry.
//   ent_expert[e]  the entry's expert id, 0..n_expert-1
//   ent_tok[e]     the entry's token row in the call, 0..rows-1
//   ent_slot[e]    the entry's row index in the tier's table (its intermediate and its down row)
//   ent_tier[e]    kVram, kPeer, kCpu or kDone
//   ent_w[e]       the router's weight for this (expert, token)
// The compute launches walk entries group by group; the combine walks them in route order through route_entry.
struct PlanArgs {
    const int32_t* ids = nullptr;        ///< in: rows * n_used expert ids, token-major then pick order
    const float* wts = nullptr;          ///< in: rows * n_used weights, the same order as ids
    const int32_t* residency = nullptr;  ///< in: n_expert words, this layer's share of the residency row
    int32_t* ent_expert = nullptr;       ///< out: count entries
    int32_t* ent_tok = nullptr;          ///< out: count entries
    int32_t* ent_slot = nullptr;         ///< out: count entries
    int32_t* ent_tier = nullptr;         ///< out: count entries
    float* ent_w = nullptr;              ///< out: count entries
    int32_t* route_entry = nullptr;      ///< out: rows * n_used entry indices, token-major then pick order
    int32_t* group = nullptr;            ///< out: n_groups expert ids, ascending
    int32_t* group_start = nullptr;      ///< out: n_groups + 1, group_start[g] is group g's first entry
    int32_t* count = nullptr;            ///< out: 1 word, the entry count
    int rows = 0;                        ///< the call's tokens
    int n_used = 0;                      ///< experts a token routes to
    int n_expert = 0;                    ///< the expert table's width
};

// The combine's input.  `vram` is indexed by the entry's slot, `mapped` and `peer` too; `shared` is the
// shared expert's row for the token, or null.  `shared_w` scales it exactly as the caller's path does.
struct CombineArgs {
    const float* vram = nullptr;          ///< the card's entry rows, ent_slot[e] * n_embd an entry
    const float* mapped = nullptr;        ///< the mapped host rows, the same indexing; null when none
    const float* peer = nullptr;          ///< the peer's rows, the same indexing; null when none
    const int32_t* ent_tok = nullptr;     ///< ent_tok[e]
    const int32_t* ent_slot = nullptr;    ///< ent_slot[e]
    const int32_t* ent_tier = nullptr;    ///< ent_tier[e]
    const float* ent_w = nullptr;         ///< ent_w[e]
    const int32_t* route_entry = nullptr; ///< rows * n_used entry indices, route order
    const int32_t* count = nullptr;       ///< the plan's entry count
    const float* shared = nullptr;        ///< the shared expert's row for the token, or null
    float* acc = nullptr;                 ///< in/out: rows * n_embd; each entry ADDS to its token's row
    int rows = 0;                         ///< the call's tokens
    int n_used = 0;                       ///< experts a token
    int n_embd = 0;                       ///< the hidden width
    float shared_w = 0.0f;                ///< the shared row's weight (ignored when shared is null)
};

// The delta decision for one step's residency row.  Pure host arithmetic: a test drives it with no card.
// Three forms, chosen in this order:
//   none      nothing changed (n_arg == 0, span_len == 0)
//   arguments n_arg <= kArgUpdateMax changed entries travel in the launch, index and value each
//   span      otherwise one contiguous span [span_at, span_at + span_len) moves as <= kSpanPiece pieces
struct Delta {
    bool arg = false;        ///< true: the changed entries travel in the launch (span_len is 0)
    int n_arg = 0;           ///< the changed entries, 0..kArgUpdateMax
    int32_t arg_index[kMaxArgEntries];  ///< the changed indices, ascending, n_arg of them
    int32_t arg_value[kMaxArgEntries];  ///< their new values, parallel to arg_index
    int span_at = 0;         ///< false when span_len is 0: the span's first index
    int span_len = 0;        ///< the span's length in entries (a plain copy when the change is dense)
};

// Compare the shadow copy with the next state.  `n` is the table's width in words (layers * n_expert for the
// whole table, or one layer's share).  A change that covers more than kArgUpdateMax entries is a span: its
// first and last change bound the copy, which the caller moves in kSpanPiece pieces.
inline Delta plan_delta(const int32_t* shadow, const int32_t* next, int n) {
    Delta d{};
    int first = -1, last = -1, changed = 0;
    for (int i = 0; i < n; ++i) {
        if (shadow[i] == next[i]) continue;
        if (first < 0) first = i;
        last = i;
        if (changed < kMaxArgEntries) {
            d.arg_index[changed] = i;
            d.arg_value[changed] = next[i];
        }
        ++changed;
    }
    if (changed == 0) return d;
    if (changed <= kArgUpdateMax) {
        d.arg = true;
        d.n_arg = changed;
        return d;
    }
    d.span_at = first;
    d.span_len = last - first + 1;
    return d;
}

// Fold a delta into the shadow only after the device accepted it, so the next compare sees the truth.  The
// arguments are the new values; a span reads them from `next` (the caller's copy of what it sent).
inline void apply_delta(int32_t* shadow, const int32_t* next, const Delta& d) {
    if (d.arg)
        for (int i = 0; i < d.n_arg; ++i) shadow[d.arg_index[i]] = d.arg_value[i];
    else
        for (int i = 0; i < d.span_len; ++i) shadow[d.span_at + i] = next[d.span_at + i];
}

// The arm, read once for the process.  A run cannot change it and a fresh process is a fresh A/B.
inline bool armed() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_TIER_PLAN_DEVICE");
        if (v == nullptr || v[0] == '\0') return true;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

// ---- the device side (kernels/misc/kernels.cu), declared here as the one public surface ----

// Build the plan on the card: one launch, one block, a thread a routed (expert, token).  Writes every out field of
// `a` (see PlanArgs) and nothing else.  False with nothing launched when the shape is outside the contract
// (null pointers, rows or n_used <= 0, rows * n_used above 1024: the plan is one block, a decode step's
// routing is at most 16 * 8 entries).
bool tier_plan_build(const PlanArgs& a, void* stream);

// The tier-aware combine: one launch; four columns a thread; every entry adds to its token's row in route
// order, each row read from wherever its tier left it, then the shared expert's row when given.
void tier_combine(const CombineArgs& a, void* stream);

// Apply a launch-argument delta to the device residency row (one small launch, no copy).
void tier_residency_apply(const int32_t* index, const int32_t* value, int n, int32_t* row, void* stream);

}  // namespace hyper::qwen4::tier
