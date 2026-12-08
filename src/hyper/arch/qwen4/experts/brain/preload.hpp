// src/hyper/arch/qwen4/experts/brain/preload.hpp - the multi-layer expert preload planner, as pure logic.
//
// The engine today predicts one MoE layer ahead: it runs the next layer's router gate on the current layer's
// input, then loads the top-k.  This module generalises that to several layers, chooses which experts to have
// resident, and accounts for what the cache already holds.  It is the decision layer only: no CUDA, no Engine,
// no model, no file I/O and no allocation.  The caller supplies every array it reads and the output array it
// writes, so a replay test can feed the same views twice and pin every Pick bit for bit.
//
// The value of a candidate is a prediction, not a measurement:
//
//   row_sum(layer, expert, row) = sum of that expert's scores among the row's candidates, capped at 1.0
//   layer_sum(layer, expert)    = sum over the layer's rows of row_sum, still capped per row
//   raw(layer, expert)          = sum of layer_sum over every view of that layer
//   value(layer, expert)        = raw * proximity_weight(distance),
//                                 distance = the nearest MoE layer count the key was predicted at (1 = next)
//
// proximity_weight(d) = 1 / d is the whole distance model, and the only place distance enters a value.  The
// mass of a key is priced once, at the deadline it is first needed by: a key predicted at distance 1 and
// again at distance 2 is not paid twice at two weights, it carries its whole mass at the near weight.  So a
// deeper candidate of equal raw value can never outrank a nearer one, not even when both appear in several
// views, because the near key's weight is strictly larger (1/d is strictly decreasing) before the tie-break.
// It is a fixed law rather than a tuned constant: the weight of a deadline is one over its distance.
//
// A candidate the engine already holds is not a copy worth making.  The default plan skips it (the pinned
// law: a resident expert is never planned).  The discounted plan (`PlanParams`,
// ResidentPolicy::Discount) keeps it in the plan at kResidentDiscount of its value instead, so a held expert
// that is still wanted keeps its place ahead of a far stranger without asking the copy lane for anything.
// The discount is a policy constant, not a measurement.
//
// Ties are broken by (distance, layer, expert), all ascending, so the plan is a strict total order and a
// replay is deterministic: same views and same params => the same Pick array, field for field.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_PRELOAD_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_PRELOAD_HPP

#include <cstddef>

namespace hyper::expert_brain {

/// The proximity weight: a key one layer ahead is worth its whole predicted mass, a key d layers ahead is
/// worth 1/d of it.  Why: a copy's useful deadline is one layer of slack per unit of distance, so a
/// prediction two layers out has twice as long to be overtaken by a fresher prediction; charging it half
/// keeps a nearer layer strictly ahead of a deeper one of equal value, even after several views are summed.
/// This is the only place distance enters a value.
inline float proximity_weight(int distance) {
    return distance > 0 ? 1.0f / (float) distance : 1.0f;
}

/// What a candidate the engine already holds is worth against one that must be copied, in the discounted
/// plan.  A held expert pays no copy (0.146 ms is already spent) so only the risk of losing its slot is at
/// stake; price it at a quarter of a fresh copy's value -- high enough that a held, still-wanted expert keeps
/// its place ahead of a distant stranger of similar value, low enough that any nearer prediction wins.  A
/// policy constant, not a measurement: every non-resident candidate is valued exactly as before.
constexpr float kResidentDiscount = 0.25f;

/// What the planner is told about one upcoming MoE layer.
struct LayerView {
    int layer = 0;
    int distance = 1;              // how many MoE layers ahead (1 = next)
    // Predicted routing for this layer: for each token (row), its top-k expert scores are already reduced to
    // candidate ids with a score; `cand` holds n_rows * per_row ids, `score` the same.
    const int* cand = nullptr;
    const float* score = nullptr;
    int rows = 0;                  // tokens in this call (<= 16)
    int per_row = 0;               // candidates a row
    // Which of this layer's experts are already resident in VRAM (1 = in a slot).
    const unsigned char* resident = nullptr;
    int experts = 0;
};

/// One planned preload: the layer, the expert, its predicted value and the distance it was weighted at.
struct Pick {
    int layer = 0;
    int expert = 0;
    float value = 0.f;   // predicted value (score aggregated over rows, weighted by proximity to the deadline)
    int distance = 1;
    // Already held by the engine (only ever true in the discounted plan).  Such a pick asks for no copy: it
    // marks a key worth keeping resident.  Readers: the discounted plan_preloads writes it; retain_stable
    // copies the whole Pick verbatim, so the flag survives a replan.  The conductor does not read it (it
    // consults Tick::resident, the engine's newer truth, before it emits a Preload action), and the pinned
    // tests compare only layer, expert, value and distance.
    bool resident = false;
};

/// Which (layer, expert) pairs the caller already holds, indexed layer * n_expert + expert.  An empty map
/// (null bits, or no geometry) says nothing; a view's own `resident` array still counts.
struct ResidentMap {
    const unsigned char* bits = nullptr;   // null = nothing known here
    int n_layer = 0;                        // rows of the map; <= 0 with bits set is read as "no geometry"
    int n_expert = 0;                       // columns of the map
};

/// What the discounted plan does with a candidate the engine already holds.
enum class ResidentPolicy : unsigned char {
    Skip = 0,      // the pinned default: a resident key is never planned (no copy is needed)
    Discount = 1,  // keep it in the plan at kResidentDiscount of its value, flagged Pick::resident
};

/// Optional inputs to the plan.  The four-argument call is exactly PlanParams{}.
struct PlanParams {
    ResidentMap resident;
    ResidentPolicy resident_policy = ResidentPolicy::Skip;
};

/// Plan at most `cap` preloads across the layers in `views`, highest value first, never a duplicate
/// (layer, expert).  Writes into `out` and returns how many it wrote (0..cap).
/// value = raw * proximity_weight(distance), distance = the nearest distance the key was predicted at.
/// The default form skips every resident key (`ResidentPolicy::Skip`); pass PlanParams to keep one.
int plan_preloads(const LayerView* views, int n_views, int cap, Pick* out);

/// The same plan with a resident map and an explicit resident policy.  Deterministic given the same views and
/// the same params; a resident key is discounted, never removed, under ResidentPolicy::Discount.
int plan_preloads(const LayerView* views, int n_views, int cap, Pick* out, const PlanParams& params);

/// The effective depth: how many layers ahead to predict, given the time a copy takes and the time a layer
/// takes (both in ms) and the cap of 4.  Returns ceil(copy_ms / layer_ms) + 1, clamped to [1, 4]
/// (`JIT-SCHEDULING.md` section 4): the ceil is the layers the copy spans, the +1 the slack.
int preload_depth(double copy_ms, double layer_ms);

/// Keep the previous plan's experts that are still wanted (present in any view's candidates), compacting the
/// survivors to the front of `prev` in their original order, so a replanned call does not drop and re-add the
/// same experts.  Returns how many of `prev` survived.
int retain_stable(Pick* prev, int n_prev, const LayerView* views, int n_views);

}  // namespace hyper::expert_brain

#endif  // HYPER_QWEN4_EXPERTS_BRAIN_PRELOAD_HPP
