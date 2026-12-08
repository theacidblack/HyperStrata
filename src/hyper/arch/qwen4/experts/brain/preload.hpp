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
//   value(layer, expert)        = layer_sum / distance, distance = MoE layers ahead (1 = next layer)
//
// A closer layer always outranks a farther one at equal score, because its weight is larger.  Ties are broken
// by (distance, layer, expert), all ascending, so the planner is deterministic.
#ifndef HYPER_QWEN4_EXPERTS_BRAIN_PRELOAD_HPP
#define HYPER_QWEN4_EXPERTS_BRAIN_PRELOAD_HPP

namespace hyper::expert_brain {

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
    float value = 0.f;   // predicted value (score aggregated over rows, discounted by distance)
    int distance = 1;
};

/// Plan at most `cap` preloads across the layers in `views`, highest value first, never one already resident,
/// never a duplicate (layer, expert).  Writes into `out` and returns how many it wrote (0..cap).
/// value = (sum over rows of the expert's capped score) * distance_weight, distance_weight = 1 / distance.
int plan_preloads(const LayerView* views, int n_views, int cap, Pick* out);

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
