// src/hyper/arch/qwen4/experts/brain/preload.cpp - plan which experts to preload over several MoE layers.
//
// The planner reads the predicted routing of a handful of upcoming layers and picks the experts worth having
// resident, discounted by how far ahead the layer is.  It never allocates: `out` is the caller's array, and
// each selection rescans the views so no scratch table is needed.  The cost is trivial at this size (a few
// hundred candidates, cap is at most a handful), and it keeps the module free of any hidden storage.
//
// value(layer, expert) = sum over that layer's rows of the row's summed score for the expert, capped at 1.0
// per row, then divided by the layer's distance (1 = next layer).  A duplicate (layer, expert) across rows is
// one candidate whose value already carries the sum, so it appears once in the plan.
#include "preload.hpp"

#include <cmath>

namespace hyper::expert_brain {
namespace {

constexpr float kRowCap = 1.0f;

// The smallest distance is the one a key is weighted at; a view with no positive distance is treated as 1.
int view_distance(const LayerView& v) {
    return v.distance > 0 ? v.distance : 1;
}

// Whether the expert sits in a slot this layer already holds.
bool is_resident(const LayerView& v, int expert) {
    if (!v.resident || expert < 0) return false;
    if (v.experts > 0 && expert >= v.experts) return false;
    return v.resident[expert] != 0;
}

// Whether (layer, expert) is a candidate in this view at all, for retain_stable.
bool view_candidates(const LayerView& v, int layer, int expert) {
    if (v.layer != layer || !v.cand || v.rows <= 0 || v.per_row <= 0) return false;
    const int n = v.rows * v.per_row;
    for (int i = 0; i < n; ++i)
        if (v.cand[i] == expert) return true;
    return false;
}

// value(layer, expert) and, through out_distance, the closest distance the key appears at.
float key_value(const LayerView* views, int n_views, int layer, int expert, int* out_distance) {
    float total = 0.f;
    int best_dist = -1;
    for (int vi = 0; vi < n_views; ++vi) {
        const LayerView& v = views[vi];
        if (v.layer != layer) continue;
        if (!v.cand || !v.score || v.rows <= 0 || v.per_row <= 0) continue;
        bool found = false;
        float layer_sum = 0.f;
        for (int r = 0; r < v.rows; ++r) {
            const int base = r * v.per_row;
            float row_sum = 0.f;
            for (int c = 0; c < v.per_row; ++c) {
                if (v.cand[base + c] != expert) continue;
                row_sum += v.score[base + c];
                found = true;
            }
            if (row_sum > kRowCap) row_sum = kRowCap;
            layer_sum += row_sum;
        }
        if (!found) continue;
        const int d = view_distance(v);
        total += layer_sum / (float) d;
        if (best_dist < 0 || d < best_dist) best_dist = d;
    }
    if (out_distance) *out_distance = best_dist < 0 ? 1 : best_dist;
    return total;
}

// Strict ordering: higher value, then nearer, then lower layer, then lower expert.
bool outranks(float val, int dist, int layer, int expert,
              float best_val, int best_dist, int best_layer, int best_expert) {
    if (val != best_val) return val > best_val;
    if (dist != best_dist) return dist < best_dist;
    if (layer != best_layer) return layer < best_layer;
    return expert < best_expert;
}

}  // namespace

int plan_preloads(const LayerView* views, int n_views, int cap, Pick* out) {
    if (!views || n_views <= 0 || !out || cap <= 0) return 0;
    int written = 0;
    for (int slot = 0; slot < cap; ++slot) {
        bool have = false;
        float best_val = 0.f;
        int best_dist = 1, best_layer = 0, best_expert = 0;
        for (int vi = 0; vi < n_views; ++vi) {
            const LayerView& v = views[vi];
            if (!v.cand || !v.score || v.rows <= 0 || v.per_row <= 0) continue;
            const int n = v.rows * v.per_row;
            for (int i = 0; i < n; ++i) {
                const int e = v.cand[i];
                if (e < 0) continue;
                if (v.experts > 0 && e >= v.experts) continue;
                if (is_resident(v, e)) continue;
                bool chosen = false;
                for (int k = 0; k < written; ++k)
                    if (out[k].layer == v.layer && out[k].expert == e) {
                        chosen = true;
                        break;
                    }
                if (chosen) continue;
                int dist = 1;
                const float val = key_value(views, n_views, v.layer, e, &dist);
                if (!have || outranks(val, dist, v.layer, e, best_val, best_dist, best_layer, best_expert)) {
                    have = true;
                    best_val = val;
                    best_dist = dist;
                    best_layer = v.layer;
                    best_expert = e;
                }
            }
        }
        if (!have) break;
        Pick& p = out[written++];
        p.layer = best_layer;
        p.expert = best_expert;
        p.value = best_val;
        p.distance = best_dist;
    }
    return written;
}

int preload_depth(double copy_ms, double layer_ms) {
    if (!(copy_ms > 0.0)) return 1;                    // zero or NaN copy time: no lead
    if (!(layer_ms > 0.0)) return 4;                   // no layer clock: predict as deep as allowed
    // JIT-SCHEDULING.md section 4: lead = ceil(copy / layer) + 1. The ceil is the layers the copy
    // itself spans; the +1 is the layer of slack so a copy that lands exactly on a boundary is still
    // ready before the launch that reads it. Clamped to [1, 4].
    double depth = std::ceil(copy_ms / layer_ms) + 1.0;
    if (depth < 1.0) depth = 1.0;
    if (depth > 4.0) depth = 4.0;
    return (int) depth;
}

int retain_stable(Pick* prev, int n_prev, const LayerView* views, int n_views) {
    if (!prev || n_prev <= 0 || !views || n_views <= 0) return 0;
    int kept = 0;
    for (int i = 0; i < n_prev; ++i) {
        bool wanted = false;
        for (int vi = 0; vi < n_views && !wanted; ++vi)
            wanted = view_candidates(views[vi], prev[i].layer, prev[i].expert);
        if (wanted) prev[kept++] = prev[i];
    }
    return kept;
}

}  // namespace hyper::expert_brain
