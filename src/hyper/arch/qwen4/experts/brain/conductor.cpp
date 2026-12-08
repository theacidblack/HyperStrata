// src/hyper/arch/qwen4/experts/brain/conductor.cpp - one decision point: observe, plan, adapt, order.
//
// The conductor is glue.  It owns no weights and no constants: the depth comes from preload_depth() and the
// tick's own timing, the tiers and eviction intent come from Brain, and the preload order and values come from
// plan_preloads().  Its only laws are the order of the output (preloads first, by descending value, then evicts
// by ascending value) and the single-expert rule (a key is never both kinds in one tick).
//
// Every buffer is sized in the constructor to the largest tick the brain can name: n_layer * n_expert distinct
// (layer, expert) keys, which bounds both the planner's picks and the brain's decisions.  Nothing allocates on
// the hot path.
#include "conductor.hpp"

#include <algorithm>
#include <cstddef>

namespace hyper::expert_brain {
namespace {

// Whether the expert is already in a slot, bounds-checked against the tick's own geometry.
bool is_resident(const Tick& t, int layer, int expert) {
    if (!t.resident) return false;
    if (layer < 0 || layer >= t.n_layer) return false;
    if (expert < 0 || expert >= t.n_expert) return false;
    const std::size_t idx = (std::size_t) layer * (std::size_t) t.n_expert + (std::size_t) expert;
    return t.resident[idx] != 0;
}

// Ascending value, then (layer, expert) ascending: a deterministic total order for the evict block.
bool evict_outranks(const Action& a, const Action& b) {
    if (a.value != b.value) return a.value < b.value;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
}

bool same_key(const Action& a, const Action& b) {
    return a.layer == b.layer && a.expert == b.expert;
}

}  // namespace

Conductor::Conductor(int n_layer, int n_expert) : brain_(n_layer, n_expert) {
    const int nl = n_layer > 0 ? n_layer : 0;
    const int ne = n_expert > 0 ? n_expert : 0;
    max_actions_ = nl * ne;
    const std::size_t n = (std::size_t) max_actions_;
    scratch_.assign(n, Action{});
    evicts_.assign(n, Action{});
    picks_.assign(n, Pick{});
    decs_.assign(n, Decision{});
}

int Conductor::step(const Tick& t, Action* out, int cap) {
    // 1. This call's routing first, so the tier state reflects it before any decision this tick makes.
    const int rows = t.rows > 0 ? t.rows : 0;
    const int per_row = t.per_row > 0 ? t.per_row : 0;
    brain_.observe(t.layer, t.ids, rows * per_row, rows);

    // 2. Depth from the hardware plan, clamped to the views the caller actually gave us.
    const int n_views = t.n_views > 0 ? t.n_views : 0;
    int depth = preload_depth(t.copy_ms, t.layer_ms);
    if (n_views > 0 && depth > n_views) depth = n_views;
    if (n_views <= 0) depth = 0;
    depth_ = depth;

    n_pre_ = 0;
    n_evi_ = 0;
    int room = cap;
    if (room > max_actions_) room = max_actions_;
    // No room to report anything: the output is empty, but the decision point still advances the tier machine
    // through one adapt() pass so its cadence never depends on the caller's ceiling.
    if (!out || room <= 0) room = 0;

    // 3. Preloads.  plan_preloads already returns value-descending, nearer-first-at-equal-value, so scratch_
    //    keeps that order untouched.  A resident expert is skipped again here because the tick's resident map
    //    is the engine's own truth and may be newer than a view's.
    if (depth > 0 && t.views) {
        const int n_pick = plan_preloads(t.views, depth, room, picks_.data());
        for (int i = 0; i < n_pick && n_pre_ < room; ++i) {
            const Pick& p = picks_[(std::size_t) i];
            if (is_resident(t, p.layer, p.expert)) continue;
            Action& a = scratch_[(std::size_t) n_pre_];
            a.kind = ActKind::Preload;
            a.layer = p.layer;
            a.expert = p.expert;
            a.value = p.value;
            a.distance = p.distance > 0 ? p.distance : 1;
            a.guessed = false;
            ++n_pre_;
        }
    }

    // 4. Evicts: the brain's intent, gathered then sorted ascending by score.  adapt() runs even when the
    //    preloads already fill the cap, so the tier machine keeps its cadence regardless of the caller's room.
    const int n_dec = brain_.adapt(decs_.data(), room);
    int n_evi_buf = 0;
    for (int i = 0; i < n_dec; ++i) {
        const Decision& d = decs_[(std::size_t) i];
        if (!d.evict) continue;
        Action& a = evicts_[(std::size_t) n_evi_buf];
        a.kind = ActKind::Evict;
        a.layer = d.layer;
        a.expert = d.expert;
        a.value = d.score;
        a.distance = 1;
        a.guessed = d.explore;
        ++n_evi_buf;
    }
    std::sort(evicts_.begin(), evicts_.begin() + n_evi_buf, evict_outranks);

    // 5. Append the evicts the room allows, dropping any key a preload already claimed this tick.
    for (int i = 0; i < n_evi_buf && n_pre_ + n_evi_ < room; ++i) {
        const Action& e = evicts_[(std::size_t) i];
        bool conflict = false;
        for (int k = 0; k < n_pre_; ++k) {
            if (same_key(scratch_[(std::size_t) k], e)) {
                conflict = true;
                break;
            }
        }
        if (conflict) continue;
        scratch_[(std::size_t) (n_pre_ + n_evi_)] = e;
        ++n_evi_;
    }

    const int total = n_pre_ + n_evi_;
    for (int i = 0; i < total; ++i) out[i] = scratch_[(std::size_t) i];
    return total;
}

Brain& Conductor::brain() { return brain_; }

int Conductor::last_depth() const { return depth_; }

int Conductor::last_preloads() const { return n_pre_; }

int Conductor::last_evicts() const { return n_evi_; }

void Conductor::set_seed(unsigned long long seed) { brain_.set_seed(seed); }

}  // namespace hyper::expert_brain
