"""tests/core/qwen4_brain_wire_test.py - the two links an expert prediction has to travel, end to end.

The brain's promise is a guess made BEFORE the router asks: the lookahead's routing for the next
MoE layer is the prediction, the tier machine remembers it on probation, and a confirmed guess
becomes a copy the pool runs while the current layer is still computing.  Two links were dead in
the source and are wired here, each pinned so a revert fails this file:

  1.  INSTALL.  Brain::predict() installs a layer's probation set and is the only writer of the
      Predict tier.  Before 2026-12-11 it had no runtime caller at all: only Brain::replay() (a
      test helper) called it, so the C/W/B/P machine could promote a confirmed prediction but no
      site ever made one.  pool.cpp now installs the view's own next-layer routing:
          conductor_->brain().predict(j, cand, n * per_row);
      with `cand` the same ids plan_preloads() prices, inside the `if (j < n_layer_)` view block.

  2.  ACT.  Brain::adapt() names two kinds of act.  Conductor::step() gathered only the evicts
      (`if (!d.evict) continue;`), so a promotion (`d.load`, a confirmed prediction entering
      Buffer or a second hit lifting it to Working) was computed and dropped.  step() now emits a
      non-resident load intent as a Preload inside the same room and the same single-key rule.

The law that bounds a wrong guess is NOT touched here, and is pinned unchanged: the brain's
probation window (`Weights::probation`, a written-token window) and the adaptive policy's staging
byte budget scaled by its measured precision (`stage_budget_ * max(stage_conf(), stage_min_share_)`).
Weakening either would let guesses spend bytes without evidence.

A limit the earlier slice recorded is CLOSED here: a brain Preload no longer lands only in Ram.
`BrainCopyPort::apply` now takes a card slot for a Vram move through the same swap table the demand
miss-promote uses (`ask_vram`), and a copy that has already arrived is claimed at the predicted
layer's own tick, before its router reads the cache, so the promise "predicted means a GPU token"
has a real path.  The admission rules are the demand path's (least-rated victim, not protected or
imminent, not routed this call, `swap_wins` or the classic margins, one free entry of the `n_swap_`
table) plus one explicit priority: a brain fill leaves `kBrainSwapReserve` free entries for the
demand asks that come later in the same call, because a miss the CPU already paid for is worth more
than a guess.  A refusal falls back to today's host-pool claim.

Confirmation stays honest: `brain_fill_resident` marks an expert resident only when it sits in
`layers_[].slot` (VRAM); a Ram or in-flight expert is 0, so a guess staged in RAM never counts as a
hit in `correct_layer`/`precision`.  The net-load KPI and the brain's hit map stay distinct.

Source-shape only (no card, no model, no build).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_brain_wire")
    pool_cpp = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    cond_cpp = (SRC / "experts/brain/conductor.cpp").read_text(encoding="utf-8")
    tiers_cpp = (SRC / "experts/brain/tiers.cpp").read_text(encoding="utf-8")
    evict_cpp = (SRC / "experts/policy/evict.cpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")

    # --- 1. INSTALL: the lookahead's next-layer routing becomes the brain's probation set.
    call = "conductor_->brain().predict(j, cand, n * per_row);"
    s.has(pool_cpp, call, "the view's next-layer routing installs the brain's prediction set")
    s.eq(pool_cpp.count(call), 1, "one install site, so a set is never proposed twice a tick")
    view_open = pool_cpp.find("if (j < n_layer_) {")
    call_at = pool_cpp.find(call)
    view_close = pool_cpp.find("++n_views;", call_at)
    s.check(view_open >= 0, "the view block is still the one-layer lookahead")
    s.check(call_at > view_open, "predict runs inside the view block, on the ids it just scored")
    s.check(view_close > call_at, "and before the view is counted, so no tick installs a set with no view")
    s.has(pool_cpp, "view.experts = n_expert_;", "the view still carries the expert count the guard needs")

    # Brain::predict remains the one set installer and still owns the probation gate.
    s.has(tiers_cpp, "void Brain::predict(int layer, const int* ids, int n) {",
          "predict is the set installer")
    s.has(tiers_cpp, "if (pred_live_[(std::size_t) layer] && clock_ - pred_at_[(std::size_t) layer] "
                     "< (long long) w_.probation) return;",
          "a new set still waits for the old set's probation window")

    # --- 2. ACT: adapt()'s load intent reaches the copy lane, bounded by the same room.
    s.has(cond_cpp, "if (!d.load || d.evict) continue;",
          "step() gathers adapt()'s promotion intent (a load), not only its evicts")
    s.eq(cond_cpp.count("if (!d.load || d.evict) continue;"), 1,
         "one load-intent gather site, after the evicts' own filter")
    s.has(cond_cpp, "if (is_resident(t, d.layer, d.expert)) continue;",
          "a resident key is never asked for: the loader would not move it")
    s.has(cond_cpp, "for (int i = 0; i < n_dec && n_pre_ < plan_room; ++i) {",
          "load intents stop at the planner's own room, so they cannot crowd out its picks")
    s.has(cond_cpp, "dup = scratch_[(std::size_t) k].layer == d.layer && "
                     "scratch_[(std::size_t) k].expert == d.expert;",
          "a key already preloaded this tick is not preloaded twice (the single-key rule)")
    # The gather sits between the planner's picks and the evict append, in that order.
    plan_at = cond_cpp.find("const int n_pick = plan_preloads(t.views, depth, plan_room, picks_.data());")
    load_at = cond_cpp.find("for (int i = 0; i < n_dec && n_pre_ < plan_room; ++i) {")
    evict_at = cond_cpp.find("for (int i = 0; i < n_evi_buf && n_pre_ + n_evi_ < room; ++i) {")
    s.check(plan_at >= 0 and load_at > plan_at, "load intents follow the planner's value-descending picks")
    s.check(evict_at > load_at, "and the evicts still append last")

    # --- 3. The bound on wrong guesses stays the law it was, unweakened.
    s.has(tiers_cpp, "const long long window = w_.probation > 0 ? (long long) w_.probation : 1;",
          "the brain's probation window still bounds a stale prediction")
    s.has(tiers_cpp, "} else if (s.predict_at >= 0 && clock_ - s.predict_at >= window) {",
          "a predicted expert with no hit still returns to Out at the window")
    s.has(evict_cpp, "stage_budget_ * std::max(stage_conf(), stage_min_share_) - staged_total_",
          "the staging room is still the byte budget scaled by the measured stage precision")
    s.has(evict_cpp, "stage_conf_ = std::max(kPolicyStageConfMin, stage_conf_ - 0.02f);",
          "a dropped staged expert still lowers that precision")
    s.has(evict_cpp, "return p >= kPolicyStageAt && bytes <= stage_room();",
          "a stage still needs the prediction threshold and the byte room, never one without the other")

    # --- 4. What the copy actually is: a card slot through the same economy, with a host fallback.
    # The Vram move asks the swap table first, and only falls back to the host-pool claim when that refuses.
    s.has(pool_cpp, "if (card && ask_vram(m.layer, m.expert, used, bytes)) {",
          "a Vram move first asks for a card slot through the swap economy")
    s.has(pool_cpp, "const Engine::Claim c = e->pool_claim(m.layer, (std::size_t) m.expert);",
          "the host-pool claim is now the fallback, kept for a refused fill")
    s.has(pool_cpp, "if (c == Engine::Claim::NoSlot) return false;",
          "a refused host claim still stops the walk and stays queued, as before")
    s.has(pool_cpp, "const bool card = e->n_swap_ > 0 && e->swap_ != nullptr && !e->freeze_experts_ && !e->spec_hold_ &&",
          "the card path is off exactly where the demand ask is off (freeze, spec, read-active)")
    # The admission rules are the demand path's, plus the demand-first reservation.
    s.has(pool_cpp, "constexpr int kBrainSwapReserve = 2;",
          "brain fills leave the demand miss-promote free swap entries (explicit priority)")
    s.has(pool_cpp, "if (n_free <= kBrainSwapReserve) return false;",
          "a brain fill never spends the reserved entries")
    s.has(pool_cpp, "if (g.coming_[x] != 0 || g.in_flight_swap(il, ex) != nullptr) return true;",
          "an expert already on its way is not asked for twice")
    s.has(pool_cpp, "if (g.policy_ && (g.policy_->is_protected(xo) || g.policy_->imminent(xo))) continue;",
          "the victim is never a pass-protected or imminent resident")
    s.has(pool_cpp, "if (used != nullptr && used[(size_t) o] != 0) continue;",
          "the victim is never an expert this call will route")
    s.has(pool_cpp, "if (!g.policy_->swap_wins(x, b, xo, b, g.best_il_.empty() ? 0.f : g.best_il_[(size_t) il], g.n_swap_))",
          "admission is the policy's own swap_wins, priced at the real slot size")
    s.has(pool_cpp, "if (g.expert_rating(il, x) < need * best) return false;",
          "with no policy the classic 1.25x/1.15x margins decide, as follow() does")
    s.has(pool_cpp, "if (g.swap_[(size_t) j].at.load() == Engine::Swap::kFree) s = &g.swap_[(size_t) j];",
          "only a free entry of the n_swap_ table is taken: the slot budget is never exceeded")
    s.has(pool_cpp, "uint8_t*& given = g.layers_[(size_t) il].slot[(size_t) victim];",
          "the victim's slot changes hands exactly as the demand ask hands it over")
    s.has(pool_cpp, "s->at.store(Engine::Swap::kAsked);",
          "the follower thread is asked; this thread never copies")
    s.has(pool_cpp, "g.swap_cv_.notify_one();",
          "the follower is woken under swap_m_, as the demand path wakes it")
    s.has(pool_cpp, "std::lock_guard<std::mutex> l(g.swap_m_);",
          "the ask is made under swap_m_, the same discipline as the promo ask")
    # A copy that has already arrived is claimed at the tick, but only for a layer this call has not planned
    # yet: the mixed lane's plan and its host miss list are both read from layers_[].slot in one call, so the
    # tick's own layer (and every layer behind it) keeps the table its plan was made from
    # (qwen4_brain_fill_after_plan_test.py pins why; the arrived copy is claimed by follow() a token later).
    s.has(pool_cpp, "if (s.il <= il || s.at.load() != Swap::kSent) continue;",
          "the tick claims an arrived copy only for a layer ahead of it")
    s.has(pool_cpp, "if (il <= cur_il) return false;",
          "a card fill is refused for the tick's own layer, so the plan's slot table is never moved under it")
    s.has(pool_cpp, "for (int j = 0; j < n_swap_ && !freeze_experts_; ++j) {",
          "a frozen run claims no arrival, so an identity arm keeps its card/CPU split")
    s.has(pool_cpp, "const cudaError_t arrived = cudaEventQuery(s.done);",
          "the tick takes a completed upload only: a query, never a wait")
    s.lacks(pool_cpp, "cudaStreamWaitEvent(cs(st_), s.done",
            "no stream wait is added to the engine thread's tick")
    # Confirmation honesty: only VRAM is resident to the brain; Ram never counts as a hit.
    s.has(pool_cpp, "row[e] = L.slot[(size_t) e] ? 1u : 0u;",
          "the brain's resident map is VRAM only, so a guess staged in Ram never counts as a hit")
    s.has(pool_cpp, "if (to == Home::Vram && !coming_.empty() && coming_[x] != 0) continue;",
          "a fill already in flight is not re-listed, so one copy is not graded as granted every tick")
    s.has(pool_cpp, "lim.slots.vram_slots = cache_experts_ > 0 ? cache_experts_ : 0;",
          "the executor still seeds its card capacity from the real slot count (F1), not -1")
    s.has(pool_cpp, "landed = L.slot[(std::size_t) m.expert] ? Home::Vram : m.from;",
          "an in-flight fill keeps its source tier in the record; the claim flips it to Vram")
    s.has(pool_cpp, "lim.ms_budget = (double) std::max(1, conductor_->budget()) * copy_ms;",
          "the predicted mass (budget) still caps the copy budget the executor spends")
    # No new arm: the card fill is on whenever the brain is, refused when the demand ask is off.
    s.lacks(pool_cpp, "getenv(\"HYPER_BRAIN_FILL",
            "the card fill adds no arm; it rides HYPER_BRAIN and the existing gates")

    # --- 5. Session memory: the hot profile loads by default and seeds the cache fill, while the
    #        brain's own tiers start cold.  Both facts are stated where they live.
    s.has(load_cpp, 'const char* auto_arm = std::getenv("HYPER_QWEN4_AUTO_EXPERT_PROFILE");',
          "the bundled hot profile is read on the load path")
    s.has(load_cpp, "const bool auto_on = !(auto_arm != nullptr && auto_arm[0] == '0' && auto_arm[1] == '\\0');",
          "only the exact word 0 keeps a cold cache: unset loads the learned working set")
    s.has(load_cpp, "read_profile(bundled_profile, (int) layers_.size(), n_expert_, prior_);",
          "the profile seeds prior_, which the cache fill orders VRAM by")
    s.lacks(load_cpp, "conductor_->set_enabled(", "the brain's tiers are not seeded from the profile: no hand-off exists")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
