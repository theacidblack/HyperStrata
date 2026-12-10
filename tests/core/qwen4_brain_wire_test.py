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

A limit this test records rather than wires (needs a card-slot fill path, out of this slice): a
brain Preload claims a HOST pool slot, so it lands in Ram even when the planner asked for Vram
(pool.cpp, BrainCopyPort).  A guess is therefore a cheap CPU read, not a VRAM hit, until that path
exists; the source keeps that fact next to the claim.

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

    # --- 4. What the copy actually is: a host-pool claim, recorded rather than glossed over.
    s.has(pool_cpp, "if (e->pool_claim(m.layer, (std::size_t) m.expert) == Engine::Claim::NoSlot) "
                    "return false;",
          "a brain Preload is a host-pool claim, the only copy path this engine has")
    s.has(pool_cpp, "lim.ms_budget = (double) std::max(1, conductor_->budget()) * copy_ms;",
          "the predicted mass (budget) still caps the copy budget the executor spends")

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
