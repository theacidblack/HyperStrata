"""tests/core/qwen4_heat_evict_test.py - HYPER_QWEN4_HEAT_EVICT=1 evicts the session-coldest expert.

Owner doctrine (2026-12-11): the expert cache is a fast dumb system - a slot freed for a flood copy takes
the expert used least WITHIN THIS SESSION.  Heat is a per-(layer, expert) plain use count, auto-created at
load (like the expert profile's shape, but never seeded from it and never persisted), counted during the
session, and dead with the process: experts never used die first, margin-free; an expert used 1700 times
lives.  The router flood must never stop because no slot is free - in the router ask the coldest warm
victim still dies when every candidate is warm (named rule, logged once).

Reuse refused by name: experts/brain/heat_map.* is the persisted, decayed, file-backed brain heat (the
opposite lifetime, and load-time seeding is a different behaviour this arm must not touch), and the
adaptive policy's decayed tracks are a margin-era ranking that is absent in the classic cache.  This arm's
counts are a plain array in engine.hpp beside age_/coming_, incremented at the two existing use_ choke
points - moe() (few-token calls: GPU hits and CPU serves in one classification loop) and moe_rows()
(prompt batches, from the call's own count_ row, both counting legs) - never in the router pre-pass
(which observes nothing; the classification loop counts the touch), never again in fold_read() or
keep()'s policy replay (both would double-count).

Victim paths changed (all in pool.cpp): router_cache_ask (flood: worth + margin skipped, logged once),
BrainCopyPort::ask_vram (brain preload: margin-free only for count==0 or an expired lease, warm keeps
swap_wins/classic), and the RAM pool (pool_victim and pool_victim_band: coldest trial slot, today's
tick/pin/read/held exclusions, existing clock as fallback).  The moe() miss-promote scan is NOT changed.
Arm off (default): every path below is today's choice statement for statement, and it composes with
HYPER_QWEN4_ROUTER_CACHE either way.  Source-shape only: no card, no model, no build.  Fails on revert of
the arm, the array, a choke point, a ranking leg, an exclusion or the no-persistence pin.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen4_heat_evict")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")
    prompt = (SRC / "runtime/engine/prompt.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: exact `1` only, default off (reverted 2026-12-11), one reader for every site.
    arm = between(engine_hpp, "inline bool qwen4_heat_evict_arm() {", "\n}\n")
    s.check(bool(arm), "the qwen4_heat_evict_arm reader is found")
    s.has(arm, 'std::getenv("HYPER_QWEN4_HEAT_EVICT")', "the arm env is named")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'",
          "exact `1` only, default OFF (reverted 2026-12-11 salad bisect)")
    for text, name in ((moe, "moe.cpp"), (rows, "rows.cpp"), (pool, "pool.cpp")):
        s.has(text, "qwen4_heat_evict_arm()", f"{name} reads the one arm")

    # --- 2. the array: plain counts beside age_, zeroed at load, never seeded, never persisted.
    s.has(engine_hpp, "std::vector<uint32_t> heat_use_;", "the session heat array is engine state")
    s.has(engine_hpp, "heat_evict_preempt_told_ = false;", "the flood preempt log-once flag is named")
    s.has(engine_hpp, "Never seeded from", "the array refuses the profile/heat-map seed by name")
    s.has(engine_hpp, "never written out", "the array refuses persistence by name")
    use_at = alloc.find("use_.assign(layers_.size() * n_expert_, 0);")
    heat_at = alloc.find("heat_use_.assign(layers_.size() * n_expert_, 0);")
    s.check(0 <= use_at < heat_at, "heat counts are created beside use_ at load, zeroed")
    s.has(alloc, "HYPER_QWEN4_HEAT_EVICT: session heat, zero at load", "the load sizing names the arm")
    s.lacks(alloc, "heat_use_[", "load writes no count value (nothing seeded into an element)")

    # the only files that name heat_use_ are the five in scope; no file path can persist it.
    holders = set()
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in (".cpp", ".hpp", ".h"):
            continue
        if "heat_use_" in path.read_text(encoding="utf-8"):
            holders.add(path.relative_to(SRC).as_posix())
    s.eq(holders, {
        "runtime/engine.hpp",
        "runtime/engine/load/alloc.cpp",
        "runtime/engine/experts/moe.cpp",
        "runtime/engine/experts/rows.cpp",
        "runtime/engine/experts/pool.cpp",
    }, "heat_use_ lives only in engine.hpp, its load sizing, two choke points and pool.cpp victims")
    profile = (SRC / "runtime/engine/load/profile.cpp").read_text(encoding="utf-8")
    s.lacks(profile, "heat_use_", "save_profile/profile_sum never read the session heat (no persistence)")
    heat_map = (SRC / "experts/brain/heat_map.cpp").read_text(encoding="utf-8")
    s.lacks(heat_map, "heat_use_", "the persisted brain heat map is a separate, refused structure")

    # --- 3. the choke points: moe() use_ site and moe_rows() count_ fold; nowhere counted twice.
    touch = between(moe, "if (!block_pass_) {\n                    ++use_[(size_t) il * n_expert_ + e];",
                    "if (policy_) {\n                        if (spec_capture_)")
    s.check(bool(touch), "the moe() use_ choke point is found")
    s.has(touch, "++heat_use_[(size_t) il * n_expert_ + e];", "moe() increments heat once per routed touch")
    s.has(touch, "qwen4_heat_evict_arm() && (size_t) il * n_expert_ + e < heat_use_.size()",
          "the moe() increment is arm-gated and bounds-checked, no atomics")
    s.eq(moe.count("++heat_use_"), 1, "moe.cpp has exactly one heat increment site")

    counted = between(rows, "    if (gg_take) {", "    // Phase 2: a read's routed experts per layer")
    s.check(bool(counted), "the moe_rows() counting legs are found")
    s.has(counted, "if (qwen4_heat_evict_arm()) {", "the rows fold is arm-gated (off: one bool, no loop)")
    s.has(counted, "heat_row[e] += (uint32_t) count_[(size_t) e];",
          "the rows fold adds the call's own counts (both legs, one add per routed id)")
    s.has(rows, "must not add again", "fold_read is named as the double-count refusal")

    fold = between(prompt, "void Engine::fold_read(int64_t n) {", "// HYPER_CARD_ROUTING:")
    s.lacks(fold, "heat_use_", "fold_read never recounts a read (rows.cpp already counted it)")
    ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                  "// With the brain on (HYPER_BRAIN unset arms it")
    s.lacks(ask, "++heat_use_", "the router pre-pass ask observes no use (classification counts it)")
    s.lacks(ask, "heat_use_[x] +=", "the router ask never adds to the incoming expert's heat")

    # --- 4. victim ranking, VRAM asks: coldest, then oldest slot, then least rated; exclusions bind.
    for seg_name, seg in (
        ("ask_vram", between(pool, "bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {",
                             "bool apply(const hyper::net_load::Move& m,")),
        ("router_cache_ask", ask),
    ):
        s.check(bool(seg), f"{seg_name} is found")
        s.has(seg, "h < heat_best", f"{seg_name}: lowest session count wins")
        s.has(seg, "a > age_best", f"{seg_name}: the older slot breaks a count tie")
        s.has(seg, "r < best", f"{seg_name}: the least rated breaks an age tie")
        s.has(seg, "router_until_[xo] <= answer_written_" if seg_name == "router_cache_ask"
              else "router_until_[xo] <= g.answer_written_", f"{seg_name}: expired lease class kept")
        s.has(seg, "is_protected(xo)", f"{seg_name}: protected residents are never victims")
        s.has(seg, "imminent(xo)", f"{seg_name}: imminent residents are never victims")
        s.has(seg, "if (!heat_on) {", f"{seg_name}: arm off keeps today's least-rated scan intact")

    # ask_vram (a prediction): margin-free only for a never-used or expired victim; warm keeps its guards.
    brain_ask = between(pool, "bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {",
                        "bool apply(const hyper::net_load::Move& m,")
    s.has(brain_ask, "} else if (heat_on && heat_best == 0) {",
          "ask_vram: a never-used victim dies margin-free")
    s.has(brain_ask, "g.policy_->swap_wins(x, b, xo, b,", "ask_vram: a warm victim still needs swap_wins")
    zero_at = brain_ask.find("heat_on && heat_best == 0")
    wins_at = brain_ask.find("g.policy_->swap_wins(x, b, xo, b,")
    marc_at = brain_ask.find("kBrainPromoteRatingMargin")
    s.check(0 <= zero_at < wins_at, "ask_vram: the count==0 bypass precedes, never replaces, the margin")
    s.check(0 <= wins_at < marc_at, "ask_vram: swap_wins and the classic margin both survive for warm")

    # router_cache_ask (the flood): worth + margin never make it wait; the preempt is logged once.
    s.has(ask, "} else if (policy_ && !policy_->worth_swap(x)) {",
          "router ask: worth_swap floor kept verbatim for the arm-off path, skipped for the flood")
    s.has(ask, "if (heat_on) {", "router ask: the flood branch is keyed on the arm")
    s.has(ask, "heat_best > 0 && !heat_evict_preempt_told_", "router ask: a warm preempt is logged once")
    s.has(ask, "router flood preempts coldest warm victim", "router ask: the preempt line names itself")
    s.has(ask, "policy_->swap_wins(x, b, xo, b,", "router ask: swap_wins survives on the arm-off path")
    s.has(ask, "++router_refused_floor_;", "router ask: arm-off floor refusals stay counted")
    s.has(ask, "++router_refused_busy_;", "router ask: a busy swap table still refuses by name")
    s.has(ask, "if (router_live_ >= kRouterCacheSplit) {", "router ask: the split bound still refuses")
    s.eq(pool.count("brain_slot_mutation_allowed("), 3,
         "three brain gate sites, one rule: the heat flood adds no fourth (demand path, not brain)")

    # --- 5. victim ranking, RAM pool: coldest trial slot first, today's clock is the fallback.
    for fname, start_marker, fallback in (
        ("pool_victim_band", "size_t Engine::pool_victim_band(int il, bool allow_evict) {",
         "for (size_t k = 0; k < 3 * (hi - lo); ++k) {"),
        ("pool_victim", "size_t Engine::pool_victim(int il) {",
         "for (size_t k = 0; k < 3 * z.n; ++k) {"),
    ):
        end = "Engine::Claim Engine::pool_claim_band" if fname == "pool_victim_band" else "void Engine::pool_run"
        seg = between(pool, start_marker, end)
        s.check(bool(seg), f"{fname} is found")
        s.has(seg, "qwen4_heat_evict_arm() && !heat_use_.empty()", f"{fname}: the heat scan is arm-gated")
        s.has(seg, "h < best_heat", f"{fname}: lowest session heat in the slot class wins")
        s.has(seg, "pool_tick_[v] < best_tick", f"{fname}: the oldest tick breaks a heat tie")
        s.has(seg, "if (pool_prot_[v]) continue;", f"{fname}: held slots are excluded (pressure rule below)")
        s.has(seg, "pool_tick_[v] >= pool_now_", f"{fname}: this call's tick is excluded")
        s.has(seg, "pool_pin_[v]", f"{fname}: a pinned slot is excluded")
        s.has(seg, "never used this session: dies now", f"{fname}: a count==0 slot returns at once")
        heat_at2 = seg.find("best_heat = (std::numeric_limits<uint32_t>::max)()")
        fb_at = seg.find(fallback)
        s.check(0 <= heat_at2 < fb_at, f"{fname}: the heat scan precedes today's clock, which stays as fallback")
    band = between(pool, "size_t Engine::pool_victim_band(int il, bool allow_evict) {",
                   "Engine::Claim Engine::pool_claim_band")
    s.has(band, "if (!allow_evict) return SIZE_MAX;", "pool_victim_band: inside a step no owner moves, heat or not")
    s.has(band, "const size_t band_n = hi - lo;", "pool_victim_band: the heat scan stays inside the band")

    # --- 6. arm off = today's choice: moe()'s promo scan is untouched by this slice.
    promo = between(moe, "if (n_promo > 0) {", "\n    if (timed) {")
    s.check(bool(promo), "the miss-promote block is found")
    s.lacks(promo, "heat_use_", "the promo scan keeps today's least-rated victim (pool.cpp paths only)")
    s.has(promo, "victim_exp", "the promo scan keeps its expired-lease preference")

    # --- 7. no other engine learns the arm.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("HEAT_EVICT" not in text, f"{unit} keeps its own path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
