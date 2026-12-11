"""tests/core/qwen4_expert_flow_test.py - one heat law, one stamp, one fold-back (expert flow, 2026-12-11).

Owner plan (RAW/plan/expert-flow-system-2026-12-11.md, owner order 2026-12-11): the router is the supply chain.
One heatmap counts every routed pick of the session and stamps WHEN it fired; coldest = lowest session use
count, tie-break the older last fire, and nothing else ranks an expert.  The live counter is zeroed at load
and the persisted map only ORDERS the initial fill; at unload the session's counts fold INTO that persisted
heat file, so the next session's preload starts from real evidence while the live counter itself is never
seeded from a file.  The router cache asks at pick time through the same swap economy, and serve's request
line reports both copy lanes, their bytes and every refusal, so the split is measured and never assumed.

This file pins the mechanism only.  The two arms stay OFF by default until the orchestrator's same-binary A/B
(HYPER_QWEN4_HEAT_EVICT and HYPER_QWEN4_ROUTER_CACHE are exact `1` readers): the `last_fire_` stamp and its
clock, both stamp sites, the coldest rule's order in every pool.cpp victim scan, the one ranking, the
fold-back in the heat file writer, zero-at-load, and the router counters on the request line.  Source-shape
only: no card, no model, no build.  Fails on revert of any one of them.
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
    s = Suite("qwen4_expert_flow")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    pool = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    profile = (SRC / "runtime/engine/load/profile.cpp").read_text(encoding="utf-8")
    serve = (SRC / "runtime/cli/serve.cpp").read_text(encoding="utf-8")

    # --- 1. the stamp exists beside the count, with the clock that writes it.
    s.has(engine_hpp, "std::vector<uint32_t> heat_use_;", "the session heat count is engine state")
    s.has(engine_hpp, "std::vector<int64_t> last_fire_;",
          "the last-fire stamp is engine state, beside the count it ties with")
    s.has(engine_hpp, "int64_t heat_clock_ = 0;", "the stamp's written-token clock is engine state")
    state = between(engine_hpp, "// HYPER_QWEN4_HEAT_EVICT=1 session heat (BRAIN)", "std::vector<uint64_t>")
    s.check(bool(state), "the heat state block and its law comment are found")
    s.has(state, "Never seeded", "the two arrays refuse a load-time seed by name")
    s.has(state, "FOLD INTO the persisted heat file", "the two arrays name the unload fold-back")
    s.has(state, "ORDERS", "the persisted map orders the fill and nothing else")

    # --- 2. created at load, both zeroed, nothing seeded into an element.
    heat_at = alloc.find("heat_use_.assign(layers_.size() * n_expert_, 0);")
    fire_at = alloc.find("last_fire_.assign(layers_.size() * n_expert_, 0);")
    s.check(0 <= heat_at < fire_at, "the count and its stamp are created at load, the stamp beside the count")
    s.lacks(alloc, "last_fire_[", "load writes no stamp value (a session always starts at zero)")

    # --- 3. stamped at the two counting sites, and only there.
    touch = between(moe, "if (!block_pass_) {\n                    ++use_[(size_t) il * n_expert_ + e];",
                    "if (policy_) {\n                        if (spec_capture_)")
    s.check(bool(touch), "the moe() use_ choke point is found")
    s.has(touch, "++heat_use_[(size_t) il * n_expert_ + e];", "moe() counts the pick once")
    s.has(touch, "last_fire_[(size_t) il * n_expert_ + e] = heat_now;",
          "moe() stamps the same pick with this call's clock value")
    s.has(moe, "const int64_t heat_now = qwen4_heat_evict_arm() ? (heat_clock_ += n) : 0;",
          "the moe() stamp advances the session clock by the call's own token count")
    s.eq(moe.count("last_fire_["), 2,
         "moe.cpp writes the stamp at one site and reads it at the promo scan: no second counting site")

    counted = between(rows, "    if (gg_take) {", "    // Phase 2: a read's routed experts per layer")
    s.check(bool(counted), "the moe_rows() counting legs are found")
    s.has(counted, "int64_t* fire_row = last_fire_.data() + heat_base;",
          "the prompt fold stamps into the same array, same base")
    s.has(counted, "const int64_t fire_now = (heat_clock_ += n);",
          "the prompt fold advances the same clock by the call's token count")
    s.has(counted, "fire_row[e] = fire_now;", "the prompt fold stamps each routed expert")
    s.has(counted, "if (count_[(size_t) e] == 0) continue;",
          "an expert this call did not route keeps its old stamp")
    s.eq(rows.count("fire_row["), 1, "rows.cpp has one stamp write and no second counting site")

    # --- 4. the coldest rule's order, in every pool.cpp victim scan: count, last fire, rating.
    ask_vram = between(pool, "bool ask_vram(int il, int ex, const uint8_t* used, unsigned long long* bytes) {",
                       "bool apply(const hyper::net_load::Move& m,")
    router_ask = between(pool, "bool Engine::router_cache_ask(int il, int e, const uint8_t* used) {",
                         "// HYPER_QWEN4_ROUTER_CACHE=1: the counters serve's per-request line prints")
    pool_victim = between(pool, "size_t Engine::pool_victim(int il) {", "void Engine::pool_run")
    pool_band = between(pool, "size_t Engine::pool_victim_band(int il, bool allow_evict) {",
                        "Engine::Claim Engine::pool_claim_band")
    for name, seg in (("ask_vram", ask_vram), ("router_cache_ask", router_ask),
                      ("pool_victim", pool_victim), ("pool_victim_band", pool_band)):
        s.check(bool(seg), f"{name} is found")
        s.has(seg, "last_fire_", f"{name}: the tie-break reads the last-fire stamp")
        low = max(seg.find("h < heat_best"), seg.find("h < best_heat"))
        s.check(low >= 0, f"{name}: the lowest session count is the coldest")
        fire = max(seg.find("f < fire_best"), seg.find("f < best_fire"))
        s.check(fire >= 0, f"{name}: an equal count goes to the older last fire")
        s.check(0 <= low < fire, f"{name}: the count ranks first, the stamp only breaks its tie")
    for name, seg in (("ask_vram", ask_vram), ("router_cache_ask", router_ask)):
        s.has(seg, "f == fire_best_exp", f"{name}: the expired-lease class keeps the same order")
        s.has(seg, "(f == fire_best && r < best)", f"{name}: the rating is the last tie-break, never the first")
    s.lacks(pool, "age_best", "the slot-age tie-break is gone: the stamp is the tie-break where heat is on")
    s.lacks(pool, "pool_tick_[v] < best_tick",
            "the pool clock no longer ranks a slot: it is the exclusion, never the order")
    for name, seg in (("pool_victim", pool_victim), ("pool_victim_band", pool_band)):
        s.has(seg, "pool_tick_[v] >= pool_now_", f"{name}: this call's tick is still an exclusion")
        s.has(seg, "pool_prot_[v]", f"{name}: held slots are still excluded")

    # --- 5. one law: the moe() miss-promote scan ranks by it too, never by rating alone.
    promo = between(moe, "if (n_promo > 0) {", "\n    if (timed) {")
    s.check(bool(promo), "the miss-promote block is found")
    s.has(promo, "const bool heat_on = qwen4_heat_evict_arm() && !heat_use_.empty();",
          "the promo scan is keyed on the one arm")
    s.has(promo, "h < heat_best", "the promo scan takes the coldest session count")
    s.check("f < fire_best" in promo, "the promo scan breaks a count tie by the older last fire")
    s.has(promo, "} else if (heat_on && heat_best == 0) {",
          "a never-used victim dies margin-free, the ask_vram rule")
    s.has(promo, "if (!heat_on) {", "arm off: the promo scan is today's least-rated scan verbatim")

    # --- 6. fold-back at unload: the heat file writer folds the session into its map.
    s.has(profile, "hyper::expert_brain::fold_session(m, heat_use_.data(), layers_.size(),",
          "the heat writer folds the session counts through the heat module's own law")
    fold = between(profile, "// The session's own routed-pick counts fold in here",
                   "std::string text;\n    if (!hyper::expert_brain::encode(m, text))")
    s.check(bool(fold), "the fold block in write_heat_map() is found")
    s.has(fold, "if (ne_all != 0 && heat_use_.size() == ne_all) {", "the fold is sized against the session array")
    s.has(fold, "hyper::expert_brain::Map::kHalfLifeRows, false);",
          "the fold decays by the file's own half-life and adds no visits (one touch, counted once)")
    s.has(fold, "With the heat arm off every count is zero, so this adds no row and no byte.",
          "arm off: the fold is empty, no byte of the file moves")
    s.has(fold, "heat_use_ counts the same routed picks as use_",
          "the fold states why visits are not added twice")
    s.has(fold, "trim(m);", "the merged map is trimmed back inside the schema's cap")
    save = between(profile, "void Engine::save_profile() const {", "void Engine::write_live_heat() const {")
    s.check(bool(save), "save_profile() is found")
    s.lacks(save, "heat_use_", "save_profile's own hash never reads the session heat (only the writer folds it)")
    write_at = profile.find("void Engine::write_heat_map() const {")
    s.check(0 < write_at < profile.find("hyper::expert_brain::fold_session(m, heat_use_.data(), layers_.size(),"),
            "the fold lives inside write_heat_map(), the heat file's one writer")
    heat_map_hpp = (SRC / "experts/brain/heat_map.hpp").read_text(encoding="utf-8")
    heat_map_cpp = (SRC / "experts/brain/heat_map.cpp").read_text(encoding="utf-8")
    s.has(heat_map_hpp, "int fold_session(Map& m, const std::uint32_t* counts, std::size_t layers, std::size_t n_expert,",
          "the heat module owns the fold law, one declaration")
    body = between(heat_map_cpp, "int fold_session(Map& m, const std::uint32_t* counts",
                   "bool save(const std::string& path, const Map& m) {")
    s.check(bool(body), "the fold law's body is found")
    s.has(body, "decay(m, rows, half_life_rows);", "the fold decays the file's rows first, as load() does")
    s.has(body, "if (count == 0) continue;", "a zero count adds nothing")
    s.has(body, "row.last_seen = clock;", "a new row carries the written-token clock")

    # --- 7. zero-at-load: the preload path reads heat_prior_, never the live counter.
    s.lacks(load_cpp, "heat_use_", "load.cpp never touches the live counter (no seeding at load)")
    s.has(load_cpp, "load_heat_map(heat_path_, gg_->bytes()", "the persisted map is read into heat_prior_")
    s.has(alloc, "heat_prior_[i] / (float) kHotScale", "the initial fill is ordered by the persisted map")
    s.eq(alloc.count("heat_use_["), 0, "the fill never reads the live counter")

    # --- 8. the router lanes are printed per request, from the engine's own counters.
    s.has(serve, "engine.router_cache_counters(", "serve reads the router counters per request")
    s.has(serve, "router cache asks", "the request line names the asks")
    s.has(serve, "copies ram", "the request line names the RAM lane's copies")
    s.has(serve, "nvme", "the request line names the NVMe lane")
    s.has(serve, "refused split", "the request line names the refusals by class")
    s.has(serve, "const bool rc_on = engine.router_cache_counters(", "the arm-off path reads one bool and prints nothing")
    accessor = between(pool, "bool Engine::router_cache_counters(", "// With the brain on (HYPER_BRAIN unset arms it")
    s.check(bool(accessor), "the accessor is defined in pool.cpp, beside the counters it reports")
    s.has(accessor, "if (!router_cache_arm_pool()) return false;",
          "arm off: the accessor is false, so the request line stays byte for byte today's")
    s.has(accessor, "nvme_bytes += e->router_nvme_bytes_;", "both lanes' bytes are added over a split's cards")
    arm = between(pool, "bool router_cache_arm_pool() {", "\n}\n")
    s.has(arm, 'std::getenv("HYPER_QWEN4_ROUTER_CACHE")', "the accessor's arm reader names the env")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'", "exact `1` only, default OFF (no flip here)")
    s.has(pool, "router_ram_bytes_ += (int64_t) L.slot_bytes;", "a granted RAM copy counts its bytes")
    s.has(pool, "router_nvme_bytes_ += (int64_t) L.slot_bytes;", "a granted NVMe copy counts its bytes")
    s.has(engine_hpp, "int64_t router_ram_bytes_ = 0, router_nvme_bytes_ = 0;", "the byte counters are engine state")

    # --- 9. no other engine learns either arm or the stamp.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("last_fire_" not in text and "HEAT_EVICT" not in text, f"{unit} keeps its own path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
