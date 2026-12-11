"""tests/core/qwen35_heat_primitives_test.py - the qwen35 session heat primitives (flow-system port, phase 1).

Owner plan RAW/plan/expert-flow-system-2026-12-11.md, "Heatmap (BRAIN)" and "Porting to Qwen3.6": a per
(layer, expert) session use count plus a last-fire stamp, coldest = lowest count with the oldest stamp
breaking a tie, a fresh map every session, and the persisted map never seeding the live counter.  This file
pins the primitives only: the arm, the state, its load zeroing, the two counting sites, the ranking legs,
and the fact that NO cache decision reads the ranking yet - the coldest-rule victim choice is the
router-cache port, owed after Qwen4 lands it and proves it on the real prompt.  Source-shape only: no card,
no model, no build.  Fails on revert of the arm, the state, the zeroing, a counting site, a ranking leg, or
the no-behaviour-change pin.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen35"
ARCH = DEV / "src/hyper/arch"


def between(text: str, open_marker: str, close_marker: str) -> str:
    a = text.find(open_marker)
    if a < 0:
        return ""
    b = text.find(close_marker, a + len(open_marker))
    return text[a:] if b < 0 else text[a:b]


def main() -> int:
    s = Suite("qwen35_heat_primitives")
    heat = (SRC / "experts/session_heat.hpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    engine_cpp = (SRC / "runtime/engine.cpp").read_text(encoding="utf-8")
    follow = (SRC / "runtime/engine_follow.cpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/main.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: exact `1` only, default off, one reader for the process, named for this arch.
    arm = between(heat, "inline bool qwen35_heat_evict_arm() {", "\n}\n")
    s.check(bool(arm), "the qwen35_heat_evict_arm reader is found")
    s.has(arm, 'std::getenv("HYPER_QWEN35_HEAT_EVICT")', "the arm env is named for this arch")
    s.has(arm, "v != nullptr && v[0] == '1' && v[1] == '\\0'",
          "exact `1` only, default OFF (unset, empty and `true` keep today's choice)")
    s.has(arm, "static const bool on", "the arm is read once for the process")
    s.lacks(arm, "atoi", "no loose parse: only the one exact word arms it")
    s.lacks(heat, "QWEN4_HEAT", "Qwen4's arm name is not copied")

    # --- 2. the state: a plain array beside use_/age_, zeroed at load, never seeded, never written out.
    s.has(engine_hpp, '#include "experts/session_heat.hpp"', "the engine includes the primitives by module")
    s.has(engine_hpp, "SessionHeat heat_;", "the session heat map is engine state")
    s.has(engine_hpp, "Fresh every session", "the map's lifetime is named: fresh every session")
    s.has(engine_hpp, "never seeded from prior_ and never written out",
          "the array refuses the profile seed and persistence by name")
    s.has(heat, "std::vector<std::uint32_t> use_;", "the count is a plain per-(layer, expert) array")
    s.has(heat, "std::vector<std::int64_t> last_fire_;", "the last-fire stamp is its own array")
    s.has(heat, "last_fire_.assign(experts, kNeverFired);",
          "a fresh map marks every expert never fired (the oldest stamp there is)")
    s.has(heat, "static constexpr std::int64_t kNeverFired = (std::numeric_limits<std::int64_t>::min)();",
          "the never-fired stamp sorts below any written-token counter")
    s.has(heat, "void reset(std::size_t experts) {", "one load entry sizes and zeroes the map")

    use_at = engine_cpp.find("use_.assign(layers_.size() * n_expert_, 0);")
    heat_at = engine_cpp.find("heat_.reset(layers_.size() * n_expert_);")
    s.check(0 <= use_at < heat_at, "heat is created beside use_ at load, zeroed")
    s.has(engine_cpp, "HYPER_QWEN35_HEAT_EVICT: the session heat map, zero at load", "the load sizing names the arm")
    s.eq(engine_cpp.count("heat_."), 3, "the engine touches heat at exactly three places (reset, two picks)")

    holders = set()
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in (".cpp", ".hpp", ".h", ".cu", ".cuh"):
            continue
        if "heat_." in path.read_text(encoding="utf-8"):
            holders.add(path.relative_to(SRC).as_posix())
    s.eq(holders, {"runtime/engine.cpp"},
         "heat_. is read only by the two counting sites; no profile/heat-map file can persist it")
    profile = between(engine_cpp, "void Engine::save_profile() const {", "\nvoid Engine::")
    s.lacks(profile, "heat_.", "save_profile never reads the session heat (no persistence)")
    live = between(engine_cpp, "void Engine::write_live_heat() const {", "\nvoid Engine::")
    s.lacks(live, "heat_.", "the persisted Heat Map feed is a separate structure, not this array")

    # --- 3. the choke points: moe() and moe_rows(), one increment each, nowhere counted twice.
    touch = between(engine_cpp, "if (!block_pass_) {\n                    ++use_[(size_t) il * n_expert_ + e];",
                    "if (n_swap_ > 0)")
    s.check(bool(touch), "the moe() use_ choke point is found")
    s.has(touch, "heat_.note_pick((size_t) il * n_expert_ + e, answer_written_)",
          "moe() stamps one heat pick per routed touch with the written-token counter")
    s.has(touch, "qwen35_heat_evict_arm()", "the moe() increment is arm-gated")
    s.has(touch, "a routed pick, GPU hit and", "moe() counts the GPU hit and the copy-in alike, by name")

    counted = between(engine_cpp, "    count_.assign((size_t) n_expert_, 0);", "    // Phase 2:")
    s.check(bool(counted), "the moe_rows() counting legs are found")
    s.has(counted, "if (qwen35_heat_evict_arm())", "the prompt fold is arm-gated (off: one bool, no loop)")
    s.has(counted, "heat_.note_pick((size_t) il * n_expert_ + (size_t) ids_[(size_t) i], answer_written_);",
          "moe_rows() counts the call's own routed ids, one pick each")
    s.has(counted, "the prompt path's one heat site", "the rows site names itself as the only prompt count")
    s.eq(engine_cpp.count("heat_.note_pick("), 2, "engine.cpp has exactly two heat increment sites")

    fold = between(follow, "void Engine::fold_read(int64_t n) {", "// HYPER_CARD_ROUTING:")
    s.check(bool(fold), "fold_read() is found")
    s.lacks(fold, "heat_.", "fold_read never recounts a read (moe_rows already counted its ids)")
    kept = between(engine_cpp, "void Engine::keep(int n) {", "\nvoid Engine::")
    s.check(bool(kept), "keep() is found")
    s.lacks(kept, "heat_.", "keep()'s policy replay never recounts the kept rows")
    s.lacks(follow, "heat_.", "the follower, the claims and the reads never count or rank heat")

    # --- 4. the one ranking: fewest picks, then oldest stamp.  No second term.
    colder = between(heat, "bool colder(std::size_t a, std::size_t b) const {", "\n    }")
    s.check(bool(colder), "the coldest comparator is found")
    s.has(colder, "const std::uint32_t ha = use(a), hb = use(b);", "the count is the first key")
    s.has(colder, "if (ha != hb) return ha < hb;", "lowest session use count wins")
    s.has(colder, "return last_fire(a) < last_fire(b);", "the older last-fire breaks a count tie")
    for term in ("recent_", "prior_", "expert_rating", "age_", "rating", "partner_"):
        s.lacks(colder, term, f"the ranking carries no second term ({term})")
    s.has(heat, "std::size_t coldest(const std::size_t* slots, std::size_t n) const {",
          "the coldest helper takes the caller's candidate list")
    s.has(heat, "if (slots[k] >= use_.size()) continue;", "an index outside the map is skipped, never read")
    s.has(heat, "or kNone when the map holds none of them", "an empty candidate list answers kNone")
    s.has(heat, "The caller does the excluding", "the exclusions stay with the caller, not in the helper")

    # --- 5. no behaviour change yet: the ranking has no caller; the victim choice is the owed port.
    for name, seg in (
        ("pool_victim", between(engine_cpp, "size_t Engine::pool_victim(int il) {", "void Engine::pool_run")),
        ("follow", between(follow, "void Engine::follow(int written) {", "// Phase 2:")),
        ("claim_swap", between(follow, "void Engine::claim_swap(Swap& s) {", "// R04: the copy on its way")),
    ):
        s.check(bool(seg), f"{name} is found")
        s.lacks(seg, "heat_.", f"{name} keeps today's victim/arrival choice (no heat yet)")
        s.lacks(seg, "coldest(", f"{name} does not call the coldest helper")
    s.eq(engine_cpp.count("qwen35_heat_evict_arm()"), 2,
         "the arm is read at the two counting sites only, never at a victim choice")
    callers = set()
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in (".cpp", ".hpp", ".h", ".cu", ".cuh"):
            continue
        if "coldest(" in path.read_text(encoding="utf-8"):
            callers.add(path.relative_to(SRC).as_posix())
    s.eq(callers, {"experts/session_heat.hpp"},
         "coldest() has no caller yet: the router-cache port is owed, not landed")

    # --- 6. the other engines keep their own path, and the binary that reads the arm prints it.
    for unit in ("qwen4/qwen4.hpp", "qwen4/runtime/engine.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        s.lacks((ARCH / unit).read_text(encoding="utf-8"), "QWEN35_HEAT", f"{unit} keeps its own path")
    s.has(main_cpp, "HYPER_QWEN35_HEAT_EVICT=1", "--help prints the arm this engine reads")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
