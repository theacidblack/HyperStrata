"""tests/core/qwen4_brain_evict_room_test.py - the evict block is unreachable at decode (HYPER_QWEN4_BRAIN_EVICT_ROOM).

The brain audit (TODO.md, 2026-12-10) proved F1.  Conductor::step() is handed the stock top-k's own
cap (`int cap = prefetch_k_ * n`, runtime/engine/experts/pool.cpp - 8 at one row, which is exactly the
view's candidate count), it clamps that into `room`, and it asks plan_preloads() for `room` preloads
too (experts/brain/conductor.cpp, the preload block).  The evict block then appends only while
`n_pre_ + n_evi_ < room`, so whenever the top-8 are not resident the preloads fill the room and the
evict appends are dropped - after being computed and sorted.  Under HYPER_BRAIN the stock pool_ahead()
yields to the brain, so the brain is the pool's sole claimant and the pool can only grow.

This slice arms the smallest faithful fix, off by default:

  experts/brain/conductor.hpp  the arm's rule (only 1/on/yes), read once per process; the .cpp adds
                               no environment read to the decision point.
  experts/brain/conductor.cpp  with the arm on, plan_preloads() is asked for `room` minus the evict
                               block's allowance, so a tick that fills the planner's room still leaves
                               the appends somewhere to land.  The allowance is the tick's own preload
                               depth (1..4, already clamped to the views the caller gave): one evict a
                               planned layer, the same one-swap-a-layer rate decay_round() writes; it
                               is trimmed to room - 1 and is zero for a one-action room.
  runtime/cli/defaults.hpp     kEnvBrainEvictRoomDefault = false and the --defaults row.
  runtime/cli/main.cpp         the --help line.

The fallback is the point: with the variable unset every assignment above leaves `evict_room` at 0,
`plan_room == room`, and the preload block, the evict block, the decay block and the return are
today's arithmetic statement for statement.  This arm does not move HYPER_BRAIN (on by owner order, pinned by
qwen4_brain_test) and does not touch the conductor's budget or readers (HYPER_QWEN4_BRAIN_READERS, a separate slice).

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
    s = Suite("qwen4_brain_evict_room")
    cond_hpp = (SRC / "experts/brain/conductor.hpp").read_text(encoding="utf-8")
    cond_cpp = (SRC / "experts/brain/conductor.cpp").read_text(encoding="utf-8")
    pool_cpp = (SRC / "runtime/engine/experts/pool.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- 1. The cap the fault is about: the caller's own top-k figure, not a second constant.
    s.has(pool_cpp, "int cap = prefetch_k_ * n;   // the work the stock top-k did: k experts of each row",
          "the cap is still the stock top-k's figure, so one row's room is one view's candidate count")
    s.has(pool_cpp, "if (cap > kActs) cap = kActs;", "and still clamped to the act array, as before")

    # --- 2. The arm's rule: only 1/on/yes, off by default, read once, in the header.
    s.eq(cond_hpp.count("HYPER_QWEN4_BRAIN_EVICT_ROOM"), 3,
         "the header names the arm exactly where its rule, its one reader and its member live")
    s.has(cond_hpp, "inline bool parse_evict_room_armed(const char* v) {",
          "the rule is a parse helper, the same shape as the stats arm's")
    s.has(cond_hpp, "if (v == nullptr || v[0] == '\\0') return false;",
          "unset and empty are off")
    s.has(cond_hpp, "return std::strcmp(v, \"1\") == 0 || std::strcmp(v, \"on\") == 0 || "
                     "std::strcmp(v, \"yes\") == 0;",
          "only 1/on/yes arms it; 0, off, no and any other word keep today's room")
    s.has(cond_hpp, "static const bool on = parse_evict_room_armed(std::getenv(\"HYPER_QWEN4_BRAIN_EVICT_ROOM\"));",
          "the arm is read once per process, so a run cannot change it between two layers")
    s.has(cond_hpp, "bool evict_room_on_ = false;", "the object's member starts off (the default is off)")
    s.has(cond_cpp, "evict_room_on_ = evict_room_on();",
          "the conductor reads the arm once, in its constructor")
    s.lacks(cond_cpp, 'std::getenv("HYPER_QWEN4_BRAIN_EVICT_ROOM")',
            "the decision point adds no environment read: the arm is the header's")
    s.eq(cond_cpp.count("std::getenv("), 2,
         "the conductor still reads exactly its two older arms (ACTIVATION, CACHE_DECAY)")

    # --- 3. The reserved-room arithmetic, at the exact site in step().
    s.has(cond_cpp, "int evict_room = 0;", "the allowance is zero unless the arm is on")
    s.has(cond_cpp, "if (evict_room_on_ && room > 1) {",
          "the arm reserves nothing in a one-action room, so that tick keeps today's single preload")
    s.has(cond_cpp, "evict_room = depth > 0 ? depth : 1;",
          "the allowance is the tick's preload depth: one evict a planned layer")
    s.has(cond_cpp, "if (evict_room > room - 1) evict_room = room - 1;",
          "never the whole room: the planner keeps at least one slot of the cap")
    s.has(cond_cpp, "const int plan_room = room - evict_room;",
          "the planner is asked for the caller's room minus the allowance")
    s.has(cond_cpp, "const int n_pick = plan_preloads(t.views, depth, plan_room, picks_.data());",
          "plan_preloads is called with plan_room, at the same site as before")
    s.has(cond_cpp, "for (int i = 0; i < n_pick && n_pre_ < plan_room; ++i) {",
          "and the preload block stops at plan_room, so the reserved slots stay free")
    s.has(cond_cpp, "for (int i = 0; i < n_evi_buf && n_pre_ + n_evi_ < room; ++i) {",
          "the evict append still tests the caller's room, unchanged")
    s.eq(cond_cpp.count("for (int i = 0; i < n_evi_buf && n_pre_ + n_evi_ < room; ++i) {"), 1,
         "there is one evict append site, and it is the one the reservation funds")
    s.eq(cond_cpp.count("plan_preloads(t.views, depth, "), 1,
         "there is one planner call, and it is the one plan_room feeds")
    s.has(cond_cpp, "n_dec = brain_.adapt(decs_.data(), room);",
          "the brain's evict intent is still gathered at the caller's room, not the planner's")

    # The room block sits after the caller's cap is clamped and before the planner call it feeds.
    cap_at = cond_cpp.find("int room = cap;")
    evict_room_at = cond_cpp.find("int evict_room = 0;")
    plan_at = cond_cpp.find("const int n_pick = plan_preloads(t.views, depth, plan_room, picks_.data());")
    append_at = cond_cpp.find("for (int i = 0; i < n_evi_buf && n_pre_ + n_evi_ < room; ++i) {")
    s.check(cap_at >= 0, "the caller's cap is still clamped into room")
    s.check(evict_room_at > cap_at, "the allowance is computed after the room it is taken from")
    s.check(plan_at > evict_room_at, "the allowance feeds the planner call that follows it")
    s.check(append_at > plan_at, "and the evict append still runs after both")

    # --- 4. Fallback: with the arm off, nothing but the allowance changes, and it is zero.
    s.eq(cond_cpp.count("evict_room = "), 3,
         "the allowance has exactly one initialiser and two armed assignments, no third writer")
    s.has(cond_cpp, "// HYPER_QWEN4_BRAIN_EVICT_ROOM: the share of `room` the evict block may append in.",
          "the rule is stated in the code it acts in, with the arm off as the stated default")
    s.has(cond_cpp, "if (decay_due && out && room > total)\n        decayed = decay_round(t, out + total, room - total, out, total);",
          "the decay re-rank is still funded from the caller's room, untouched")
    s.has(cond_cpp, "return total + decayed;",
          "the returned count is still the preloads plus the appended evicts plus the decay block")

    # The two older arms of this function are not this slice's: HYPER_BRAIN stays off.
    s.has(engine_hpp, "bool brain_on_ = false;", "HYPER_BRAIN's member is still false")
    s.has(load_cpp, 'const char* v = std::getenv("HYPER_BRAIN");', "HYPER_BRAIN's reader is unchanged")
    s.has(defaults, "inline constexpr bool kEnvBrainDefault = false;", "HYPER_BRAIN is printed as off (2026-12-11 rot A/B)")

    # --- 5. Registration: the arm is printed by --defaults and --help.
    s.has(defaults, '#include "experts/brain/conductor.hpp"',
          "the row asks the header that owns the rule, so defaults.hpp can call it")
    s.has(defaults, "inline constexpr bool kEnvBrainEvictRoomDefault = false;",
          "the arm's compiled default is printed as off")
    s.has(defaults, "inline std::string default_brain_evict_room(const Args&) {",
          "the row has one reader function")
    s.has(defaults, "static_assert(!kEnvBrainEvictRoomDefault, \"the evict-room arm is off by default\");",
          "the compiled default and the reader's answer cannot drift apart")
    s.has(defaults, "return default_on_off(hyper::expert_brain::parse_evict_room_armed(nullptr));",
          "the row asks the header's own rule, never a second copy of it")
    s.has(defaults, '{"brain-evict-room", default_brain_evict_room,',
          "the arm has a --defaults row")
    s.has(defaults, "reserves the evict block's room inside the tick's cap",
          "the row says what the arm changes")
    s.eq(main_cpp.count("HYPER_QWEN4_BRAIN_EVICT_ROOM"), 1,
         "the --help line names the arm once")
    s.has(main_cpp, "off: =1 reserves the evict block's room inside the tick's cap, so a",
          "the --help line says it is off and what =1 does")
    s.has(main_cpp, "unset asks the planner for all of it",
          "and names the whole-cap behaviour it replaces")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
