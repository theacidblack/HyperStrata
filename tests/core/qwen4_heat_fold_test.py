"""tests/core/qwen4_heat_fold_test.py - the session heat folds into the persisted heat map at unload.

Session lifecycle (expert-flow blueprint 2026-12-11, sections 5-6): `heat_use_` is a plain per-(layer,
expert) use count for THIS process, zeroed at load (load/alloc.cpp), incremented at the two routed-pick
choke points (moe.cpp's classification, rows.cpp's count_ fold), and dead with the process unless the
unload writes it.  The heat map writer (load/profile.cpp, write_heat_map(), save_profile()'s first act)
builds the file from this session's live view and then folds `heat_use_` into it with
`hyper::expert_brain::fold_session()` (experts/brain/heat_map.cpp) before trim() and encode().  The next
session reads the file into `heat_prior_`, which only ORDERS the initial cache fill (HYPER_EXPERT_PRELOAD);
the live counter is never seeded from it, so every session still learns from zero.

The fold's law: decay the map by the rows argument first (the same half-life decay() uses), then each
counted pair gains `count * heat_per_use` heat, `count` visits (saturating; the writer passes
count_visits=false because its rows already wrote prior_ + use_, and heat_use_ counts the same routed
picks as use_), and the later of its last_seen and the written-token clock.  A counted pair with no row
is created at tier Out.  The map stays sorted by (layer, expert).

Source-shape only: no card, no model, no build, no file written here.  Fails on revert of the fold call,
the fold's arithmetic, the double-visit refusal, the never-seeded load side or the zero-at-load line.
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
    s = Suite("qwen4_heat_fold")
    heat_hpp = (SRC / "experts/brain/heat_map.hpp").read_text(encoding="utf-8")
    heat_cpp = (SRC / "experts/brain/heat_map.cpp").read_text(encoding="utf-8")
    profile = (SRC / "runtime/engine/load/profile.cpp").read_text(encoding="utf-8")
    load = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")

    # --- 1. the fold function: declared in the heat map's header, one pure map transform.
    decl = between(heat_hpp, "int fold_session(Map& m,", ");")
    s.check(bool(decl), "heat_map.hpp declares fold_session()")
    for name in ("counts", "layers", "n_expert", "rows", "clock", "heat_per_use", "half_life_rows",
                 "count_visits"):
        s.has(decl, name, f"fold_session() names its `{name}` argument")
    s.has(decl, "const std::uint32_t* counts", "fold_session() reads the session counts, it owns no array")
    s.has(decl, "double half_life_rows = Map::kHalfLifeRows",
          "the fold decays with the map's own half-life by default")
    s.has(heat_hpp, "Returns how many rows the fold added", "the return value is the rows gained")
    s.has(heat_hpp, "#include <cstdint>", "the header carries the fixed-width count type it reads")

    # --- 2. the fold's arithmetic: decay first, then add heat, saturate visits, stamp, sort.
    fold = between(heat_cpp, "int fold_session(Map& m,", "\nbool save(")
    s.check(bool(fold), "heat_map.cpp defines fold_session()")
    decay_at = fold.find("decay(m, rows, half_life_rows);")
    loop_at = fold.find("for (std::size_t il = 0; il < layers; ++il) {")
    s.check(0 <= decay_at < loop_at, "the fold decays the map before it adds any session count")
    s.has(fold, "const std::uint32_t count = counts[il * n_expert + e];",
          "a count is read per (layer, expert), the session's own index")
    s.has(fold, "if (count == 0) continue;", "a zero count adds nothing (arm off changes no byte)")
    s.has(fold, "static_cast<double>(d.heat) + static_cast<double>(count) * per_use",
          "an existing row's heat gains count * heat_per_use")
    s.has(fold, "d.heat = h > top ? std::numeric_limits<float>::max() : static_cast<float>(h);",
          "a folded heat is clamped back to a finite float, as decay() clamps")
    s.has(fold, "if (count_visits) {", "visits are the caller's choice, so a writer that counted the same picks adds none")
    s.has(fold, "visits > visits_top ? visits_top : visits",
          "folded visits saturate at the unsigned int range, as decode() clamps a text value")
    s.has(fold, "if (clock > d.last_seen) d.last_seen = clock;",
          "the later written-token clock wins the stamp")
    s.has(fold, "row.tier = static_cast<unsigned char>(Tier::Out);",
          "a counted pair with no row is created cold, tier Out")
    s.has(fold, "if (layers > static_cast<std::size_t>(std::numeric_limits<int>::max())",
          "a map wider than an Entry's int pair is refused, not truncated")
    sort_at = fold.rfind("std::sort(m.entries.begin(), m.entries.end()")
    s.check(0 <= sort_at, "the fold leaves the map sorted by (layer, expert)")

    # --- 3. the unload writer calls it once, before trim/encode, and only with the session counts.
    save = between(profile, "void Engine::save_profile() const {", "\nvoid Engine::write_live_heat() const {")
    s.check(bool(save), "save_profile() is found")
    heat_write_at = save.find("write_heat_map();")
    s.check(0 <= heat_write_at, "save_profile(), the unload path, writes the heat map first")
    writer = between(profile, "void Engine::write_heat_map() const {", "\n}  // namespace hyper")
    s.check(bool(writer), "write_heat_map() is found")
    s.eq(writer.count("hyper::expert_brain::fold_session("), 1, "the writer folds the session exactly once")
    call_at = writer.find("hyper::expert_brain::fold_session(")
    trim_at = writer.find("hyper::expert_brain::trim(m);")
    encode_at = writer.find("hyper::expert_brain::encode(m, text)")
    s.check(0 <= call_at < trim_at < encode_at, "the fold lands before trim() and encode(), so the file carries it")
    s.has(writer, "heat_use_.data()", "the fold is handed the session counter")
    s.has(writer, "heat_use_.size() == ne_all", "the fold runs only when the counter covers the whole shape")
    s.has(writer, "hyper::expert_brain::Map::kHalfLifeRows, false);",
          "the writer passes count_visits=false: prior_ + use_ already carries the session's touches")

    # --- 4. load side: the file only orders the fill; the live counter is never seeded from it.
    s.lacks(load, "heat_use_", "load.cpp never names the session counter (no seed, no write)")
    s.lacks(profile, "heat_use_[", "profile.cpp writes no heat_use_ element (it only reads .data()/.size())")
    s.has(profile, "hyper::expert_brain::fold_session(m, heat_use_.data()",
          "the only profile.cpp use of heat_use_ is the fold-back call")
    s.has(load, "if (!arm_off && opt_.expert_policy == 0 && heat_prior_.size() == ne_all) {",
          "heat_prior_ reaches the cache through the HYPER_EXPERT_PRELOAD ordering arm")
    s.has(load, "const float hot = heat_prior_[i] / (float) kHotScale;",
          "the seed is the hot term's scale, the ordering's input, never a count")
    s.lacks(between(load, "if (!arm_off && opt_.expert_policy == 0", "warm_on_load_ = true;"), "heat_use_",
            "the preload seed touches recent_, never the live counter")
    s.has(engine_hpp, "nothing folds back into heat_use_", "engine.hpp states the fold-back direction by name")

    # --- 5. zero at load is still the law: created beside use_, zero, never assigned a value at load.
    s.has(alloc, "heat_use_.assign(layers_.size() * n_expert_, 0);",
          "load/alloc.cpp still zeroes the session heat at load")
    s.has(alloc, "HYPER_QWEN4_HEAT_EVICT: session heat, zero at load",
          "the zero-at-load line still names its arm")
    s.lacks(alloc, "heat_use_[", "load writes no count value into an element")

    # --- 6. one engine learns the fold; the other three keep their own path.
    s.has(heat_cpp, "namespace hyper::expert_brain {",
          "the fold is the brain map's own function, no new shared layer")
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("fold_session" not in text, f"{unit} keeps its own path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
