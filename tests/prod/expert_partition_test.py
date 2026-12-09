"""tests/prod/expert_partition_test.py - one model, split between VRAM and RAM, each expert once.

The engine's expert placement is a partition: the experts the card holds live in VRAM, the rest are
the RAM side, and no byte is kept on both sides.  Two places carry that law and are easy to undo by
accident:

  * start_warm() builds its RAM candidate list over `layers_` and skips every expert a slot already
    holds (`if (L.slot[e]) continue;`).  Without the skip the warm reads the whole file, so the card's
    experts are read and held in RAM as well.
  * fill_expert_cache() copies each RAM-resident expert to the card and registers its source pages in
    `uploaded_`, which load() drops after the copy lands.  Without the registration the source pages
    of the card's experts stay in the OS file cache, a second copy of the VRAM set.

Every family's unit carries this code, so the law is checked once here, on the Qwen4 unit (the
reference), not per arch.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]


def body(text: str, start: str, stop: str) -> str:
    a = text.index(start)
    b = text.index(stop, a)
    return text[a:b]


def main() -> int:
    s = Suite("expert_partition")
    # runtime/engine.cpp was split (2026-12-09); the partition code spans load/weights.cpp (start_warm),
    # load/experts_fill.cpp (fill_expert_cache), stage.cpp, load.cpp and prompt.cpp, read in that order so
    # each body() slice finds its own stop marker.
    unit = DEV / "src/hyper/arch/qwen4/runtime/engine"
    engine = "".join((unit / p).read_text(encoding="utf-8")
                     for p in ("load/weights.cpp", "load/experts_fill.cpp", "stage.cpp",
                               "load.cpp", "prompt.cpp"))

    # The RAM warm's candidate loop skips the experts a slot holds.
    warm = body(engine, "void Engine::start_warm(bool sync)", "void Engine::fill_expert_cache()")
    s.check("for (int e = 0; e < n_expert_; ++e) {" in warm, "start_warm() walks every expert")
    s.check("if (L.slot[(size_t) e]) continue;" in warm,
            "start_warm() skips the experts the card holds (the RAM side is what VRAM does not)")

    # The card's experts are copied from the mapping and their source pages are dropped at load.
    fill = body(engine, "void Engine::fill_expert_cache()", "void Engine::ensure_stage()")
    s.check("uploaded_.emplace_back(g_src, L.gu_bytes);" in fill and
            "uploaded_.emplace_back(d_src, L.d_bytes);" in fill,
            "fill_expert_cache() registers the card's source pages for dropping")
    load = body(engine, "void Engine::load(const Options& o)", "bool Engine::read(")
    s.check("for (const auto& [p, n] : uploaded_) drop_pages(p, n);" in load,
            "load() drops the pages of every expert the card took, so RAM keeps no second copy")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
