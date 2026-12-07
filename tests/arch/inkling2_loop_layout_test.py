"""tests/arch/inkling2_loop_layout_test.py - the loop layout is accepted, and the unit reads it.

`inkling2_loop` is the Inkling 2 family in its 24-layer looped-core layout, not a refused arch.
The engine registers the string and maps it to the Inkling 2 unit; the server resolves it to the
`inkling2` family; the unit tells the two layouts apart and refuses a loop that does not fit.
docs/ARCHITECTURE.md must say that, not the opposite.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]


def main() -> int:
    s = Suite("inkling2_loop_layout")
    engine = (DEV / "src/hyper/arch/inkling2/runtime/engine.cpp").read_text(encoding="utf-8")
    unit = (DEV / "src/hyper/arch/inkling2/model/inkling2.cpp").read_text(encoding="utf-8")
    serve = (DEV / "serve/archs.py").read_text(encoding="utf-8")
    arch_md = (DEV / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")

    # The engine registers the loop string and maps it to the Inkling 2 unit, under the family name.
    s.check(bool(re.search(r'\{"inkling2_loop",\s*Family::kInkling2,\s*"Inkling 2"\}', engine)),
            "the engine registers inkling2_loop as Inkling 2")

    # The server resolves it to the same family, so the template and call format follow it.
    s.eq(re.search(r'"inkling2_loop":\s*"(\w+)"', serve).group(1), "inkling2",
         "the server resolves inkling2_loop to the inkling2 family")

    # The unit treats only the root name as the root layout; the loop name takes the looped path.
    s.check('root_layout_ = arch && arch->s == "inkling2"' in unit,
            "inkling2.cpp picks the root layout by the inkling2 name alone")
    for key in ('"loop.start"', '"loop.end"', '"loop.count"', '"loop.gate_rank"'):
        s.has(unit, key, f"inkling2.cpp reads the loop layout key {key}")

    # A file that does not fit its own loop description is refused, and the refusal names the layout.
    s.has(unit, "block_count does not agree with its layers, loop core and passes",
          "the root block_count refusal names the layers, loop core and passes")
    s.has(unit, "a loop core of more than two blocks is not supported", "a wide loop core is refused")
    s.has(unit, "a loop of a varying number of passes is not supported", "a varying pass count is refused")

    # The page says the truth: both strings are registered and both layouts load.
    table_row = next((ln for ln in arch_md.splitlines() if ln.startswith("| Inkling 2 |")), "")
    s.check("inkling2_loop" in table_row, "ARCHITECTURE.md names inkling2_loop in the Inkling 2 row")
    s.lacks(table_row, "refused", "ARCHITECTURE.md does not refuse the loop arch in the family table")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
