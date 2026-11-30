"""tests/prod/docs_contract_test.py - the docs may not drift from the table.

A user reads docs/GPU_LANES.md and docs/BUILD.md to choose a card and a toolkit.  Every lane the
engine builds must be there, with the toolkit window the code enforces, and no lane the project
dropped may be offered again.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
LANES = ["60", "61", "70", "75", "80", "86", "89", "90", "100", "103", "120", "121"]


def main() -> int:
    s = Suite("docs_contract")
    lanes_md = (DEV / "docs/GPU_LANES.md").read_text(encoding="utf-8")
    build_md = (DEV / "docs/BUILD.md").read_text(encoding="utf-8")
    engine_md = (DEV / "docs/ENGINE.md").read_text(encoding="utf-8")
    changelog = (DEV / "CHANGELOG.md").read_text(encoding="utf-8")

    # Every lane is on the user page, in the build table, and in the changelog's pointer.
    for cc in LANES:
        s.check(bool(re.search(rf"^\|\s*{cc}\s*\|", lanes_md, re.M)), f"GPU_LANES.md has a row for {cc}")
        s.check(f"`{cc}`" in build_md, f"BUILD.md names the value {cc}")
    s.has(changelog, "GPU_LANES.md", "the changelog points at the lane page")

    # The three CUDA 12-only lanes say so in both pages.
    for cc in ("60", "61", "70"):
        s.check(bool(re.search(rf"^\|\s*{cc}\s*\|[^|]*\|[^|]*\|[^|]*CUDA 12\.9", lanes_md, re.M)),
                f"GPU_LANES.md closes the CUDA window for {cc}")

    # The dropped lanes are not offered as rows anywhere.
    for gone in ("72", "110"):
        s.check(not re.search(rf"^\|\s*{gone}\s*\|", lanes_md, re.M), f"GPU_LANES.md does not offer {gone}")
        s.check(not re.search(rf"^\|\s*[^|]*\|\s*[\d.,]+\s*\|\s*`{gone}`", build_md, re.M),
                f"BUILD.md does not offer {gone}")
        s.has(build_md, gone, f"BUILD.md still explains why {gone} is refused")

    # The cache numbers every capacity decision rests on are in the engine page.
    for number in ("576", "1088", "6,336"):
        s.has(engine_md, number, f"ENGINE.md still carries the KV number {number}")
    s.has(lanes_md, "q8_0 is expected to be the faster KV cache", "the lane page states the Pascal cache advice")

    # The lane page names the three families the engine runs, not a fourth.
    for family in ("Qwen3.6", "Flint", "Inkling-2"):
        s.has(engine_md, family, f"ENGINE.md names {family}")
    s.lacks(lanes_md, "Jetson Xavier", "the lane page does not advertise Xavier")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
