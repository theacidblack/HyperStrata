"""tests/gpu/lane_matrix_test.py - the three places a lane is written down must agree.

The engine's table decides what a build can do.  The lab's table decides what the TUI tells the user.
The docs table is what a person reads before buying a card.  They are three copies of one fact, and
a drift between them is how a user is told an RTX 5090 is fine on CUDA 12.8 when it is not.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
EXPECTED = ["60", "61", "70", "75", "80", "86", "89", "90", "100", "103", "120", "121"]


def engine_rows() -> dict[str, dict]:
    text = (DEV / "src/core/gpu_lane.cpp").read_text(encoding="utf-8")
    # {60, "Pascal (GP100)", "Tesla P100, Quadro GP100", 8, 0, 12, 9, 49152, 64, 2048, ...
    pat = re.compile(
        r'\{\s*(\d+),\s*"([^"]+)",\s*"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),', re.S
    )
    out = {}
    for m in pat.finditer(text):
        cc = m.group(1)
        out[cc] = {
            "family": m.group(2),
            "cards": m.group(3),
            "cuda_last": (int(m.group(6)), int(m.group(7))),
        }
    return out


def lab_rows() -> dict[str, dict]:
    text = (DEV / "launcher/legacy/lab/platform.ps1").read_text(encoding="utf-8")
    pat = re.compile(r'Cc = "(\d+)";\s*Family = "([^"]+)";\s*Cuda = "([^"]+)"')
    return {m.group(1): {"family": m.group(2), "cuda": m.group(3)} for m in pat.finditer(text)}


def doc_rows() -> list[str]:
    text = (DEV / "docs/GPU_LANES.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\|\s*(\d+)\s*\|\s*[\d.]+\s*\|", text, re.M)
    return rows


def main() -> int:
    s = Suite("lane_matrix")
    eng, lab, doc = engine_rows(), lab_rows(), doc_rows()

    s.eq(len(eng), 12, "the engine table has twelve lanes")
    s.eq(sorted(eng), sorted(EXPECTED), "the engine lanes are the offered twelve")
    s.eq(sorted(lab), sorted(EXPECTED), "the lab lanes are the offered twelve")
    s.eq(sorted(doc), sorted(EXPECTED), "the docs lanes are the offered twelve")
    s.eq(sorted(eng), sorted(lab), "the engine and the lab list the same lanes")
    s.eq(sorted(eng), sorted(doc), "the engine and the docs list the same lanes")

    for cc in EXPECTED:
        s.eq(lab[cc]["family"], eng[cc]["family"], f"lane {cc} has one family name")
        last = eng[cc]["cuda_last"]
        if last == (0, 0):
            s.eq(lab[cc]["cuda"], "current", f"lane {cc} is still current in the lab")
        else:
            s.eq(lab[cc]["cuda"], f"{last[0]}.{last[1]}", f"lane {cc} toolkit window matches the lab")

    # The three lanes CUDA 13 dropped are the only ones with a closed window.
    closed = [cc for cc in EXPECTED if eng[cc]["cuda_last"] != (0, 0)]
    s.eq(sorted(closed), ["60", "61", "70"], "only 6.x and 7.0 are closed to CUDA 13")

    # Cards dropped from the offer must appear nowhere as a lane.
    for gone in ("72", "110", "87", "88"):
        s.check(gone not in eng, f"lane {gone} is not offered by the engine")
        s.check(gone not in lab, f"lane {gone} is not offered by the lab")
        s.check(gone not in doc, f"lane {gone} is not offered by the docs")

    # Every lane has real card names and no empty cell.
    for cc in EXPECTED:
        s.check(bool(eng[cc]["cards"].strip()), f"lane {cc} names its cards")
        s.check(bool(eng[cc]["family"].strip()), f"lane {cc} names its family")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
