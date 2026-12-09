#!/usr/bin/env python3
"""Print the expert coverage curve from a persisted expert heat map.

Read-only.  Opens one file, prints to stdout, writes nothing.

Two on-disk forms are understood, both produced by the Qwen4 engine:

* ``*.heat`` - the tiered brain's heat map (format ``hyper-expert-heat <v>``,
  see ``arch/qwen4/experts/brain/heat_map.cpp``).  Columns:
  ``layer expert heat last_seen visits tier``.  The heat is the decayed score
  the cache is seeded from, so it is the weight this tool ranks by.
* ``expert-profile.txt`` / ``*.live`` - the persisted expert profile
  (``hyper-expert-profile <v>`` / ``hyper-expert-live <v>``).  Columns end in
  ``used hot ...``; ``hot`` is the same selection heat in whole counts.  Used
  only because a run may not have written a ``.heat`` file yet.

Coverage is counted over individual (layer, expert) rows sorted by heat,
hottest first: "top N experts" is N such rows across the whole model, and an
expert at 1.80 MiB is resident once per row.

Usage:
    python dev/tools/heat_coverage.py [PATH]

With no PATH, the workspace is searched for ``*.heat`` (the newest file wins);
if none exists, the ``expert-profile.txt`` with the most rows under
``hyper-lab/packs`` is used, and the source is named on stdout.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

MIB_PER_EXPERT = 1.80
BOOKKEEPING_BYTES = 4  # one 4-byte slot a cached row
MIB = 1024.0 * 1024.0

TOP_STEPS = (64, 128, 256, 512, 1024, 2048)
THRESHOLDS = (60, 70, 80, 90, 95)
REPORT_LAYERS = (0, 10, 20, 30, 39)

# Bounded search roots for auto-discovery.  Heavy, generated or foreign trees
# are skipped so a read-only lookup never walks the whole disk.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".pytest_cache",
    "venv", ".venv", "build", "build-hyper", "artifacts", "_deps",
}


@dataclass
class HeatMap:
    path: str
    kind: str                     # "heat", "profile" or "live"
    version: int = 0
    model_arch: str = ""
    layers: int = 0
    experts: int = 0
    routed: int = 0
    rows: dict[tuple[int, int], float] = field(default_factory=dict)

    @property
    def entries(self) -> int:
        return len(self.rows)

    @property
    def total(self) -> float:
        return sum(self.rows.values())


def _read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def parse_heat(path: Path) -> HeatMap:
    """Parse a heat map, profile or live feed by its header line."""
    text = _read_text(path)
    lines = text.splitlines()
    nonblank = [ln.strip() for ln in lines if ln.strip()]
    if not nonblank:
        raise ValueError(f"{path.name}: empty file")

    head = nonblank[0]
    map_ = HeatMap(path=str(path), kind="heat")

    if head.startswith("hyper-expert-heat "):
        map_.version = int(head.rsplit(" ", 1)[1])
        body_start = next((i for i, ln in enumerate(nonblank)
                           if ln.startswith("layer expert")), None)
        if body_start is None:
            raise ValueError(f"{path.name}: no column header")
        for line in nonblank[1:body_start]:
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            key, val = parts
            if key == "model-arch":
                map_.model_arch = val
            elif key == "model-layer":
                map_.layers = int(val)
            elif key == "model-expert":
                map_.experts = int(val)
            elif key == "model-routed":
                map_.routed = int(val)
        for line in nonblank[body_start + 1:]:
            parts = line.split()
            if len(parts) != 6:
                continue
            layer, expert = int(parts[0]), int(parts[1])
            heat = float(parts[2])
            map_.rows[(layer, expert)] = heat
        return map_

    if (head.startswith("hyper-expert-profile ") or head.startswith("strata-expert-profile ")
            or head.startswith("hyper-expert-live ") or head.startswith("strata-expert-live ")):
        map_.kind = "profile" if "profile" in head else "live"
        map_.version = int(head.rsplit(" ", 1)[1])
        body_start = next((i for i, ln in enumerate(nonblank)
                           if ln.startswith("layer ")), None)
        if body_start is None:
            raise ValueError(f"{path.name}: no column header")
        for line in nonblank[1:body_start]:
            parts = line.split(" ", 1)
            if len(parts) != 2:
                continue
            key, val = parts
            if key == "model-arch":
                map_.model_arch = val
            elif key == "model-layer":
                map_.layers = int(val)
            elif key == "model-expert":
                map_.experts = int(val)
            elif key == "model-routed":
                map_.routed = int(val)
        # profile: "layer expert used hot"; live: "layer expert used hot vram age".
        # hot is field 3 in both.
        for line in nonblank[body_start + 1:]:
            parts = line.split()
            if len(parts) < 3:
                continue
            layer, expert = int(parts[0]), int(parts[1])
            # "used hot" when present; a legacy one-count row has no hot.
            hot = float(parts[3]) if len(parts) >= 4 else float(parts[2])
            map_.rows[(layer, expert)] = hot
        return map_

    # Legacy format 1: no header at all, records start on the first line
    # ("layer expert count").  The one count is the used weight.
    if head[:1].isdigit():
        map_.kind = "profile"
        map_.version = 1
        for line in nonblank:
            parts = line.split()
            if len(parts) < 3:
                continue
            layer, expert = int(parts[0]), int(parts[1])
            map_.rows[(layer, expert)] = float(parts[-1])
        return map_

    raise ValueError(f"{path.name}: not a heat map or expert profile")


def _find_heat_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if name.endswith(".heat"):
                found.append(Path(base) / name)
    return found


def _find_profiles(root: Path) -> list[Path]:
    packs = root / "hyper-lab" / "packs"
    if not packs.is_dir():
        return []
    return [p / "expert-profile.txt" for p in packs.iterdir()
            if p.is_dir() and (p / "expert-profile.txt").is_file()]


def _arch_of(path: Path) -> str:
    for line in _read_text(path).splitlines()[:20]:
        if line.startswith("model-arch"):
            return line.split(" ", 1)[1].strip() if " " in line else ""
    return ""


def discover(root: Path) -> tuple[Path, str]:
    """Newest .heat; else the Qwen4 profile, else the profile with most rows.

    Several families share ``hyper-lab/packs``.  This tool reads the Qwen4
    heat, so a qwen4exp profile wins over a larger profile from another model.
    """
    heat = _find_heat_files(root)
    if heat:
        heat.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return heat[0], "heat"
    best: Path | None = None
    best_key = (-1, -1)
    for profile in _find_profiles(root):
        try:
            text = _read_text(profile)
            rows = sum(1 for ln in text.splitlines() if ln[:1].isdigit())
            arch = _arch_of(profile)
        except OSError:
            continue
        key = (1 if arch == "qwen4exp" else 0, rows)
        if key > best_key:
            best, best_key = profile, key
    if best is None:
        raise FileNotFoundError("no .heat file and no expert-profile.txt under hyper-lab/packs")
    return best, "profile"


def needed_for(rows: list[float], total: float, percent: float) -> int | None:
    """How many hottest rows reach percent of total, or None if unreachable."""
    if total <= 0:
        return None
    want = total * percent / 100.0
    acc = 0.0
    for i, value in enumerate(rows, 1):
        acc += value
        if acc >= want:
            return i
    return None


def mib_for(entries: int) -> float:
    return entries * MIB_PER_EXPERT + entries * BOOKKEEPING_BYTES / MIB


def print_curve(title: str, rows: list[float], total: float, indent: str = "  ") -> None:
    n = len(rows)
    print(f"{indent}{title}: entries={n}  total_heat={total:.3f}")
    if total <= 0:
        print(f"{indent}  (no heat)")
        return
    print(f"{indent}  top-N experts -> % of total heat")
    for step in TOP_STEPS:
        take = min(step, n)
        acc = 0.0
        for value in rows[:take]:
            acc += value
        pct = 100.0 * acc / total
        print(f"{indent}    top {step:>5}: {pct:6.2f}%  (rows present {take}, {mib_for(take):7.1f} MiB resident)")
    print(f"{indent}  experts needed for coverage")
    for pct in THRESHOLDS:
        need = needed_for(rows, total, pct)
        if need is None:
            print(f"{indent}    {pct:>3}%: unreachable")
        else:
            print(f"{indent}    {pct:>3}%: {need:>6} experts  {mib_for(need):8.2f} MiB (1.80 MiB + 4 B each)")


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[2]
    if len(argv) > 1:
        path = Path(argv[1])
    else:
        try:
            path, _ = discover(root)
        except FileNotFoundError as err:
            print(f"heat coverage: {err}", file=sys.stderr)
            return 2

    try:
        map_ = parse_heat(path)
    except (OSError, ValueError) as err:
        print(f"heat coverage: {err}", file=sys.stderr)
        return 2

    if not map_.rows:
        print(f"heat coverage: {path} holds no rows", file=sys.stderr)
        return 2

    # Rank rows hottest first; a stable tie keeps the lower (layer, expert),
    # matching top_entries() in heat_map.cpp.
    ordered = sorted(map_.rows.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    rows = [value for _, value in ordered]
    total = sum(rows)

    label = {"heat": "heat map", "profile": "expert profile (hot column)",
             "live": "live expert feed (hot column)"}[map_.kind]
    print("heat coverage")
    print(f"source: {path}")
    print(f"form:   {label}")
    if map_.model_arch or map_.layers or map_.experts:
        print(f"model:  arch={map_.model_arch or '?'} layers={map_.layers} "
              f"experts={map_.experts} routed={map_.routed}")
    print(f"unit:   {MIB_PER_EXPERT:.2f} MiB a resident expert + "
          f"{BOOKKEEPING_BYTES} B a row")

    print()
    print("whole model")
    print_curve("all layers", rows, total)

    # Group by layer for the per-layer pass.
    by_layer: dict[int, list[float]] = {}
    for (layer, _expert), value in map_.rows.items():
        by_layer.setdefault(layer, []).append(value)

    print()
    print("per layer")
    for layer in REPORT_LAYERS:
        if layer not in by_layer:
            print(f"  layer {layer}: (absent)")
            continue
        layer_rows = sorted(by_layer[layer], reverse=True)
        layer_total = sum(layer_rows)
        print_curve(f"layer {layer}", layer_rows, layer_total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
