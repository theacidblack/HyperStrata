"""Read and write the Build page choices in ``build.json``.

The file keeps the legacy key names (``arch``, ``jobs``, ``dir``, ``cuda``,
``generator``, ``sm60``, ``extra``, ``isa``) so an old lab file still opens.
``lane`` is the one new key: it records the lane a successful build made, which
is what the top-bar chip and the Engine page read.  A failed build never calls
:func:`record_success`, so the old lane and the old chip stay.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import plan


@dataclass(frozen=True)
class BuildSettings:
    lanes: tuple[int, ...] = ()
    toolkit: str = "auto"
    floor: str = "auto"
    dir: str = "build-hyper"
    jobs: str = ""
    extra: str = ""
    vision: str = "1"

    @property
    def arch_text(self) -> str:
        if not self.lanes:
            return "auto"
        return ";".join(str(lane) for lane in self.lanes)


def defaults(cores: int = 0) -> BuildSettings:
    jobs = max(2, cores - 1) if cores else 2
    return BuildSettings(jobs=str(jobs))


def _read(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def load(lab: Any, cores: int = 0) -> BuildSettings:
    path = Path(lab.build_file)
    raw = _read(path)
    if not raw:
        return defaults(cores)
    base = defaults(cores)
    arch = str(raw.get("arch") or "auto").strip()
    lanes = tuple(plan.arch_bases(arch)) if arch.lower() != "auto" else ()
    return BuildSettings(
        lanes=lanes,
        toolkit=str(raw.get("cuda") or "auto").strip() or "auto",
        floor=str(raw.get("isa") or "auto").strip() or "auto",
        dir=str(raw.get("dir") or base.dir).strip() or base.dir,
        jobs=str(raw.get("jobs") or base.jobs).strip() or base.jobs,
        extra=str(raw.get("extra") or ""),
        vision=str(raw.get("vision") or "1"),
    )


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if path.is_file():
        try:
            shutil.copy2(path, path.with_name(path.name + ".bak"))
        except OSError:
            pass
    os.replace(temp, path)


def save(lab: Any, settings: BuildSettings, lane: str | None = None) -> Path:
    path = Path(lab.build_file)
    previous = _read(path)
    if lane is None:
        lane = str(previous.get("lane") or "")
    data = {
        "arch": settings.arch_text,
        "jobs": str(settings.jobs),
        "dir": settings.dir,
        "vision": settings.vision,
        "cuda": settings.toolkit,
        "generator": "auto",
        "sm60": "auto",
        "extra": settings.extra,
        "isa": settings.floor,
        "lane": lane,
    }
    _write(path, data)
    return path


def record_success(
    lab: Any, settings: BuildSettings, result: plan.Plan
) -> Path:
    bases = plan.arch_bases(result.arch)
    lane = str(bases[0]) if bases else ""
    path = Path(lab.build_file)
    previous = _read(path)
    data = {
        "arch": settings.arch_text,
        "jobs": str(settings.jobs),
        "dir": result.build_dir,
        "vision": settings.vision,
        "cuda": result.toolkit or settings.toolkit,
        "generator": result.generator or "auto",
        "sm60": "auto",
        "extra": settings.extra,
        "isa": result.floor or settings.floor,
        "lane": lane,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "engine": result.exe_path,
        "kept": previous.get("kept", ""),
    }
    _write(path, data)
    return path


def to_request(settings: BuildSettings) -> plan.BuildRequest:
    return plan.BuildRequest(
        arch=settings.arch_text,
        toolkit=settings.toolkit,
        floor=settings.floor,
        dir=settings.dir,
        jobs=settings.jobs,
        extra=settings.extra,
        generator="auto",
    )


def with_lane(settings: BuildSettings, lane: int) -> BuildSettings:
    lanes = list(settings.lanes)
    if lane in lanes:
        lanes.remove(lane)
    else:
        lanes.append(lane)
        lanes.sort()
    return replace(settings, lanes=tuple(lanes))


def next_toolkit(settings: BuildSettings, options: list[str]) -> BuildSettings:
    choices = ["auto"] + [item for item in options if item]
    try:
        index = choices.index(settings.toolkit)
    except ValueError:
        index = 0
    return replace(settings, toolkit=choices[(index + 1) % len(choices)])


FLOORS = ("auto", "avx512", "avx2", "avx", "none")

def floor_display(settings: BuildSettings, host: plan.Host) -> tuple[str, str]:
    """One floor value plus its source, and the tick explanation separately."""
    resolved = plan.resolve_floor(settings.floor, host)
    if resolved.is_auto:
        host_name = resolved.isa or "native"
        return f"{host_name} (host)", ""
    value = resolved.floor or "auto"
    picked = [item for item in resolved.picked if item]
    if len(picked) > 1:
        note = (
            f"Ticked: {', '.join(picked)}; the build targets the oldest, "
            f"{value}."
        )
    else:
        note = f"Ticked: {value}."
    return f"{value} (tick)", note


def next_floor(settings: BuildSettings) -> BuildSettings:
    try:
        index = FLOORS.index(settings.floor)
    except ValueError:
        index = 0
    return replace(settings, floor=FLOORS[(index + 1) % len(FLOORS)])


__all__ = [
    "BuildSettings",
    "FLOORS",
    "defaults",
    "floor_display",
    "load",
    "next_floor",
    "next_toolkit",
    "record_success",
    "save",
    "to_request",
    "with_lane",
]
