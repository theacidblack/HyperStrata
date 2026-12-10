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
import re
import shutil
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .. import plan
from . import catalog_store


@dataclass(frozen=True)
class BuildSettings:
    lanes: tuple[int, ...] = ()
    toolkit: str = "auto"
    floor: str = "auto"
    dir: str = "build-hyper"
    jobs: str = ""
    extra: str = ""
    vision: str = "1"
    generator: str = "auto"
    sm60: str = "auto"
    bundle: str = "0"
    fat: str = "0"
    gpu: str = "auto"
    target: str = "auto"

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


def _pick(raw: Mapping[str, Any], key: str, fallback: str) -> str:
    value = raw.get(key)
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


TARGETS = ("auto", "windows", "linux")


def _target(value: Any) -> str:
    """The saved target: auto, windows or linux; an unknown value is auto."""
    text = str(value or "").strip().lower()
    return text if text in TARGETS else "auto"


def load(lab: Any, cores: int = 0) -> BuildSettings:
    """Read build.json; a missing file or a missing field takes its default."""
    path = Path(lab.build_file)
    raw = _read(path)
    base = defaults(cores)
    arch = _pick(raw, "arch", "auto")
    # A saved lane list is kept whenever the arch entry exists, even when the
    # file has no gpu field: an older lab wrote the user's choice without one.
    # Only the "auto" text means the card was not chosen by hand.
    lanes = tuple(plan.arch_bases(arch)) if arch.lower() != "auto" else ()
    gpu = _pick(raw, "gpu", "manual" if lanes else "auto")
    return BuildSettings(
        lanes=lanes,
        toolkit=_pick(raw, "cuda", "auto"),
        floor=_pick(raw, "isa", "auto"),
        dir=_pick(raw, "dir", base.dir),
        jobs=_pick(raw, "jobs", base.jobs),
        extra=str(raw.get("extra") or ""),
        vision="1",
        generator=_pick(raw, "generator", "auto"),
        sm60=_pick(raw, "sm60", "auto"),
        bundle=_pick(raw, "bundle", "0"),
        fat=_pick(raw, "fat", "0"),
        gpu=gpu,
        target=_target(raw.get("target")),
    )


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        if path.is_file():
            try:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
            except OSError:
                pass
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save(
    lab: Any, settings: BuildSettings, lane: str | None = None
) -> Path | catalog_store.WriteFailure:
    path = Path(lab.build_file)
    previous = _read(path)
    if lane is None:
        lane = str(previous.get("lane") or "")
    data = {
        "arch": settings.arch_text,
        "gpu": "manual" if settings.lanes else "auto",
        "jobs": str(settings.jobs),
        "dir": settings.dir,
        "vision": settings.vision,
        "cuda": settings.toolkit,
        "generator": settings.generator,
        "sm60": settings.sm60,
        "bundle": settings.bundle,
        "fat": settings.fat,
        "extra": settings.extra,
        "isa": settings.floor,
        "lane": lane,
        "target": settings.target,
    }
    try:
        _write(path, data)
    except OSError as exc:
        return catalog_store.write_failure(path, "the build settings", exc)
    return path


def record_success(
    lab: Any, settings: BuildSettings, result: plan.Plan
) -> Path | catalog_store.WriteFailure:
    bases = plan.arch_bases(result.arch)
    lane = str(bases[0]) if bases else ""
    path = Path(lab.build_file)
    previous = _read(path)
    data = {
        "arch": settings.arch_text,
        "gpu": "manual" if settings.lanes else "auto",
        "jobs": str(settings.jobs),
        "dir": result.build_dir,
        "vision": settings.vision,
        "cuda": result.toolkit or settings.toolkit,
        "generator": settings.generator or "auto",
        "sm60": "on" if result.sm60 else "auto",
        "bundle": settings.bundle,
        "fat": settings.fat,
        "extra": settings.extra,
        "isa": result.floor or settings.floor,
        "lane": lane,
        "target": settings.target,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "engine": result.exe_path,
        "kept": previous.get("kept", ""),
    }
    try:
        _write(path, data)
    except OSError as exc:
        return catalog_store.write_failure(path, "the build settings", exc)
    _record_engine_row(lab, result)
    return path


def _record_engine_row(lab: Any, result: plan.Plan) -> None:
    """Make the binary this build installed show on the Versions screen.

    A build that wrote no binary leaves the list alone: there is nothing to
    show.  The row is written without a ``--version`` probe, because the build
    must not start a process on a file it just wrote.
    """
    from . import engines

    target = Path(str(getattr(lab, "engine_file", "") or ""))
    if not str(target) or not target.is_file():
        return
    try:
        engines.add_row(
            lab, target, "this-pc", plan.arch_bases(result.arch), probe=False
        )
    except Exception:  # noqa: BLE001 - a list write never fails a build
        pass


def to_request(settings: BuildSettings) -> plan.BuildRequest:
    return plan.BuildRequest(
        arch=settings.arch_text,
        toolkit=settings.toolkit,
        floor=settings.floor,
        dir=settings.dir,
        jobs=settings.jobs,
        extra=settings.extra,
        generator=settings.generator,
        vision=settings.vision,
        sm60=settings.sm60,
        bundle=str(settings.bundle).strip() == "1",
        fat=str(settings.fat).strip() == "1",
        target=settings.target,
    )


def with_lane(settings: BuildSettings, lane: int) -> BuildSettings:
    lanes = list(settings.lanes)
    if lane in lanes:
        lanes.remove(lane)
    else:
        lanes.append(lane)
        lanes.sort()
    return replace(settings, lanes=tuple(lanes))


def with_lanes(settings: BuildSettings, lanes) -> BuildSettings:
    """The picker's answer: a sorted, de-duplicated lane set."""
    picked: list[int] = []
    for value in lanes:
        try:
            lane = int(str(value).strip())
        except (TypeError, ValueError):
            continue
        if lane not in picked:
            picked.append(lane)
    picked.sort()
    return replace(settings, lanes=tuple(picked))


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


def with_floors(settings: BuildSettings, values) -> BuildSettings:
    """The CPU picker's answer: auto, or the ticked floors oldest-last.

    ``auto`` and an empty tick both mean the native build, as the old lab's
    list did.
    """
    picked = [str(value).strip().lower() for value in values if str(value).strip()]
    if not picked or "auto" in picked:
        return replace(settings, floor="auto")
    order = [value for value in FLOORS if value != "auto" and value in picked]
    return replace(settings, floor=";".join(order) or "auto")


GENERATORS = ("auto", "vs", "ninja")
SM60_VALUES = ("auto", "on", "off")


def host_target(host: plan.Host) -> str:
    """The system this PC builds for when target is auto."""
    return plan._host_os(host)


def resolved_target(settings: BuildSettings, host: plan.Host) -> str:
    """auto means this machine; the other value is the cross target."""
    value = _target(settings.target)
    return host_target(host) if value == "auto" else value


def target_label(settings: BuildSettings, host: plan.Host) -> str:
    value = _target(settings.target)
    native = host_target(host)
    if value == "auto":
        return f"auto ({native})"
    if value == "linux":
        return "linux (wsl)" if native == "windows" else "linux"
    return "windows"


def target_value(settings: BuildSettings) -> str:
    return _target(settings.target)


def target_choices(
    settings: BuildSettings, host: plan.Host
) -> list[tuple[str, str, str]]:
    """The rows the selector shows: auto, then the other system."""
    native = host_target(host)
    if native == "macos":
        # The engine is CUDA only.  A Mac runs the lab, not a build.
        return [("auto (macos)", "auto", "no engine build on macOS")]
    if native == "windows":
        other = ("linux (wsl)", "linux", "builds in WSL")
    else:
        other = ("windows", "windows", "needs a Windows PC")
    return [(f"auto ({native})", "auto", "this machine"), other]


def next_generator(settings: BuildSettings) -> BuildSettings:
    try:
        index = GENERATORS.index(settings.generator)
    except ValueError:
        index = 0
    return replace(settings, generator=GENERATORS[(index + 1) % len(GENERATORS)])


def next_sm60(settings: BuildSettings) -> BuildSettings:
    try:
        index = SM60_VALUES.index(settings.sm60)
    except ValueError:
        index = 0
    return replace(settings, sm60=SM60_VALUES[(index + 1) % len(SM60_VALUES)])


def toggle_vision(settings: BuildSettings) -> BuildSettings:
    """Pictures are part of every engine build (owner order); no off switch."""
    return replace(settings, vision="1")


def toggle_bundle(settings: BuildSettings) -> BuildSettings:
    """One binary per CUDA family from a mixed tick."""
    return replace(settings, bundle="0" if settings.bundle == "1" else "1")


def toggle_fat(settings: BuildSettings) -> BuildSettings:
    """The explicit fat mode: every CUDA lane of the toolkit, every CPU variant."""
    return replace(settings, fat="0" if settings.fat == "1" else "1")


_FOLDER_RE = re.compile(r"^build-[A-Za-z0-9._-]+$")


def validate(settings: BuildSettings, host: plan.Host | None = None) -> list[str]:
    """The Build page's own messages: a bad number, a bad path, a bad lane set."""
    messages: list[str] = []
    jobs = str(settings.jobs).strip()
    if not jobs.isdigit():
        messages.append("Jobs must be a whole number, such as 6.")
    elif int(jobs) < 1:
        messages.append("Jobs must be at least 1.")
    folder = str(settings.dir).strip()
    if not folder or not _FOLDER_RE.match(folder) or ".." in folder:
        messages.append("Use a folder name like build-hyper.")
    lanes = tuple(settings.lanes)
    if 121 in lanes and len(lanes) > 1:
        messages.append(
            "GB10 (sm_121) is an aarch64 device and must be ticked alone."
        )
    split = plan.split_sentence(lanes)
    if split and str(settings.bundle).strip() != "1" and str(settings.fat).strip() != "1":
        messages.append(split)
    toolkit = str(settings.toolkit).strip()
    if toolkit and toolkit.lower() != "auto":
        if re.search(r"[\\/]", toolkit):
            if not Path(toolkit).is_dir():
                messages.append(f"The CUDA toolkit path does not exist: {toolkit}.")
        elif host is not None and host.toolkits:
            versions = {item.version for item in host.toolkits if item.version}
            major = toolkit.split(".")[0]
            if toolkit not in versions and major not in {
                version.split(".")[0] for version in versions
            }:
                messages.append(f"CUDA {toolkit} is not installed.")
    generator = str(settings.generator).strip().lower()
    if generator not in ("auto", "vs", "ninja"):
        messages.append("The generator must be auto, Visual Studio or Ninja.")
    if _target(settings.target) != str(settings.target).strip().lower():
        messages.append("The build target must be auto, windows or Linux.")
    if str(settings.sm60).strip().lower() not in ("auto", "on", "off"):
        messages.append("The Pascal flag must be auto, on or off.")
    if generator == "vs" and host is not None:
        if plan._host_os(host) != "windows":
            messages.append(
                "Visual Studio is not on this system; choose the Ninja generator."
            )
    if str(settings.vision).strip() not in ("0", "1"):
        messages.append("Pictures must be on or off.")
    if str(settings.fat).strip() not in ("0", "1"):
        messages.append("The fat build must be on or off.")
    return messages


__all__ = [
    "BuildSettings",
    "FLOORS",
    "GENERATORS",
    "SM60_VALUES",
    "TARGETS",
    "defaults",
    "floor_display",
    "host_target",
    "load",
    "next_floor",
    "next_generator",
    "next_sm60",
    "next_toolkit",
    "record_success",
    "resolved_target",
    "save",
    "target_choices",
    "target_label",
    "target_value",
    "to_request",
    "toggle_bundle",
    "toggle_fat",
    "toggle_vision",
    "validate",
    "with_lane",
    "with_lanes",
    "with_floors",
]
