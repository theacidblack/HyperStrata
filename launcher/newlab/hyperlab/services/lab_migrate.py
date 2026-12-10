"""Scan an old lab's data folder and copy its stores into the current lab.

One implementation for both screens: the Build page's Migrate screen and the
Settings migrate row read the same plan and apply the same copy.  The source
folder is only ever read; a newer file on the current side is never replaced
silently, and nothing is ever deleted.

The stores are exactly the paths :class:`hyperlab.catalog.LabPaths` names under
LAB_HOME: ``settings.json``, ``models.json``, ``presets.json``, ``build.json``,
``run/``, ``packs/`` and ``logs/``.  An engine binary is never copied; code and
engine arrive through the update paths.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from hyperlab import brand, catalog

FILE_NAMES = ("models.json", "settings.json", "presets.json", "build.json")
# A build choice alone does not prove a folder is an old lab; keep the
# detection set to the files every lab writes.
DETECT_NAMES = ("models.json", "settings.json", "presets.json")
DIR_NAMES = ("packs", "logs", "run")
# The oldest data folder spells the family name; build it from the brand so
# this module never carries the product name as a literal.
_OLD_DATA = brand.FAMILY + "-data"

ENGINE_NAMES = ("hyper.exe", "hyper", "build/hyper.exe", "build/hyper")


def find_old_lab(path: str | Path) -> Path | None:
    """The folder that holds an old lab's data, if any candidate does."""
    base = Path(str(path or "")).expanduser()
    if not str(base):
        return None
    candidates = [
        base,
        base / "hyper-lab",
        base.parent / "hyper-lab",
        base / "launcher",
        base / _OLD_DATA,
        base / "Hyper-data",
        base / "Hyper-data",
        base.parent / _OLD_DATA,
        base.parent / "Hyper-data",
    ]
    for candidate in candidates:
        try:
            if not candidate.is_dir():
                continue
        except OSError:
            continue
        if any((candidate / name).is_file() for name in DETECT_NAMES):
            return candidate
        if (candidate / "packs").is_dir():
            return candidate
    return None


def scanned_names() -> str:
    """The stores a scan looks for, in one plain sentence."""
    return "settings.json, models.json, presets.json, build.json, run/, packs/ or logs/"


def _item(src: Path, dst: Path) -> dict[str, Any]:
    action = "copy"
    reason = ""
    try:
        if dst.exists():
            if dst.is_dir():
                action = "skip"
                reason = "a folder is already here"
            elif dst.stat().st_mtime > src.stat().st_mtime:
                action = "skip"
                reason = "a newer file is here; it is kept"
            else:
                reason = "replaces an older file here"
    except OSError:
        action = "skip"
        reason = "the file could not be read"
    return {
        "src": str(src),
        "dst": str(dst),
        "name": src.name,
        "action": action,
        "reason": reason,
    }


def plan_migration(old: str | Path, lab: catalog.LabPaths) -> dict[str, Any]:
    """What the copy would do, without touching either side."""
    root = Path(str(old))
    items: list[dict[str, Any]] = []
    targets = {
        "models.json": lab.runtime_models_file,
        "settings.json": lab.settings_file,
        "presets.json": lab.user_presets_file,
        "build.json": lab.build_file,
    }
    for name in FILE_NAMES:
        src = root / name
        if src.is_file():
            items.append(_item(src, Path(str(targets[name]))))
    dirs = {
        "packs": lab.packs_dir,
        "logs": lab.logs_dir,
        "run": lab.run_dir,
    }
    for name in DIR_NAMES:
        src = root / name
        if not src.is_dir():
            continue
        try:
            files = sorted(item for item in src.rglob("*") if item.is_file())
        except OSError:
            files = []
        for file in files:
            dest = Path(str(dirs[name])) / file.relative_to(src)
            items.append(_item(file, dest))
    copy = [item for item in items if item["action"] == "copy"]
    skip = [item for item in items if item["action"] == "skip"]
    return {"root": str(root), "copy": copy, "skip": skip, "lab": lab}


def overwrites(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Copies that replace a current store that already holds data."""
    found: list[dict[str, Any]] = []
    for item in plan.get("copy", []):
        dst = Path(str(item["dst"]))
        try:
            if dst.is_file() and dst.stat().st_size > 0:
                found.append(item)
        except OSError:
            continue
    return found


def counts(plan: dict[str, Any]) -> tuple[int, int, int, int]:
    """``(imported, fresh, skipped, overwritten)`` for one plan."""
    copied = list(plan.get("copy", []))
    skipped = len(plan.get("skip", []))
    replace = overwrites(plan)
    return (len(copied), len(copied) - len(replace), skipped, len(replace))


def summary(plan: dict[str, Any]) -> str:
    """The confirm text: counts first, then every store that would be replaced."""
    copied, fresh, skipped, replaced = counts(plan)
    line = (
        f"{copied} file(s) to import ({fresh} new, {replaced} replacing a "
        f"current file), {skipped} skipped."
    )
    if replaced:
        names = ", ".join(item["name"] for item in overwrites(plan))
        line += f" These current files are replaced: {names}."
    line += (
        " Settings, models, presets, run configs, packs and logs are copied; "
        "engine binaries are never copied."
    )
    return line


def apply_migration(plan: dict[str, Any], confirm: bool = False) -> tuple[bool, str]:
    """Copy the planned files; refuse without a confirm; never delete a source."""
    if not confirm:
        return False, "the copy needs a confirm"
    copied = 0
    failed = 0
    for item in plan.get("copy", []):
        src = Path(str(item["src"]))
        dst = Path(str(item["dst"]))
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        except OSError:
            failed += 1
    copied, fresh, planned_skips, replaced = counts(plan)
    skipped = planned_skips + failed
    message = (
        f"imported {copied} file(s) from {plan.get('root')} ({fresh} new, "
        f"{replaced} replaced, {skipped} skipped); the old folder is untouched"
    )
    return True, message


def format_count(plan: dict[str, Any]) -> str:
    return (
        f"{len(plan.get('copy', []))} to copy, "
        f"{len(plan.get('skip', []))} to skip"
    )


__all__ = [
    "DETECT_NAMES",
    "DIR_NAMES",
    "FILE_NAMES",
    "apply_migration",
    "counts",
    "find_old_lab",
    "format_count",
    "overwrites",
    "plan_migration",
    "scanned_names",
    "summary",
]
