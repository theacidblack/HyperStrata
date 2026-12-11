"""Run config files the lab is willing to call a run.

A run config is a real ``*.json`` in the run folder.  A ``.bak``, a ``.tmp``, a
``.gate.json`` note or a hidden file is not a run, so the newest-file scan must
never land on one.
"""

from __future__ import annotations

from pathlib import Path

from hyperlab.services import runconfig

SKIP_SUFFIXES = (".bak", ".tmp", ".gate.json", ".log", ".old", ".runtime.json")


def is_run_config(path: Path | None) -> bool:
    """True only for a real run config the user could load."""
    if path is None:
        return False
    name = path.name
    if not name or name.startswith("."):
        return False
    lower = name.lower()
    if lower.endswith(SKIP_SUFFIXES):
        return False
    return path.suffix.lower() == ".json"


def newest_run_config(lab) -> Path | None:
    """The newest real run config in the run folder, or None."""
    try:
        folder = Path(lab.run_dir)
        items = [
            item
            for item in folder.iterdir()
            if item.is_file() and is_run_config(item)
        ]
    except OSError:
        return None
    if not items:
        return None

    def when(item: Path) -> float:
        try:
            return item.stat().st_mtime
        except OSError:
            return 0.0

    return max(items, key=when)


def shown_run_file(lab, snap) -> Path | None:
    """The run the page shows: the service's own, else the newest real one."""
    path = getattr(snap, "run_file", None)
    if is_run_config(path):
        return path
    return newest_run_config(lab)


def resolved_run_config(lab, run: Path | None):
    """A saved run config auto-resolved against the lab's current engine.

    Returns ``(config, notes)``: unknown flags/env dropped, declared
    renames mapped, missing core flags added at engine defaults - every
    change named in notes, user values otherwise untouched.  An engine
    that cannot answer leaves the config unchanged (empty notes).
    """
    if run is None:
        return {}, []
    config = runconfig.load_run_config(run)
    if not config:
        return config, []
    try:
        engine = runconfig.resolve_engine(lab)
    except Exception:  # noqa: BLE001 - resolution never blocks a shown run
        return config, []
    resolved, notes = runconfig.resolve_saved_config(config, engine)
    return resolved, notes


def foreign_note(lab, run: Path | None) -> str:
    """One sentence when the shown run config was written on another PC.

    The config is read once here; a local config is the empty string, so the
    page prints nothing when there is nothing wrong.
    """
    if run is None:
        return ""
    return runconfig.foreign_root_sentence(runconfig.load_run_config(run), lab)


def run_log_path(lab, run: Path | None, snap) -> Path | None:
    """The log that belongs to the shown run, when it exists."""
    if snap is not None:
        log = getattr(snap, "log_path", None)
        if log is not None and Path(log).is_file():
            return Path(log)
    if run is None:
        return None
    candidate = Path(lab.logs_dir) / f"{run.stem}.log"
    return candidate if candidate.is_file() else None


__all__ = [
    "SKIP_SUFFIXES",
    "foreign_note",
    "is_run_config",
    "newest_run_config",
    "resolved_run_config",
    "run_log_path",
    "shown_run_file",
]
