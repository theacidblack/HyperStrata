"""Engine versions and the kept-engines store: identity, compare, install.

A build is identified by ``version + lane`` (``0.2.0 cu13``).  The version is
the one in ``dev/CMakeLists.txt``, ``project(hyper VERSION x.y.z ...)``.  It is
a numeric tuple, never a string compare, so ``0.10.0`` is newer than ``0.9.0``.

The store keeps up to three built engines under ``root/engines/<version>-<lane>/``
and one ``current.json`` pointer in ``root``.  Installing a fourth removes the
oldest non-current entry and returns what was removed, so a screen can say it.
Only a directory carrying the store's marker is ever listed or deleted.

This module never touches the network, a build or a subprocess.  Updating is a
user action; the store only copies what the caller already built.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = 1
KEEP_LIMIT = 3
CMAKE_FILE = "CMakeLists.txt"
MARKER_NAME = ".hyper-engine.json"
POINTER_NAME = "current.json"

_VERSION_RE = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)")
_PROJECT_RE = re.compile(r"project\s*\(([^)]*)\)", re.IGNORECASE)
_LANE_RE = re.compile(r"[A-Za-z0-9._-]+")


class UpdateError(Exception):
    """One sentence a screen can print; never a bare OSError."""


@dataclass(frozen=True, order=True)
class EngineVersion:
    """A parsed numeric version; order and equality follow the numbers."""

    parts: tuple[int, int, int]

    @classmethod
    def parse(cls, text: Any) -> "EngineVersion":
        """Parse ``x.y.z``; anything else is an :class:`UpdateError`."""
        raw = str(text if text is not None else "").strip()
        match = _VERSION_RE.fullmatch(raw)
        if match is None:
            shown = raw or "an empty string"
            raise UpdateError(f"{shown} is not a version like 0.2.0")
        numbers = tuple(int(part) for part in match.groups())
        return cls((numbers[0], numbers[1], numbers[2]))

    def __str__(self) -> str:
        return ".".join(str(part) for part in self.parts)


def _as_version(value: Any) -> EngineVersion:
    if isinstance(value, EngineVersion):
        return value
    return EngineVersion.parse(value)


def release_is_newer(current: Any, candidate: Any) -> bool:
    """True only when ``candidate`` is above ``current``; equal is not newer."""
    return _as_version(candidate) > _as_version(current)


def read_source_version(path: Any) -> EngineVersion:
    """Read ``project(hyper VERSION x.y.z ...)`` from a source tree or file."""
    raw = str(path if path is not None else "").strip()
    if not raw:
        raise UpdateError("no source path was given")
    target = Path(raw)
    config = target / CMAKE_FILE if target.is_dir() else target
    if not config.is_file():
        raise UpdateError(f"the source tree has no {CMAKE_FILE}: {target}")
    try:
        text = config.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise UpdateError(f"{config.name} could not be read: {exc}") from exc
    for match in _PROJECT_RE.finditer(text):
        tokens = match.group(1).split()
        if not tokens or tokens[0].strip('"').lower() != "hyper":
            continue
        version_token = ""
        for index, token in enumerate(tokens):
            if token.upper() == "VERSION" and index + 1 < len(tokens):
                version_token = tokens[index + 1].strip('"')
                break
        if not version_token:
            raise UpdateError(f"{config.name} names hyper without a VERSION value")
        try:
            return EngineVersion.parse(version_token)
        except UpdateError as exc:
            raise UpdateError(
                f"{config.name} has a malformed hyper version '{version_token}'"
            ) from exc
    raise UpdateError(f"{config.name} has no project(hyper VERSION ...) line")


@dataclass(frozen=True)
class EngineEntry:
    """One kept engine: version, lane, folder, build date and pointer state."""

    version: EngineVersion
    lane: str
    path: Path
    built: str
    current: bool

    @property
    def id(self) -> str:
        return self.path.name

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": str(self.version),
            "lane": self.lane,
            "path": str(self.path),
            "built": self.built,
            "current": self.current,
        }


@dataclass(frozen=True)
class InstallResult:
    """The entry that became current, and the oldest entries that were removed."""

    entry: EngineEntry
    removed: tuple[EngineEntry, ...] = ()

    def message(self) -> str:
        line = f"installed {self.entry.version} {self.entry.lane}"
        if self.removed:
            names = ", ".join(
                f"{item.version} {item.lane}" for item in self.removed
            )
            line += f"; removed the oldest: {names}"
        return line


def _clean_lane(lane: Any) -> str:
    text = str(lane if lane is not None else "").strip()
    if not text or _LANE_RE.fullmatch(text) is None:
        raise UpdateError(f"{text or 'an empty lane'} is not a lane name")
    return text


def _build_time(folder: Path) -> str:
    """The newest file write inside the folder, as a short local date."""
    newest = 0.0
    try:
        items = folder.rglob("*")
        for item in items:
            try:
                if item.is_file():
                    newest = max(newest, item.stat().st_mtime)
            except OSError:
                continue
    except OSError:
        return ""
    if newest <= 0.0:
        return ""
    return datetime.fromtimestamp(newest).strftime("%Y-%m-%d %H:%M")


class EngineStore:
    """The kept-engines folder, its marker files and the current pointer."""

    def __init__(self, root_dir: Any) -> None:
        self.root = Path(str(root_dir))
        self.engines_dir = self.root / "engines"
        self.pointer_file = self.root / POINTER_NAME

    # -- marker ------------------------------------------------------------
    def _marker_path(self, folder: Path) -> Path:
        return Path(folder) / MARKER_NAME

    def _read_marker(self, folder: Path) -> dict[str, Any] | None:
        """The marker of a folder this store made, or None for any other."""
        path = self._marker_path(folder)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or int(data.get("schema") or 0) != SCHEMA:
                return None
            if not str(data.get("version") or "") or not str(data.get("lane") or ""):
                return None
        except (OSError, ValueError, TypeError):
            return None
        return data

    def _write_marker(self, folder: Path, version: EngineVersion, lane: str) -> None:
        payload = {
            "schema": SCHEMA,
            "version": str(version),
            "lane": lane,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._marker_path(folder).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    # -- pointer -----------------------------------------------------------
    def _read_current_id(self) -> str:
        if not self.pointer_file.is_file():
            return ""
        try:
            data = json.loads(self.pointer_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return ""
        if not isinstance(data, dict):
            return ""
        return str(data.get("engine") or "")

    def _write_pointer(self, entry_id: str) -> None:
        payload = {"schema": SCHEMA, "engine": entry_id}
        temp = self.pointer_file.with_name(self.pointer_file.name + ".tmp")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            temp.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(temp, self.pointer_file)
        except OSError as exc:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise UpdateError(
                f"the current-engine pointer could not be saved: {exc}"
            ) from exc

    # -- entries -----------------------------------------------------------
    def entries(self) -> list[EngineEntry]:
        """Every engine this store made, newest version first."""
        if not self.engines_dir.is_dir():
            return []
        current_id = self._read_current_id()
        rows: list[EngineEntry] = []
        try:
            folders = sorted(self.engines_dir.iterdir())
        except OSError as exc:
            raise UpdateError(f"the engines folder could not be read: {exc}") from exc
        for folder in folders:
            if not folder.is_dir():
                continue
            marker = self._read_marker(folder)
            if marker is None:
                continue
            try:
                version = EngineVersion.parse(marker.get("version"))
            except UpdateError:
                continue
            rows.append(
                EngineEntry(
                    version=version,
                    lane=str(marker.get("lane") or ""),
                    path=folder,
                    built=_build_time(folder),
                    current=folder.name == current_id,
                )
            )
        rows.sort(key=lambda row: (row.version, row.built), reverse=True)
        return rows

    def current(self) -> EngineEntry | None:
        """The entry the pointer names, or None when there is none."""
        current_id = self._read_current_id()
        if not current_id:
            return None
        for entry in self.entries():
            if entry.id == current_id:
                return replace(entry, current=True)
        return None

    def use(self, entry_id: Any) -> EngineEntry:
        """Point the lab at one kept engine; the folders are not moved."""
        want = Path(str(entry_id if entry_id is not None else "")).name
        if not want:
            raise UpdateError("no engine was chosen")
        for entry in self.entries():
            if entry.id == want:
                self._write_pointer(entry.id)
                return replace(entry, current=True)
        raise UpdateError(f"no kept engine is named {want}")

    # -- install -----------------------------------------------------------
    def install(
        self, source_dir: Any, version: Any, lane: Any
    ) -> InstallResult:
        """Copy one built engine folder in, make it current, keep three."""
        origin = Path(str(source_dir if source_dir is not None else ""))
        if not origin.is_dir():
            raise UpdateError(f"the built engine folder does not exist: {origin}")
        parsed = _as_version(version)
        clean_lane = _clean_lane(lane)
        target = self.engines_dir / f"{parsed}-{clean_lane}"
        if target.exists():
            if self._read_marker(target) is None:
                raise UpdateError(
                    f"{target.name} exists and was not made by this store; "
                    "nothing was installed"
                )
            try:
                shutil.rmtree(target)
            except OSError as exc:
                raise UpdateError(
                    f"{target.name} could not be replaced: {exc}"
                ) from exc
        temp = self.engines_dir / (target.name + ".tmp")
        try:
            self.engines_dir.mkdir(parents=True, exist_ok=True)
            if temp.exists():
                shutil.rmtree(temp)
            shutil.copytree(origin, temp)
            self._write_marker(temp, parsed, clean_lane)
            os.replace(temp, target)
        except OSError as exc:
            shutil.rmtree(temp, ignore_errors=True)
            raise UpdateError(
                f"{origin} was not installed: {exc}"
            ) from exc
        self._write_pointer(target.name)
        entry = EngineEntry(
            version=parsed,
            lane=clean_lane,
            path=target,
            built=_build_time(target),
            current=True,
        )
        removed = self.prune()
        return InstallResult(entry, tuple(removed))

    def prune(self) -> list[EngineEntry]:
        """Remove the oldest entries beyond three; never the current one."""
        rows = self.entries()
        excess = len(rows) - KEEP_LIMIT
        if excess <= 0:
            return []
        removed: list[EngineEntry] = []
        for entry in reversed(rows):
            if len(removed) >= excess:
                break
            if entry.current:
                continue
            folder = entry.path
            if self._read_marker(folder) is None:
                continue
            try:
                shutil.rmtree(folder)
            except OSError as exc:
                raise UpdateError(
                    f"{folder.name} could not be removed: {exc}"
                ) from exc
            removed.append(entry)
        return removed


__all__ = [
    "CMAKE_FILE",
    "EngineEntry",
    "EngineStore",
    "EngineVersion",
    "InstallResult",
    "KEEP_LIMIT",
    "MARKER_NAME",
    "POINTER_NAME",
    "SCHEMA",
    "UpdateError",
    "read_source_version",
    "release_is_newer",
]
