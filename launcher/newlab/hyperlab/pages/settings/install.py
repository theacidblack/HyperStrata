"""Engine update: resolve a folder or one built file, back up, install, probe.

Every install copies the present engine to ``<lab>/backup/hyper-<stamp>.exe``
first and checks the copy's hash.  A hash mismatch puts the backup back and
refuses in one line.  A running engine is never overwritten: the caller passes
``is_running`` and the refuse is one sentence.

The version probe runs ``hyper --version`` through the injected runner, so a
test never launches the engine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from hyperlab import catalog, platform

PROBE_TIMEOUT_S = 5.0
ProbeRunner = Callable[[Sequence[str], float], tuple[int, str, str]]

_VERSION_RE = re.compile(r"\b(\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z.]+)?)\b")

# A release archive is not an engine.  Name the container the user gave and
# point at the file inside it; never copy it over the working engine.
ARCHIVE_SUFFIXES = (
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".xz",
)
# One built file is the engine or a plain binary.  Any other suffix is an
# unknown file, not an engine; the probe would only fail after the overwrite.
BINARY_SUFFIXES = ("", ".exe", ".bin")


def _archive_suffix(name: str) -> str:
    lowered = name.lower()
    for suffix in ARCHIVE_SUFFIXES:
        if lowered.endswith(suffix):
            return suffix
    return ""


def _engine_names() -> tuple[str, str]:
    return (platform.engine_name(platform.WINDOWS), platform.engine_name(platform.LINUX))


@dataclass(frozen=True)
class Probe:
    path: str
    ok: bool
    version: str
    label: str
    reason: str = ""


@dataclass(frozen=True)
class UpdateResult:
    ok: bool
    message: str
    backup: Path | None = None
    version: str = ""
    source: Path | None = None


@dataclass(frozen=True)
class BackupEntry:
    path: Path
    name: str
    size: int
    mtime: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_probe(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )
    except Exception as exc:  # noqa: BLE001 - a probe never raises
        return -1, "", str(exc)
    return int(result.returncode or 0), result.stdout or "", result.stderr or ""


class EngineUpdater:
    def __init__(
        self,
        lab: catalog.LabPaths,
        *,
        runner: ProbeRunner | None = None,
        is_running: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.lab = lab
        self.runner = runner or run_probe
        self.is_running = is_running or (lambda: False)
        self.clock = clock

    # --- probe ---------------------------------------------------------
    def probe(self, path: Path | str) -> Probe:
        target = Path(path)
        if not target.is_file():
            return Probe(str(target), False, "", "", "the file does not exist")
        code, out, err = self.runner([str(target), "--version"], PROBE_TIMEOUT_S)
        text = (out or "").strip() or (err or "").strip()
        first = text.splitlines()[0].strip() if text else ""
        match = _VERSION_RE.search(first) or _VERSION_RE.search(text)
        # A non-zero exit is a failure even when the output holds a number
        # that looks like a version: the process did not answer as an engine.
        if code != 0:
            detail = f": {first}" if first else ""
            return Probe(
                str(target), False, "", first, f"--version failed (code {code}){detail}"
            )
        return Probe(str(target), True, match.group(1) if match else "", first or "no version line")

    # --- resolve -------------------------------------------------------
    def resolve(self, source: Path | str) -> tuple[Path | None, str]:
        """A built engine file, or the built file inside a source folder."""
        text = str(source).strip().strip('"').strip("'")
        if not text:
            return None, "no source path was given"
        target = Path(text).expanduser()
        if target.is_file():
            archive = _archive_suffix(target.name)
            if archive:
                engine = platform.engine_name(platform.host_os())
                return None, (
                    f"a {archive} is not an engine; unpack it and pick the "
                    f"{engine} inside"
                )
            if target.suffix.lower() not in BINARY_SUFFIXES:
                engine = platform.engine_name(platform.host_os())
                return None, (
                    f"{target.name} is not an engine; pick a built {engine}"
                )
            return target, ""
        if not target.is_dir():
            return None, f"the update path does not exist: {target}"
        names = _engine_names()
        for candidate in (target / names[0], target / names[1]):
            if candidate.is_file():
                return candidate, f"a built engine inside {target.name}"
        for candidate in (target / "build" / names[0], target / "build" / names[1]):
            if candidate.is_file():
                stale = " (stale build)" if self._older_than(candidate, target) else ""
                return candidate, f"the built engine in {target.name}/build{stale}"
        if (target / "CMakeLists.txt").is_file():
            return None, (
                f"{target.name} is a source tree with no built engine; "
                f"build it first, then update"
            )
        return None, f"no built engine ({names[0]} or {names[1]}) in {target}"

    @staticmethod
    def _older_than(engine: Path, folder: Path) -> bool:
        newest = 0.0
        try:
            for path in folder.rglob("CMakeLists.txt"):
                newest = max(newest, path.stat().st_mtime)
            for path in folder.rglob("*.cpp"):
                newest = max(newest, path.stat().st_mtime)
        except OSError:
            return False
        try:
            return bool(newest and engine.stat().st_mtime < newest)
        except OSError:
            return False

    # --- install -------------------------------------------------------
    def update(self, source: Path | str) -> UpdateResult:
        if self.is_running():
            return UpdateResult(False, "the engine is running; stop the server before an update")
        target, note = self.resolve(source)
        if target is None:
            return UpdateResult(False, note)
        install = self.lab.engine_file
        backup: Path | None = None
        if install.is_file():
            backup = self._backup(install)
            if backup is None:
                return UpdateResult(False, f"could not back up the present engine: {install}")
        install.parent.mkdir(parents=True, exist_ok=True)
        try:
            if backup is not None:
                if _sha256(install) != _sha256(backup):
                    shutil.copy2(backup, install)
                    return UpdateResult(
                        False, "the backup's hash does not match; the present engine was restored"
                    )
            temp = install.with_name(install.name + ".new")
            shutil.copy2(target, temp)
            if not platform.is_windows():
                temp.chmod(0o755)
            os.replace(temp, install)
        except OSError as exc:
            if backup is not None and backup.is_file() and not install.is_file():
                try:
                    shutil.copy2(backup, install)
                except OSError:
                    pass
            return UpdateResult(False, f"the engine was not installed: {exc}")

        probe = self.probe(install)
        if not probe.ok:
            reason = probe.reason or "it did not answer --version"
            if backup is not None:
                try:
                    shutil.copy2(backup, install)
                except OSError:
                    pass
                restored = "the previous engine was restored"
            else:
                try:
                    install.unlink(missing_ok=True)
                except OSError:
                    pass
                restored = "nothing was installed"
            return UpdateResult(
                False,
                f"the engine was not installed: {reason}; {restored}",
                backup,
                source=target,
            )
        self._write_note(install, target, probe)
        label = probe.version or "no version"
        where = note or f"from {target.name}"
        return UpdateResult(
            True,
            f"installed {where} ({label}); the previous engine is in backup",
            backup,
            probe.version,
            target,
        )

    def _backup(self, install: Path) -> Path | None:
        # One naming rule with the Versions list (engines.py): the dashed
        # stamp its backup pattern recognises, so a Settings backup is also
        # listed, pruned and restorable from Versions.
        stamp = datetime.fromtimestamp(self.clock()).strftime("%Y-%m-%d-%H%M")
        folder = Path(self.lab.lab_home) / "backup"
        folder.mkdir(parents=True, exist_ok=True)
        suffix = install.suffix or platform.binary_suffix()
        backup = folder / f"hyper-{stamp}{suffix}"
        counter = 2
        while backup.exists():
            backup = folder / f"hyper-{stamp}-{counter}{suffix}"
            counter += 1
        try:
            shutil.copy2(install, backup)
        except OSError:
            return None
        try:
            if _sha256(install) != _sha256(backup):
                backup.unlink(missing_ok=True)
                return None
        except OSError:
            return None
        return backup

    def _write_note(self, install: Path, source: Path, probe: Probe) -> None:
        folder = Path(self.lab.lab_home) / "backup"
        stamp = datetime.fromtimestamp(self.clock()).strftime("%Y%m%d-%H%M%S")
        note = {
            "file": str(install),
            "source": str(source),
            "sha256": _sha256(install)[:16],
            "version": probe.version,
            "label": probe.label,
            "installed": stamp,
        }
        try:
            (folder / f"install-{stamp}.json").write_text(
                json.dumps(note, indent=2) + "\n", encoding="utf-8"
            )
        except OSError:
            pass

    # --- restore -------------------------------------------------------
    def backups(self) -> list[BackupEntry]:
        folder = Path(self.lab.lab_home) / "backup"
        try:
            files = [
                item
                for item in folder.iterdir()
                if item.is_file() and item.name.startswith("hyper-")
            ]
        except OSError:
            return []
        entries: list[BackupEntry] = []
        for item in sorted(files, key=lambda path: path.stat().st_mtime, reverse=True):
            try:
                stat = item.stat()
            except OSError:
                continue
            entries.append(
                BackupEntry(
                    item,
                    item.name,
                    stat.st_size,
                    datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %H:%M"),
                )
            )
        return entries

    def restore(self, index: int = 1) -> UpdateResult:
        if self.is_running():
            return UpdateResult(False, "the engine is running; stop the server before a restore")
        entries = self.backups()
        if not entries:
            return UpdateResult(False, "there is no engine backup to restore")
        if index < 1 or index > len(entries):
            return UpdateResult(False, f"backup {index} does not exist; {len(entries)} are saved")
        entry = entries[index - 1]
        install = self.lab.engine_file
        install.parent.mkdir(parents=True, exist_ok=True)
        # Keep the engine that is here now, so a backup that cannot run is not
        # left installed: the probe decides, exactly as it does after update.
        previous: Path | None = None
        if install.is_file():
            previous = install.with_name(install.name + ".before-restore")
            try:
                shutil.copy2(install, previous)
            except OSError:
                previous = None
        try:
            temp = install.with_name(install.name + ".restore")
            shutil.copy2(entry.path, temp)
            os.replace(temp, install)
        except OSError as exc:
            return UpdateResult(False, f"the backup was not restored: {exc}")
        probe = self.probe(install)
        if not probe.ok:
            reason = probe.reason or "it did not answer --version"
            if previous is not None and previous.is_file():
                try:
                    shutil.copy2(previous, install)
                    kept = "the present engine was kept"
                    previous.unlink(missing_ok=True)
                except OSError:
                    kept = "the present engine could not be put back"
            else:
                try:
                    install.unlink(missing_ok=True)
                except OSError:
                    pass
                kept = "nothing was restored"
            return UpdateResult(
                False, f"the backup was not restored: {reason}; {kept}", entry.path
            )
        if previous is not None:
            try:
                previous.unlink(missing_ok=True)
            except OSError:
                pass
        return UpdateResult(
            True,
            f"restored {entry.name} ({probe.version or 'no version'})",
            entry.path,
            probe.version,
        )


__all__ = [
    "BackupEntry",
    "EngineUpdater",
    "Probe",
    "PROBE_TIMEOUT_S",
    "UpdateResult",
]
