"""Lab chores behind the Settings blocks: the hyperlab shim and a safe reset.

Both are plain functions with every outside value injected, so a test never
writes a real PATH and never deletes real lab data.

* The shim is one small file in a user-writable folder that is already on PATH.
  The lab never edits a system folder and never rewrites PATH: when no writable
  folder is on PATH it refuses in one sentence.
* A reset first copies the model list, every run config and every log into
  ``<lab>/backup/reset-<stamp>/``, then removes only those three things.  The
  engine, the build tree and the model files are never touched, and a running
  model refuses the reset before anything is copied.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from hyperlab import brand, platform

SHIM_WINDOWS = "hyperlab.bat"
SHIM_POSIX = "hyperlab"
SHIM_NAMES = (SHIM_WINDOWS, "hyperlab.cmd", SHIM_POSIX)


def shim_name() -> str:
    return SHIM_WINDOWS if platform.is_windows() else SHIM_POSIX


def default_bin_dir() -> Path:
    if platform.is_windows():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / brand.FAMILY / "bin"
    return Path.home() / ".local" / "bin"


def path_dirs(path_value: str | None = None) -> list[Path]:
    text = os.environ.get("PATH", "") if path_value is None else path_value
    out: list[Path] = []
    for part in str(text or "").split(os.pathsep):
        part = part.strip().strip('"')
        if not part:
            continue
        folder = Path(part)
        if folder not in out and folder.is_dir():
            out.append(folder)
    return out


def _writable(folder: Path) -> bool:
    try:
        return folder.is_dir() and os.access(str(folder), os.W_OK)
    except OSError:
        return False


def _on_path(folder: Path, path_value: str | None) -> bool:
    try:
        target = os.path.normcase(os.path.abspath(str(folder)))
    except OSError:
        target = os.path.normcase(str(folder))
    for candidate in path_dirs(path_value):
        try:
            if os.path.normcase(os.path.abspath(str(candidate))) == target:
                return True
        except OSError:
            continue
    return False


def find_target(bin_dir: str | Path | None = None, path_value: str | None = None) -> tuple[Path | None, str]:
    """A writable folder already on PATH, or the reason there is none."""
    if bin_dir is not None:
        folder = Path(bin_dir).expanduser()
        return folder, ""
    preferred = default_bin_dir()
    if _on_path(preferred, path_value) and _writable(preferred):
        return preferred, ""
    for folder in path_dirs(path_value):
        if folder == preferred and _writable(folder):
            return folder, ""
        if _writable(folder) and os.access(str(folder), os.X_OK):
            return folder, ""
    return None, (
        "no writable folder is on PATH, so the hyperlab command cannot be installed; "
        "add a folder you own to PATH and try again"
    )


def shim_path(bin_dir: str | Path) -> Path:
    return Path(bin_dir).expanduser() / shim_name()


@dataclass(frozen=True)
class ShimState:
    installed: bool
    target: str
    reason: str = ""

    @property
    def word(self) -> str:
        return "installed" if self.installed else "off"


def shim_state(bin_dir: str | Path | None = None, path_value: str | None = None) -> ShimState:
    folder, reason = find_target(bin_dir, path_value)
    if folder is None:
        return ShimState(False, "", reason)
    target = shim_path(folder)
    installed = target.is_file() and _on_path(folder, path_value) if bin_dir is None else target.is_file()
    return ShimState(installed, str(target))


def install_shim(
    launcher: str | Path,
    bin_dir: str | Path | None = None,
    path_value: str | None = None,
) -> tuple[bool, str]:
    """Write the shim beside a launcher that exists; no PATH edit, ever."""
    source = Path(str(launcher or "")).expanduser()
    if not source.is_file():
        return False, f"the lab launcher is not there: {source}"
    folder, reason = find_target(bin_dir, path_value)
    if folder is None:
        return False, reason
    target = shim_path(folder)
    if platform.is_windows():
        text = (
            "@echo off\r\n"
            "rem " + brand.FAMILY + " lab, started from any folder by the hyperlab command.\r\n"
            f'call "{source}" %*\r\n'
        )
    else:
        text = (
            "#!/bin/sh\n"
            "# " + brand.FAMILY + " lab, started from any folder by the hyperlab command.\n"
            f'exec "{source}" "$@"\n'
        )
    try:
        folder.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")
        if not platform.is_windows():
            target.chmod(0o755)
    except OSError as exc:
        return False, f"the hyperlab command was not written: {exc.strerror or exc}"
    return True, f"hyperlab installed at {target}; open a new terminal to use it"


def remove_shim(bin_dir: str | Path | None = None, path_value: str | None = None) -> tuple[bool, str]:
    """Delete the shim only; the folder and PATH are left as they were."""
    folder, reason = find_target(bin_dir, path_value)
    if folder is None:
        return False, reason
    target = shim_path(folder)
    if not target.is_file():
        return False, f"there is no hyperlab command at {target}"
    try:
        target.unlink()
    except OSError as exc:
        return False, f"the hyperlab command was not removed: {exc.strerror or exc}"
    return True, f"hyperlab removed; {target.parent} and PATH stay as they were"


# --------------------------------------------------------------------------
# Reset
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ResetResult:
    ok: bool
    message: str
    backup: Path | None = None


def _copy_file(source: Path, dest: Path) -> Exception | None:
    try:
        if source.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    except OSError as exc:
        return exc
    return None


def _copy_folder(source: Path, dest: Path) -> Exception | None:
    try:
        if not source.is_dir():
            return None
        dest.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if item.is_file():
                shutil.copy2(item, dest / item.name)
    except OSError as exc:
        return exc
    return None


def reset_lab_data(
    lab: Any,
    running: bool = False,
    stamp: str | None = None,
) -> ResetResult:
    """Back up models, run configs and logs, then clear exactly those."""
    if running:
        return ResetResult(
            False, "a model is running; stop the server before resetting the lab data"
        )
    marker = stamp or datetime.now().strftime("%Y-%m-%d-%H%M%S")
    home = Path(str(getattr(lab, "lab_home", "")))
    models_file = Path(str(getattr(lab, "runtime_models_file", "") or ""))
    run_dir = Path(str(getattr(lab, "run_dir", "") or ""))
    logs_dir = Path(str(getattr(lab, "logs_dir", "") or ""))
    dest = home / "backup" / f"reset-{marker}"
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return ResetResult(False, f"the reset backup folder was not made: {exc.strerror or exc}")
    for source, target, folder in (
        (models_file, dest / models_file.name, False),
        (run_dir, dest / "run", True),
        (logs_dir, dest / "logs", True),
    ):
        error = _copy_folder(source, target) if folder else _copy_file(source, target)
        if error is not None:
            return ResetResult(
                False, f"the reset stopped before clearing anything: {error.strerror or error}"
            )
    cleared = 0
    try:
        if models_file.is_file():
            models_file.unlink()
            cleared += 1
        if run_dir.is_dir():
            for item in run_dir.glob("*.json"):
                if item.is_file():
                    item.unlink()
                    cleared += 1
        if logs_dir.is_dir():
            for item in logs_dir.iterdir():
                if item.is_file():
                    item.unlink()
                    cleared += 1
    except OSError as exc:
        return ResetResult(
            False,
            f"the reset stopped part way; the copy is in {dest}: {exc.strerror or exc}",
            dest,
        )
    return ResetResult(
        True,
        f"lab data reset; the copy is in {dest}; the engine, build tree and model files stay",
        dest,
    )


def backup_settings(lab: Any, stamp: str | None = None) -> ResetResult:
    """Copy the settings files before a restore of the shipped defaults.

    It copies ``settings.json`` and ``build.json`` (and a ``.bak`` beside
    either).  Models, logs and engine backups are not touched.
    """
    marker = stamp or datetime.now().strftime("%Y-%m-%d-%H%M%S")
    home = Path(str(getattr(lab, "lab_home", "")))
    dest = home / "backup" / f"defaults-{marker}"
    sources = [
        Path(str(value))
        for value in (
            getattr(lab, "settings_file", ""),
            getattr(lab, "build_file", ""),
        )
        if str(value or "")
    ]
    copied = False
    try:
        for source in sources:
            for item in (source, source.with_name(source.name + ".bak")):
                if not item.is_file():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest / item.name)
                copied = True
    except OSError as exc:
        return ResetResult(
            False, f"the settings were not backed up: {exc.strerror or exc}"
        )
    if not copied:
        return ResetResult(True, "there was no settings file to back up", None)
    return ResetResult(True, f"settings backed up to {dest}", dest)


def model_folders(raw_settings: dict[str, Any], lab: Any) -> tuple[str, ...]:
    """Every scan folder from settings.json; never a guessed location."""
    values: list[str] = []
    for key in ("model_folders", "folders", "scan_folders"):
        value = raw_settings.get(key)
        if isinstance(value, str):
            values.extend(part for part in value.replace(";", os.pathsep).split(os.pathsep) if part.strip())
        elif isinstance(value, (list, tuple)):
            values.extend(str(item) for item in value if str(item).strip())
    if not values:
        # The legacy lab kept this list in folders.txt; read it, never invent one.
        path = Path(str(getattr(lab, "lab_home", ""))) / "folders.txt"
        try:
            values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except OSError:
            values = []
    out: list[str] = []
    for value in values:
        if value not in out:
            out.append(value)
    return tuple(out)


__all__ = [
    "ResetResult",
    "SHIM_NAMES",
    "ShimState",
    "backup_settings",
    "default_bin_dir",
    "find_target",
    "install_shim",
    "model_folders",
    "path_dirs",
    "remove_shim",
    "reset_lab_data",
    "shim_name",
    "shim_path",
    "shim_state",
]
