"""Settings persistence: LAB_HOME, the five lab paths, and a safe save.

The file keeps every key another pass wrote (mode, cores, threads, tick,
run_logs).  A save writes ``settings.json.tmp``, copies the old file to
``settings.json.bak``, then replaces the file, so a crash never leaves half a
JSON document.  Loading never raises: a damaged file yields defaults plus a
status sentence.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from strata_lab import catalog

PATH_KEYS = ("models_file", "build_file", "engine_file", "logs_dir", "run_dir", "backup_dir")


@dataclass(frozen=True)
class SettingsValues:
    lab_home: str
    models_file: str
    build_file: str
    engine_file: str
    logs_dir: str
    run_dir: str
    backup_dir: str

    def as_dict(self) -> dict[str, str]:
        return {
            "lab_home": self.lab_home,
            "models_file": self.models_file,
            "build_file": self.build_file,
            "engine_file": self.engine_file,
            "logs_dir": self.logs_dir,
            "run_dir": self.run_dir,
            "backup_dir": self.backup_dir,
        }


class SettingsStore:
    """Read and write the settings file the four wired pages share."""

    def __init__(self, base: catalog.LabPaths | None = None) -> None:
        self.base = base or catalog.paths()
        self.config_file = self.base.settings_file
        self._values = self._load()
        self._dirty = False

    # --- read ----------------------------------------------------------
    def _defaults(self) -> SettingsValues:
        home = self.base.lab_home
        return SettingsValues(
            lab_home=str(home),
            models_file=str(self.base.runtime_models_file),
            build_file=str(self.base.build_file),
            engine_file=str(self.base.engine_file),
            logs_dir=str(self.base.logs_dir),
            run_dir=str(self.base.run_dir),
            backup_dir=str(home / "backup"),
        )

    def _load(self) -> SettingsValues:
        values = self._defaults()
        try:
            raw = json.loads(self.config_file.read_text(encoding="utf-8-sig"))
        except Exception:  # noqa: BLE001 - a missing or damaged file is defaults
            return values
        if not isinstance(raw, dict):
            return values
        paths = raw.get("paths") if isinstance(raw.get("paths"), dict) else {}
        merged = {
            "lab_home": raw.get("lab_home"),
            **{key: paths.get(key) for key in PATH_KEYS},
        }
        data = values.as_dict()
        for key, value in merged.items():
            if isinstance(value, str) and value.strip():
                data[key] = value.strip()
        return SettingsValues(**data)

    @property
    def values(self) -> SettingsValues:
        return self._values

    @property
    def dirty(self) -> bool:
        return self._dirty

    def paths(self) -> catalog.LabPaths:
        """The lab paths the other wired pages use, with the saved overrides."""
        values = self._values
        home = Path(values.lab_home).expanduser()
        return replace(
            self.base,
            lab_home=home,
            runtime_models_file=Path(values.models_file).expanduser(),
            build_file=Path(values.build_file).expanduser(),
            engine_file=Path(values.engine_file).expanduser(),
            logs_dir=Path(values.logs_dir).expanduser(),
            run_dir=Path(values.run_dir).expanduser(),
        )

    # --- edit ----------------------------------------------------------
    def set(self, key: str, value: str) -> str:
        """Set one field; returns '' when accepted, else the reason."""
        if key not in self.values.as_dict():
            return f"{key} is not a lab path"
        text = str(value).strip().strip('"').strip()
        if not text:
            return f"{key} cannot be empty"
        data = self.values.as_dict()
        data[key] = text
        self._values = SettingsValues(**data)
        self._dirty = True
        return ""

    def set_many(self, values: dict[str, str]) -> str:
        for key, value in values.items():
            reason = self.set(key, value)
            if reason:
                return reason
        return ""

    # --- save ----------------------------------------------------------
    def save(self) -> str:
        if not self._dirty:
            return "no change to save"
        data: dict[str, Any] = {}
        try:
            existing = json.loads(self.config_file.read_text(encoding="utf-8-sig"))
            if isinstance(existing, dict):
                data.update(existing)
        except Exception:  # noqa: BLE001 - first save has no old file
            pass
        values = self._values.as_dict()
        data["lab_home"] = values["lab_home"]
        data["paths"] = {key: values[key] for key in PATH_KEYS}
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        temp = self.config_file.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        if self.config_file.is_file():
            try:
                bak = self.config_file.with_suffix(".json.bak")
                bak.write_bytes(self.config_file.read_bytes())
            except OSError:
                pass
        os.replace(temp, self.config_file)
        # The running app follows the new home at once; the next launch reads
        # the same value from settings.json.
        os.environ["LAB_HOME"] = values["lab_home"]
        self._dirty = False
        return ""

    def reset(self) -> None:
        self._values = self._defaults()
        self._dirty = True

    def file_state(self) -> str:
        if not self.config_file.is_file():
            return f"missing: {self.config_file}"
        return f"{self.config_file.name}  {'unsaved edits' if self._dirty else 'saved'}"

    # --- backup list ---------------------------------------------------
    def backups(self) -> list[Path]:
        folder = Path(self._values.backup_dir).expanduser()
        try:
            files = [item for item in folder.iterdir() if item.suffix == ".exe" or item.name.startswith("hyper-")]
        except OSError:
            return []
        return sorted(files, key=lambda item: item.stat().st_mtime, reverse=True)


__all__ = ["PATH_KEYS", "SettingsStore", "SettingsValues"]
