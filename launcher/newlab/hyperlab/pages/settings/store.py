"""Settings persistence: LAB_HOME, the lab paths, the CPU choice and the lab keys.

The file keeps every key another pass wrote.  A save writes
``settings.json.tmp``, copies the old file to ``settings.json.bak``, then
replaces the file, so a crash never leaves half a JSON document.  Loading never
raises: a damaged file yields defaults plus a status sentence.

Fields read and written here, all on the Settings screen:

* ``lab_home`` and ``paths`` (six folders);
* ``pin`` - the one CPU choice, ``{"kind": "auto" | "custom", "logical": [...]}``,
  the sorted logical processors every launcher's auto resolves to and the engine
  pins with ``--cpu-threads``;
* ``tick`` (the visible refresh, 1-5 s);
* ``run_logs`` (keep a log file for each run).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from hyperlab import catalog
from hyperlab.services import catalog_store
from hyperlab.services import pin_selection
from hyperlab.tokens import palette

PATH_KEYS = ("models_file", "build_file", "engine_file", "logs_dir", "run_dir", "backup_dir")
SCALAR_KEYS = (
    "pin",
    "tick",
    "run_logs",
    "server_log",
    "engine_log",
    "theme",
    "boot_anim",
    "keep_running",
)
TICK_CHOICES = (1, 2, 3, 4, 5)
THEME_CHOICES = tuple(palette.THEME_ORDER)


def normalize_theme(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in THEME_CHOICES else palette.DEFAULT_THEME


def clamp_tick(value: Any) -> int:
    """The refresh tick, always 1..5."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 1
    return max(TICK_CHOICES[0], min(TICK_CHOICES[-1], number))


def as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in ("", "none", "null"):
        return default
    return text not in ("false", "0", "off", "no")


def as_int_list(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, int)):
        value = [part for part in str(value).replace(";", ",").split(",") if part.strip()]
    if not isinstance(value, (list, tuple, set)):
        return ()
    out: list[int] = []
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number not in out:
            out.append(number)
    return tuple(sorted(out))


@dataclass(frozen=True)
class SettingsValues:
    lab_home: str
    models_file: str
    build_file: str
    engine_file: str
    logs_dir: str
    run_dir: str
    backup_dir: str
    pin: pin_selection.PinSelection = pin_selection.PinSelection()
    tick: int = 1
    run_logs: bool = True
    server_log: bool = False
    engine_log: bool = False
    theme: str = palette.DEFAULT_THEME
    boot_anim: bool = True
    keep_running: bool = False
    wsl_distro: str = "Ubuntu-24.04"

    def as_dict(self) -> dict[str, Any]:
        return {
            "lab_home": self.lab_home,
            "models_file": self.models_file,
            "build_file": self.build_file,
            "engine_file": self.engine_file,
            "logs_dir": self.logs_dir,
            "run_dir": self.run_dir,
            "backup_dir": self.backup_dir,
            "pin": self.pin,
            "tick": self.tick,
            "run_logs": self.run_logs,
            "server_log": self.server_log,
            "engine_log": self.engine_log,
            "theme": self.theme,
            "boot_anim": self.boot_anim,
            "keep_running": self.keep_running,
            "wsl_distro": self.wsl_distro,
        }

    def path_dict(self) -> dict[str, str]:
        return {key: str(self.as_dict()[key]) for key in ("lab_home",) + PATH_KEYS}


class SettingsStore:
    """Read and write the settings file the five wired pages share."""

    def __init__(self, base: catalog.LabPaths | None = None) -> None:
        self.base = base or catalog.paths()
        self.config_file = self.base.settings_file
        self._values = self._load()
        # What the file held when this store was read: the page marks a row
        # changed only when its value differs from this, never from the last
        # painted frame.
        self._loaded = self._values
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
        data["pin"] = pin_selection.selection_from_json(
            raw.get("pin", values.pin.as_dict())
        )
        data["tick"] = clamp_tick(raw.get("tick", values.tick))
        data["run_logs"] = as_bool(raw.get("run_logs"), values.run_logs)
        data["server_log"] = as_bool(raw.get("server_log"), values.server_log)
        data["engine_log"] = as_bool(raw.get("engine_log"), values.engine_log)
        data["theme"] = normalize_theme(raw.get("theme"))
        data["boot_anim"] = as_bool(raw.get("boot_anim"), values.boot_anim)
        data["keep_running"] = as_bool(
            raw.get("keep_running_on_exit"), values.keep_running
        )
        distro = str(raw.get("wsl_distro") or "").strip()
        if distro:
            data["wsl_distro"] = distro
        return SettingsValues(**data)

    @property
    def values(self) -> SettingsValues:
        return self._values

    @property
    def dirty(self) -> bool:
        return self._dirty

    # --- changed since load --------------------------------------------
    def changed_keys(self) -> tuple[str, ...]:
        """Every setting whose value differs from the file this store read."""
        loaded = self._loaded.as_dict()
        current = self._values.as_dict()
        order = ("lab_home",) + PATH_KEYS + SCALAR_KEYS
        return tuple(key for key in order if current.get(key) != loaded.get(key))

    def is_changed(self, *keys: str) -> bool:
        """True when any of ``keys`` differs from load, for one row's marker."""
        changed = set(self.changed_keys())
        return any(key in changed for key in keys)

    def loaded_file_name(self) -> str:
        return self.config_file.name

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
            backup_dir=Path(values.backup_dir).expanduser(),
        )

    # --- edit ----------------------------------------------------------
    def set(self, key: str, value: Any) -> str:
        """Set one path field; returns '' when accepted, else the reason."""
        if key not in ("lab_home",) + PATH_KEYS:
            return f"{key} is not a lab path"
        text = str(value).strip().strip('"').strip()
        if not text:
            return f"{key} cannot be empty"
        data = self._values.as_dict()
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

    def _replace(self, **changes: Any) -> None:
        data = self._values.as_dict()
        data.update(changes)
        self._values = SettingsValues(**data)
        self._dirty = True

    def set_pin(self, logical: Iterable[Any]) -> pin_selection.PinSelection:
        """Save one custom logical mask: the value every launcher's auto uses."""
        chosen = pin_selection.selection(
            pin_selection.KIND_CUSTOM, pin_selection.parse_mask(list(logical))
        )
        self._replace(pin=chosen)
        return self._values.pin

    def set_pin_selection(self, value: Any) -> pin_selection.PinSelection:
        """Save a PinSelection or the saved dict shape, kind included."""
        chosen = pin_selection.selection_from_json(value)
        self._replace(pin=chosen)
        return self._values.pin

    def set_tick(self, tick: Any) -> int:
        self._replace(tick=clamp_tick(tick))
        return self._values.tick

    def set_run_logs(self, on: Any) -> bool:
        self._replace(run_logs=as_bool(on, self._values.run_logs))
        return self._values.run_logs

    def set_server_log(self, on: Any) -> bool:
        self._replace(server_log=as_bool(on, self._values.server_log))
        return self._values.server_log

    def set_engine_log(self, on: Any) -> bool:
        self._replace(engine_log=as_bool(on, self._values.engine_log))
        return self._values.engine_log

    def set_theme(self, name: Any) -> str:
        self._replace(theme=normalize_theme(name))
        return self._values.theme

    def set_boot_anim(self, on: Any) -> bool:
        self._replace(boot_anim=as_bool(on, self._values.boot_anim))
        return self._values.boot_anim

    def set_keep_running(self, on: Any) -> bool:
        self._replace(keep_running=as_bool(on, self._values.keep_running))
        return self._values.keep_running

    def set_wsl_distro(self, name: Any) -> str:
        text = str(name or "").strip()
        if text:
            self._replace(wsl_distro=text)
        return self._values.wsl_distro

    # --- save ----------------------------------------------------------
    def save(self) -> str:
        if not self._dirty:
            return "no change to save"
        data: dict[str, Any] = {}
        existing_ok = True
        try:
            existing = json.loads(self.config_file.read_text(encoding="utf-8-sig"))
            if isinstance(existing, dict):
                data.update(existing)
            else:
                existing_ok = False
        except FileNotFoundError:
            pass
        except Exception:  # noqa: BLE001 - a damaged file keeps its backup
            existing_ok = False
        values = self._values.as_dict()
        data["lab_home"] = values["lab_home"]
        data["paths"] = {key: values[key] for key in PATH_KEYS}
        data["pin"] = values["pin"].as_dict()
        # The pin is one key now; drop the retired mode/cores/threads fields so
        # services cannot read a second, stale pin.
        for legacy in ("mode", "cores", "threads", "cpu_pin"):
            data.pop(legacy, None)
        data["tick"] = values["tick"]
        data["run_logs"] = values["run_logs"]
        data["server_log"] = values["server_log"]
        data["engine_log"] = values["engine_log"]
        data["theme"] = values["theme"]
        data["boot_anim"] = values["boot_anim"]
        data["keep_running_on_exit"] = values["keep_running"]
        data["wsl_distro"] = values["wsl_distro"]
        temp = self.config_file.with_suffix(".json.tmp")
        try:
            self.config_file.parent.mkdir(parents=True, exist_ok=True)
            temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            # Keep the old file as .bak, but never let a damaged file overwrite
            # the last good backup: one unrelated toggle would then lose both.
            if existing_ok and self.config_file.is_file():
                try:
                    bak = self.config_file.with_suffix(".json.bak")
                    bak.write_bytes(self.config_file.read_bytes())
                except OSError:
                    pass
            os.replace(temp, self.config_file)
        except OSError as exc:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            return catalog_store.write_failure(
                self.config_file, "the settings file", exc
            ).message
        # The caller that owns the app follows the new home; the next launch
        # reads the same value from settings.json.
        self._dirty = False
        self._loaded = self._values
        return ""

    def reset(self) -> None:
        self._values = self._defaults()
        self._dirty = True

    def defaults(self) -> SettingsValues:
        """The shipped values every row can show beside the current one."""
        return self._defaults()

    def is_default(self, key: str) -> bool:
        return str(self._values.as_dict().get(key)) == str(self._defaults().as_dict().get(key))

    def restore_defaults(self) -> None:
        """Back to the shipped values, theme included; the caller saves."""
        self.reset()

    def file_state(self) -> str:
        if not self.config_file.is_file():
            return f"missing: {self.config_file}"
        return f"{self.config_file.name}  {'unsaved edits' if self._dirty else 'saved'}"

    # --- backup list ---------------------------------------------------
    def backups(self) -> list[Path]:
        folder = Path(self._values.backup_dir).expanduser()
        try:
            files = [
                item
                for item in folder.iterdir()
                if item.is_file() and item.name.startswith("hyper-")
            ]
        except OSError:
            return []
        return sorted(files, key=lambda item: item.stat().st_mtime, reverse=True)


__all__ = [
    "PATH_KEYS",
    "SCALAR_KEYS",
    "SettingsStore",
    "SettingsValues",
    "THEME_CHOICES",
    "TICK_CHOICES",
    "as_bool",
    "as_int_list",
    "clamp_tick",
    "normalize_theme",
]
