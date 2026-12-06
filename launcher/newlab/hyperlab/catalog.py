"""Read-only data layer for the new lab.

No scanning, no requests, no writes.  Every loader catches its own errors and
returns an empty value plus a short status string, so a missing file can never
stop a page from painting.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from . import platform

# The package sits at dev/launcher/newlab/hyperlab.
_PACKAGE_DIR = Path(__file__).resolve().parent
_NEWLAB_DIR = _PACKAGE_DIR.parent
_LAUNCHER_DIR = _NEWLAB_DIR.parent
_DEV_ROOT = _LAUNCHER_DIR.parent
_WORKSPACE_ROOT = _DEV_ROOT.parent


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LabPaths:
    dev_root: Path
    lab_home: Path
    models_file: Path
    runtime_models_file: Path
    build_file: Path
    settings_file: Path
    engine_file: Path
    engines_file: Path
    gpu_lanes_file: Path
    logs_dir: Path
    run_dir: Path
    packs_dir: Path = field(default_factory=lambda: default_lab_home() / "packs")
    presets_file: Path = field(default_factory=lambda: _LAUNCHER_DIR / "presets.json")
    user_presets_file: Path = field(default_factory=lambda: default_lab_home() / "presets.json")
    backup_dir: Path = field(default_factory=lambda: default_lab_home() / "backup")


def default_lab_home() -> Path:
    """LAB_HOME wins, else the hyper-lab folder beside dev."""
    override = os.environ.get("LAB_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return _WORKSPACE_ROOT / "hyper-lab"


def default_logs_dir(home: Path) -> Path:
    """Run logs live in the repository, ignored by git, unless LAB_HOME is set.

    ``dev/logs`` is easy to find next to the code and is covered by the
    repository's ``logs/`` ignore rule.  An explicit LAB_HOME (tests, a
    portable install) keeps its own folder under that home.
    """
    if os.environ.get("LAB_HOME", "").strip():
        return home / "logs"
    return _DEV_ROOT / "logs"


def run_logs_dir(lab: LabPaths) -> Path:
    """The lab's own run logs: ``<lab home>/logs``.

    The new server and engine logs live here so a user who chose to keep them
    never has to reach into the repository.  ``dev/logs`` keeps only the files
    an older lab wrote; nothing here reads or removes them.
    """
    return Path(lab.lab_home) / "logs"


def paths() -> LabPaths:
    home = default_lab_home()
    return LabPaths(
        dev_root=_DEV_ROOT,
        lab_home=home,
        models_file=_LAUNCHER_DIR / "models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=platform.engine_path(_DEV_ROOT),
        engines_file=home / "engines.json",
        gpu_lanes_file=_DEV_ROOT / "docs" / "GPU_LANES.md",
        logs_dir=default_logs_dir(home),
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=_LAUNCHER_DIR / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    title: str
    family: str
    arch: str
    quant: str
    size: str
    gguf: str
    context: str
    kv: str
    state: str = ""
    reason: str = ""
    nextn: int = 0
    mmproj: str = ""
    vision: bool = False


_QUANT_RE = re.compile(
    r"(IQ\d[_A-Z0-9]*|Q\d[_A-Z0-9]*|MXFP4|NVFP4|BF16|F16|FP8)", re.IGNORECASE
)


def _size_gib(path: str) -> str:
    """File size in GiB to one decimal, or -- when the path is absent."""
    if not path:
        return "--"
    try:
        candidate = Path(path)
        if not candidate.is_file():
            return "--"
        return f"{candidate.stat().st_size / (1024 ** 3):.1f} GiB"
    except OSError:
        return "--"


def _quant_from_name(name: str) -> str:
    tail = name.rsplit("-", 1)[-1]
    match = _QUANT_RE.search(tail) or _QUANT_RE.search(name)
    return match.group(1).upper() if match else ""


def shorten_middle(text: str, width: int = 40) -> str:
    """Keep both ends of a long path in a fixed width.

    One ellipsis glyph, never three dots: every shortened name in the lab
    ends the same way, so a clipped value is recognisable at a glance.
    """
    if len(text) <= width:
        return text
    keep = max(0, width - 1)
    left = keep // 2
    right = keep - left
    return f"{text[:left]}\u2026{text[-right:] if right else ''}"


def _read_json(path: Path) -> tuple[Any, str]:
    if not path.is_file():
        return None, f"missing: {path}"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), ""
    except Exception as exc:  # noqa: BLE001 - data layer must never raise
        return None, f"unreadable: {path.name} ({type(exc).__name__})"


def load_models(path: LabPaths | None = None) -> tuple[list[ModelInfo], str]:
    """Read the catalog through the store: merge, repair, quarantine."""
    from .services import catalog_store

    lab = path or paths()
    state = catalog_store.load_catalog(lab)
    models: list[ModelInfo] = []
    for row in sorted(state.rows, key=lambda item: str(item.get("id") or "").lower()):
        name = str(row.get("name") or row.get("title") or row.get("id") or "")
        gguf = str(row.get("gguf") or "")
        models.append(
            ModelInfo(
                id=str(row.get("id") or ""),
                name=name,
                title=str(row.get("title") or name),
                family=str(row.get("family") or ""),
                arch=str(row.get("arch") or ""),
                quant=str(row.get("quant") or _quant_from_name(name)),
                size=_size_gib(gguf),
                gguf=gguf,
                context=str(row.get("ctx") or ""),
                kv=str(row.get("kv") or ""),
                nextn=int(row.get("nextn") or 0),
                mmproj=str(row.get("mmproj") or ""),
                vision=bool(row.get("vision")),
            )
        )
    return models, state.status


# --------------------------------------------------------------------------
# Model writes.  Every write lands in the lab data folder.
# --------------------------------------------------------------------------
def save_models(rows: Iterable[dict[str, Any]], lab: LabPaths | None = None) -> Path:
    """Replace the runtime models.json; keep the old file as .bak."""
    from .services import models as models_service

    return models_service.save_rows(lab or paths(), rows)


def save_model(row: dict[str, Any], lab: LabPaths | None = None) -> Path:
    from .services import models as models_service

    return models_service.store_row(lab or paths(), row)


def scan_models(folder: str, add: bool = True, lab: LabPaths | None = None):
    from .services import models as models_service

    return models_service.scan_folder(lab or paths(), folder, add=add)


def new_model(family: str = "qwen36", lab: LabPaths | None = None) -> dict[str, Any]:
    from .services import models as models_service

    return models_service.new_row(lab or paths(), family)


def remove_model(model_id: str, lab: LabPaths | None = None) -> bool:
    from .services import models as models_service

    return models_service.remove_row(lab or paths(), model_id)


# --------------------------------------------------------------------------
# Build / engine
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BuildInfo:
    exists: bool
    version: str
    arch: str
    lane: str
    vision: str
    cuda: str
    jobs: str
    build_dir: str
    engine_path: str
    engine_exists: bool
    engine_mtime: str
    status: str


def _format_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return ""


def _first_str(data: dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _active_engine(lab: LabPaths) -> dict[str, Any]:
    from .services import engines

    try:
        row = engines.active(lab)
    except Exception:  # noqa: BLE001 - a data layer never stops a page
        return {}
    return row if isinstance(row, dict) else {}


def load_build(lab: LabPaths | None = None) -> BuildInfo:
    lab = lab or paths()
    raw, error = _read_json(lab.build_file)
    data = raw if isinstance(raw, dict) else {}
    active = _active_engine(lab)
    engine = lab.engine_file
    if active.get("file"):
        try:
            candidate = Path(str(active["file"]))
            if candidate.is_file():
                engine = candidate
        except OSError:
            pass
    engine_exists = engine.is_file()
    lane = _first_str(data, ("lane", "sm", "sm60"))
    arch_list = active.get("arch")
    if isinstance(arch_list, list) and arch_list:
        lane = str(arch_list[0])
    elif not lane and active.get("arch"):
        lane = str(active.get("arch"))
    exists = not error or bool(active)
    return BuildInfo(
        exists=exists,
        version=_first_str(active, ("version", "label")),
        arch=_first_str(data, ("arch",)),
        lane=lane,
        vision=_first_str(data, ("vision",)),
        cuda=_first_str(data, ("cuda",)),
        jobs=_first_str(data, ("jobs",)),
        build_dir=_first_str(data, ("dir",)),
        engine_path=str(engine),
        engine_exists=engine_exists,
        engine_mtime=_format_mtime(engine) if engine_exists else "",
        status=error or f"build.json from {lab.lab_home.name}",
    )


def lane_text(lane: str) -> str:
    """Render a numeric compute capability as sm_86, else pass it through."""
    lane = (lane or "").strip()
    if not lane:
        return ""
    if lane.isdigit():
        return f"sm_{lane}"
    if lane.lower().startswith("sm_"):
        return lane
    return lane


def build_chip(build: BuildInfo) -> str:
    """Top-bar chip text: ENGINE 0.2.0 - sm_86, or NO BUILD."""
    if not build.exists:
        return "NO BUILD"
    parts = ["ENGINE"]
    if build.version:
        parts.append(build.version.split()[0] if " " in build.version else build.version)
    lane = lane_text(build.lane)
    text = " ".join(parts)
    if lane:
        text = f"{text} - {lane}"
    return text


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SettingsInfo:
    exists: bool
    mode: str
    cores: str
    threads: str
    tick: str
    run_logs: str
    raw: dict[str, Any] = field(default_factory=dict)
    status: str = ""


def load_settings(lab: LabPaths | None = None) -> SettingsInfo:
    lab = lab or paths()
    raw, error = _read_json(lab.settings_file)
    data = raw if isinstance(raw, dict) else {}
    return SettingsInfo(
        exists=not error,
        mode=_first_str(data, ("mode",)),
        cores=_list_text(data.get("cores")),
        threads=_list_text(data.get("threads")),
        tick=_first_str(data, ("tick",)),
        run_logs=_first_str(data, ("run_logs",)),
        raw=data,
        status=error or f"settings.json from {lab.lab_home.name}",
    )


def _list_text(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return "" if value in (None, "") else str(value)


# --------------------------------------------------------------------------
# GPU lanes (parsed from the docs table; never copies the numbers)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LaneInfo:
    lane: str
    compute: str
    cards: str
    builds_with: str
    note: str


_LANE_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|([^|]+)\|([^|]+)\|\s*$", re.MULTILINE
)
_LANE_NOTE_RE = re.compile(
    r"^-\s+\*\*([0-9.]+)\s*\(([^)]*)\)\.\*\*\s*(.*?)(?=^-\s+\*\*|^##\s|^#\s|\Z)",
    re.MULTILINE | re.DOTALL,
)


def load_lanes(lab: LabPaths | None = None) -> tuple[list[LaneInfo], str]:
    lab = lab or paths()
    try:
        text = lab.gpu_lanes_file.read_text(encoding="utf-8")
    except OSError:
        return [], f"missing: {lab.gpu_lanes_file.name}"
    notes: dict[str, str] = {}
    for match in _LANE_NOTE_RE.finditer(text):
        compute, _chip, body = match.groups()
        notes[compute] = " ".join(body.split())
    lanes = [
        LaneInfo(
            lane=lane,
            compute=compute,
            cards=" ".join(cards.split()),
            builds_with=" ".join(builds.split()),
            note=notes.get(compute, ""),
        )
        for lane, compute, cards, builds in _LANE_ROW_RE.findall(text)
    ]
    status = f"{len(lanes)} lane(s) from {lab.gpu_lanes_file.name}"
    return lanes, status


# --------------------------------------------------------------------------
# Logs / run records / heat
# --------------------------------------------------------------------------
def newest_file(folder: Path) -> Path | None:
    try:
        files = [item for item in folder.iterdir() if item.is_file()]
    except OSError:
        return None
    if not files:
        return None
    return max(files, key=lambda item: item.stat().st_mtime)


def newest_log(lab: LabPaths | None = None) -> Path | None:
    return newest_file((lab or paths()).logs_dir)


def newest_run(lab: LabPaths | None = None) -> Path | None:
    return newest_file((lab or paths()).run_dir)


def tail_text(path: Path | None, max_lines: int = 200, max_bytes: int = 256 * 1024) -> str:
    """Read the tail of a file, capped by bytes and lines. Read-only."""
    if path is None:
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            start = max(0, size - max_bytes)
            handle.seek(start)
            data = handle.read(max_bytes)
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()[-max_lines:]
    return "\n".join(lines)


_HEAT_KEYS = {
    "gpu": ("gpu", "gpu_percent", "gpu_util", "gpu_utilization"),
    "vram": ("vram", "vram_percent", "vram_used_percent"),
    "cpu": ("cpu", "cpu_percent"),
}
_HEAT_LOG_RE = re.compile(
    r"\b(GPU|VRAM|CPU)\b[^0-9%]{0,20}(\d{1,3})\s*%", re.IGNORECASE
)


def _as_percent(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 <= number <= 100 else None


def read_heat(lab: LabPaths | None = None) -> dict[str, float | None]:
    """Placeholder gauge values. Settings first, then the newest log line."""
    lab = lab or paths()
    values: dict[str, float | None] = {"gpu": None, "vram": None, "cpu": None}
    settings, _ = _read_json(lab.settings_file)
    if isinstance(settings, dict):
        for role, keys in _HEAT_KEYS.items():
            for key in keys:
                if key in settings:
                    values[role] = _as_percent(settings[key])
                    if values[role] is not None:
                        break
    log_path = newest_log(lab)
    if any(value is None for value in values.values()):
        text = tail_text(log_path, max_lines=200, max_bytes=64 * 1024)
        for role_name, number in _HEAT_LOG_RE.findall(text):
            role = role_name.lower()
            if role in values and values[role] is None:
                values[role] = _as_percent(number)
    return values
