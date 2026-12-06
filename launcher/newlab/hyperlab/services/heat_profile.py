"""Expert heat profiles: the engine's saved profile and its live feed.

The engine writes two files beside a model's pack folder:

``expert-profile.txt`` (format 2, ``Engine::save_profile``)::

    strata-expert-profile 2
    model-bytes <gguf bytes>
    model-arch <family>
    model-layer <layers>
    model-expert <experts a layer>
    model-routed <experts a token>
    model-sample <sha256>
    saved <epoch seconds>
    layer expert used hot
    <layer> <expert> <used> <hot>

``expert-profile.txt.live`` (format 1, ``Engine::write_live_heat``) carries the
same identity plus ``live-cached``, ``live-total``, ``live-hit``,
``live-swaps``, ``live-vram-free``, ``live-reserve`` and one record a
(layer, expert): ``used hot vram age``.

This module only reads.  Every parse is bounded and every failure leaves an
empty profile plus a short reason; nothing here raises into a page.  The legacy
PowerShell lab is the reference for the fields (``experts.ps1``:
``Get-HeatProfile``, ``Get-HeatLiveProfile``; ``runconfig.ps1``:
``Read-ProfileHeader``, ``Get-ExpertProfileInfo``).

The catalog module is imported lazily and every pack helper is looked up by
name with a local fallback, so the launcher's live panel still finds a profile
while ``catalog.py`` is being edited.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PROFILE_NAME = "expert-profile.txt"
LIVE_SUFFIX = ".live"

# The legacy rule: a live feed older than an hour is not this run (experts.ps1
# Screen-Experts reads a file as fresh only while it is under 3600 s old).
LIVE_STALE_SECONDS = 3600.0
# The badge turns amber after a minute without a write (experts.ps1: LiveView).
LIVE_AGING_SECONDS = 60.0

_HEADER_BYTES = 4096
_HEADER_LINES = 24
_MAX_PROFILE_BYTES = 8 * 1024 * 1024
_MAX_RECORDS = 2_000_000
_DIGITS = re.compile(r"\d+")


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ProfileHeader:
    """Model binding at the top of a profile, format 2 or the legacy form."""

    path: str = ""
    exists: bool = False
    length: int = 0
    mtime: float = 0.0
    version: int = 0
    model_bytes: int = 0
    model_arch: str = ""
    layers: int = 0
    experts: int = 0
    routed: int = 0
    dense: bool = False
    model_name: str = ""
    saved: int = 0
    error: str = ""

    @property
    def has_binding(self) -> bool:
        return self.version >= 2 and self.model_bytes > 0

    def different_model(self, gguf_bytes: int | None) -> bool:
        """True only when both sides are known and disagree (legacy rule)."""
        if not self.has_binding or not gguf_bytes or gguf_bytes <= 0:
            return False
        return self.model_bytes != gguf_bytes


@dataclass(frozen=True)
class ExpertProfile:
    """One profile or live feed, parsed into layer x expert matrices."""

    path: str = ""
    exists: bool = False
    length: int = 0
    mtime: float = 0.0
    live: bool = False
    dense: bool = False
    layers: int = 0
    experts: int = 0
    model_bytes: int = 0
    model_arch: str = ""
    saved: int = 0
    hot: tuple[tuple[int, ...], ...] = ()
    used: tuple[tuple[int, ...], ...] = ()
    vram: tuple[tuple[int, ...], ...] = ()
    age: tuple[tuple[int, ...], ...] = ()
    row_sum: tuple[int, ...] = ()
    col_sum: tuple[int, ...] = ()
    total: int = 0
    peak: int = 0
    rows: int = 0
    on_card: int = 0
    card_total: int = 0
    hit: int = 0
    swaps: int = 0
    free_mib: int = 0
    reserve_mib: int = 0
    truncated: bool = False
    error: str = ""

    @property
    def has_data(self) -> bool:
        return self.rows > 0 and self.layers > 0 and self.experts > 0

    @property
    def shape(self) -> str:
        if self.layers <= 0 or self.experts <= 0:
            return "no expert layer"
        return f"{self.layers} layers x {self.experts} experts"

    def hot_at(self, layer: int, expert: int) -> int:
        return self.hot[layer][expert] if self.has_data else 0

    def used_at(self, layer: int, expert: int) -> int:
        return self.used[layer][expert] if self.has_data else 0

    def in_vram(self, layer: int, expert: int) -> bool:
        return bool(self.has_data and self.live and self.vram[layer][expert] == 1)

    def idle_at(self, layer: int, expert: int) -> int:
        return self.age[layer][expert] if self.has_data and self.live else 0


@dataclass(frozen=True)
class ProfileBinding:
    """What one model's profile says about the file on disk (legacy info row)."""

    path: str = ""
    exists: bool = False
    length: int = 0
    mtime: float = 0.0
    model_bytes: int = 0
    gguf_bytes: int = 0
    has_header: bool = False
    different_model: bool = False
    error: str = ""


@dataclass(frozen=True)
class ProfileRef:
    """One model's pack: where its profile lives and what it is called."""

    key: str
    title: str
    path: str
    gguf_bytes: int = 0
    ready: bool = True


@dataclass(frozen=True)
class Feed:
    """The profile a page should show, and why that one."""

    profile: ExpertProfile = field(default_factory=ExpertProfile)
    key: str = ""
    title: str = ""
    source: str = "none"  # "live", "saved" or "none"
    note: str = ""
    live_age: float | None = None
    stale: bool = False


# --------------------------------------------------------------------------
# Catalog compat: lazy imports, several helper names, local fallback
# --------------------------------------------------------------------------
def _catalog() -> Any:
    try:
        from .. import catalog  # noqa: PLC0415 - lazy on purpose
    except Exception:  # noqa: BLE001 - catalog.py may be mid-edit
        return None
    return catalog


def sanitize_key(text: str) -> str:
    """A pack key as the legacy lab builds it (catalog.ps1: Get-PackKey)."""
    key = re.sub(r"[^A-Za-z0-9_-]+", "_", text or "").strip("_")
    return key or "model"


def _field(source: Any, name: str) -> str:
    if source is None:
        return ""
    if isinstance(source, Mapping):
        value = source.get(name, "")
    else:
        value = getattr(source, name, "")
    return "" if value is None else str(value)


def pack_key(model: Any) -> str:
    """The model's pack folder name, through the catalog when it has a helper."""
    module = _catalog()
    if module is not None:
        for helper in ("pack_key", "get_pack_key", "model_pack_key"):
            function = getattr(module, helper, None)
            if callable(function):
                try:
                    value = function(model)
                except Exception:  # noqa: BLE001
                    value = ""
                if value:
                    return sanitize_key(str(value))
    raw = _field(model, "id")
    if not raw:
        gguf = _field(model, "gguf")
        if gguf:
            raw = Path(gguf).stem
    if not raw:
        raw = _field(model, "family")
    return sanitize_key(raw)


def default_packs_root() -> Path:
    """LAB_HOME/packs, through the catalog when it can answer."""
    module = _catalog()
    if module is not None:
        for helper in ("packs_root", "get_packs_root"):
            function = getattr(module, helper, None)
            if callable(function):
                try:
                    value = function()
                except Exception:  # noqa: BLE001
                    value = None
                if value:
                    return Path(value)
        paths = getattr(module, "paths", None)
        if callable(paths):
            try:
                home = getattr(paths(), "lab_home", None)
            except Exception:  # noqa: BLE001
                home = None
            if home:
                return Path(home) / "packs"
    override = os.environ.get("LAB_HOME", "").strip()
    if override:
        return Path(override).expanduser() / "packs"
    # services/ -> hyperlab/ -> newlab/ -> launcher/ -> dev/ -> workspace/
    return Path(__file__).resolve().parents[5] / "hyper-lab" / "packs"


def profile_path(model: Any, packs_root: Path | None = None) -> Path | None:
    """``<packs>/<key>/expert-profile.txt``; None only when no packs root."""
    module = _catalog()
    if module is not None:
        for helper in ("expert_profile_path", "get_expert_profile_path"):
            function = getattr(module, helper, None)
            if callable(function):
                try:
                    value = function(model)
                except Exception:  # noqa: BLE001
                    value = None
                if value:
                    return Path(value)
    root = packs_root or default_packs_root()
    if not root:
        return None
    return Path(root) / pack_key(model) / PROFILE_NAME


# --------------------------------------------------------------------------
# Header and files
# --------------------------------------------------------------------------
def _stat(path: Path) -> tuple[bool, int, float]:
    try:
        info = path.stat()
    except OSError:
        return False, 0, 0.0
    return True, int(info.st_size), float(info.st_mtime)


def _header_lines(path: Path) -> list[str]:
    try:
        with path.open("rb") as handle:
            data = handle.read(_HEADER_BYTES)
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[:_HEADER_LINES]


def _keyed(line: str, key: str) -> str:
    """The value after ``key`` with an optional = or : separator."""
    rest = line[len(key) :].lstrip()
    if rest[:1] in ("=", ":"):
        rest = rest[1:].lstrip()
    return rest.strip()


def _int(text: str, default: int = 0) -> int:
    match = re.search(r"-?\d+", text)
    if not match:
        return default
    try:
        return int(match.group(0))
    except ValueError:
        return default


_LEGACY_LAYERS = re.compile(r"layers\s*[=:]?\s*(\d+)", re.IGNORECASE)
_LEGACY_EXPERTS = re.compile(r"experts\s*[=:]?\s*(\d+)", re.IGNORECASE)
_LEGACY_MODEL = re.compile(r"model\s*[=:]\s*(.+)$")


def read_header(path: str | Path) -> ProfileHeader:
    """Parse only the identity block; the body is never touched here."""
    target = Path(path)
    exists, length, mtime = _stat(target)
    base = {
        "path": str(target),
        "exists": exists,
        "length": length,
        "mtime": mtime,
    }
    if not exists:
        return ProfileHeader(**base, error=f"missing: {target.name}")
    version = 0
    model_bytes = 0
    model_arch = ""
    layers = 0
    experts = 0
    routed = 0
    dense = False
    model_name = ""
    saved = 0
    for line in _header_lines(target):
        low = line.lower()
        if line.startswith("strata-expert-profile"):
            version = _int(line)
            continue
        if line.startswith("strata-expert-live"):
            version = 1
            continue
        if line.startswith("model-bytes"):
            model_bytes = max(0, _int(_keyed(line, "model-bytes")))
            continue
        if line.startswith("model-arch"):
            model_arch = _keyed(line, "model-arch")
            continue
        if line.startswith("model-layer"):
            layers = max(0, _int(_keyed(line, "model-layer")))
            continue
        if line.startswith("model-expert"):
            experts = max(0, _int(_keyed(line, "model-expert")))
            continue
        if line.startswith("model-routed"):
            routed = max(0, _int(_keyed(line, "model-routed")))
            continue
        if line.startswith("saved"):
            saved = _int(_keyed(line, "saved"))
            continue
        if line.startswith("layer "):
            break
        if line[:1] in ("#", ";"):
            if "dense" in low:
                dense = True
            found = _LEGACY_LAYERS.search(low)
            if found:
                layers = int(found.group(1))
            found = _LEGACY_EXPERTS.search(low)
            if found:
                experts = int(found.group(1))
            found = _LEGACY_MODEL.search(line)
            if found:
                model_name = found.group(1).strip()
            continue
        # The first record line ends the binding block.
        if line[:1].isdigit():
            break
    if dense:
        experts = 0
    return ProfileHeader(
        **base,
        version=version,
        model_bytes=model_bytes,
        model_arch=model_arch,
        layers=layers,
        experts=experts,
        routed=routed,
        dense=dense,
        model_name=model_name,
        saved=saved,
    )


def binding(path: str | Path, gguf_bytes: int | None = None) -> ProfileBinding:
    """The header plus the model-bytes comparison the editor row shows."""
    header = read_header(path)
    size = int(gguf_bytes or 0)
    return ProfileBinding(
        path=header.path,
        exists=header.exists,
        length=header.length,
        mtime=header.mtime,
        model_bytes=header.model_bytes,
        gguf_bytes=size,
        has_header=header.has_binding,
        different_model=header.different_model(size),
        error=header.error,
    )


def _read_body(path: Path) -> tuple[list[str], bool]:
    try:
        with path.open("rb") as handle:
            data = handle.read(_MAX_PROFILE_BYTES + 1)
    except OSError:
        return [], False
    truncated = len(data) > _MAX_PROFILE_BYTES
    text = data[:_MAX_PROFILE_BYTES].decode("utf-8", errors="replace")
    return text.splitlines(), truncated


def _matrix(rows: int, cols: int, fill: int = 0) -> list[list[int]]:
    return [[fill] * cols for _ in range(rows)]


def parse_profile(path: str | Path) -> ExpertProfile:
    """Format 2 first, legacy ``layer expert count`` accepted as used counts."""
    target = Path(path)
    header = read_header(target)
    if not header.exists:
        return ExpertProfile(
            path=header.path, exists=False, error=header.error
        )
    if header.dense:
        return ExpertProfile(
            path=header.path,
            exists=True,
            length=header.length,
            mtime=header.mtime,
            dense=True,
            model_bytes=header.model_bytes,
            model_arch=header.model_arch,
            saved=header.saved,
        )
    lines, capped = _read_body(target)
    records: list[tuple[int, int, int, int]] = []
    bad = 0
    max_layer = -1
    max_expert = -1
    for line in lines:
        text = line.strip()
        if not text or text[0] in "#;" or not text[0].isdigit():
            continue
        parts = text.split()
        if len(parts) < 3:
            bad += 1
            continue
        try:
            layer = int(parts[0])
            expert = int(parts[1])
            used = int(parts[2])
        except ValueError:
            bad += 1
            continue
        hot = used
        if len(parts) >= 4:
            try:
                hot = int(parts[3])
            except ValueError:
                hot = used
        if layer < 0 or expert < 0:
            continue
        records.append((layer, expert, max(0, used), max(0, hot)))
        max_layer = max(max_layer, layer)
        max_expert = max(max_expert, expert)
        if len(records) >= _MAX_RECORDS:
            capped = True
            break
    layers = header.layers or (max_layer + 1)
    experts = header.experts or (max_expert + 1)
    if layers <= 0 or experts <= 0:
        return ExpertProfile(
            path=header.path,
            exists=True,
            length=header.length,
            mtime=header.mtime,
            layers=max(0, layers),
            experts=max(0, experts),
            model_bytes=header.model_bytes,
            model_arch=header.model_arch,
            saved=header.saved,
            error="the profile has no layer or expert count",
        )
    hot = _matrix(layers, experts)
    used = _matrix(layers, experts)
    total = 0
    peak = 0
    seen = 0
    for layer, expert, use, h in records:
        if layer >= layers or expert >= experts:
            continue
        hot[layer][expert] = h
        used[layer][expert] = use
        total += h
        peak = max(peak, h)
        seen += 1
    row_sum = [sum(row) for row in hot]
    col_sum = [0] * experts
    for row in hot:
        for index, value in enumerate(row):
            col_sum[index] += value
    truncated = bool(capped) or (seen < layers * experts)
    return ExpertProfile(
        path=header.path,
        exists=True,
        length=header.length,
        mtime=header.mtime,
        layers=layers,
        experts=experts,
        model_bytes=header.model_bytes,
        model_arch=header.model_arch,
        saved=header.saved,
        hot=tuple(tuple(row) for row in hot),
        used=tuple(tuple(row) for row in used),
        row_sum=tuple(row_sum),
        col_sum=tuple(col_sum),
        total=total,
        peak=peak,
        rows=seen,
        truncated=truncated,
        error="" if seen else "the expert profile has no rows yet",
    )


def parse_live(path: str | Path) -> ExpertProfile | None:
    """The live feed, or None when it carries no usable grid."""
    target = Path(path)
    exists, length, mtime = _stat(target)
    if not exists:
        return None
    lines, _capped = _read_body(target)
    arch = ""
    layers = 0
    experts = 0
    cached = 0
    total_experts = 0
    hit = 0
    swaps = 0
    free = 0
    reserve = 0
    saved = 0
    records: list[tuple[int, int, int, int, int, int]] = []
    for line in lines:
        text = line.strip()
        if not text or text[0] in "#;":
            continue
        if text.startswith("model-arch"):
            arch = _keyed(text, "model-arch")
            continue
        if text.startswith("model-layer"):
            layers = max(0, _int(_keyed(text, "model-layer")))
            continue
        if text.startswith("model-expert"):
            experts = max(0, _int(_keyed(text, "model-expert")))
            continue
        if text.startswith("live-cached"):
            cached = max(0, _int(_keyed(text, "live-cached")))
            continue
        if text.startswith("live-total"):
            total_experts = max(0, _int(_keyed(text, "live-total")))
            continue
        if text.startswith("live-hit"):
            hit = max(0, _int(_keyed(text, "live-hit")))
            continue
        if text.startswith("live-swaps"):
            swaps = max(0, _int(_keyed(text, "live-swaps")))
            continue
        if text.startswith("live-vram-free"):
            free = _int(_keyed(text, "live-vram-free"))
            continue
        if text.startswith("live-reserve"):
            reserve = max(0, _int(_keyed(text, "live-reserve")))
            continue
        if text.startswith("saved"):
            saved = _int(_keyed(text, "saved"))
            continue
        if text.startswith("layer "):
            continue
        parts = text.split()
        if len(parts) < 6:
            continue
        try:
            record = tuple(int(part) for part in parts[:6])
        except ValueError:
            continue
        records.append(record)  # type: ignore[arg-type]
    if layers <= 0 or experts <= 0 or not records:
        return None
    hot = _matrix(layers, experts)
    used = _matrix(layers, experts)
    vram = _matrix(layers, experts)
    age = _matrix(layers, experts)
    total = 0
    peak = 0
    on_card = 0
    for layer, expert, use, h, resident, idle in records:
        if layer < 0 or expert < 0 or layer >= layers or expert >= experts:
            continue
        hot[layer][expert] = h
        used[layer][expert] = max(0, use)
        vram[layer][expert] = 1 if resident == 1 else 0
        age[layer][expert] = max(0, idle)
        total += h
        peak = max(peak, h)
        if resident == 1:
            on_card += 1
    row_sum = [sum(row) for row in hot]
    col_sum = [0] * experts
    for row in hot:
        for index, value in enumerate(row):
            col_sum[index] += value
    return ExpertProfile(
        path=str(target),
        exists=True,
        length=length,
        mtime=mtime,
        live=True,
        layers=layers,
        experts=experts,
        model_arch=arch,
        saved=saved,
        hot=tuple(tuple(row) for row in hot),
        used=tuple(tuple(row) for row in used),
        vram=tuple(tuple(row) for row in vram),
        age=tuple(tuple(row) for row in age),
        row_sum=tuple(row_sum),
        col_sum=tuple(col_sum),
        total=total,
        peak=peak,
        rows=len(records),
        on_card=on_card,
        card_total=total_experts or layers * experts,
        hit=hit,
        swaps=swaps,
        free_mib=free,
        reserve_mib=reserve,
    )


# --------------------------------------------------------------------------
# Discovery and feed choice
# --------------------------------------------------------------------------
def ref_for(model: Any, packs_root: Path | None = None) -> ProfileRef | None:
    path = profile_path(model, packs_root)
    if path is None:
        return None
    gguf = _field(model, "gguf")
    gguf_bytes = 0
    if gguf:
        _exists, size, _mtime = _stat(Path(gguf))
        gguf_bytes = size
    state = _field(model, "state").lower()
    ready = state in ("", "ready", "ok") or not state
    title = _field(model, "title") or _field(model, "name") or pack_key(model)
    return ProfileRef(
        key=pack_key(model),
        title=title,
        path=str(path),
        gguf_bytes=gguf_bytes,
        ready=ready,
    )


def _refs_from_models(models: Iterable[Any], packs_root: Path | None) -> list[ProfileRef]:
    refs: list[ProfileRef] = []
    seen: set[str] = set()
    for model in models:
        ref = ref_for(model, packs_root)
        if ref is None or ref.key in seen:
            continue
        seen.add(ref.key)
        refs.append(ref)
    return refs


def discover(
    packs_root: Path | None = None,
    models: Sequence[Any] | None = None,
) -> tuple[ProfileRef, ...]:
    """Every model pack's profile: the catalog first, the packs folder next."""
    root = Path(packs_root) if packs_root else default_packs_root()
    if models is None and packs_root is not None:
        # An explicit packs root means "look in this folder", not at the catalog.
        models = []
    if models is None:
        module = _catalog()
        loader = getattr(module, "load_models", None) if module else None
        if callable(loader):
            try:
                models, _status = loader()
            except Exception:  # noqa: BLE001
                models = []
        else:
            models = []
    refs = _refs_from_models(models or [], root)
    if refs:
        return tuple(refs)
    # No catalog rows: any pack folder that already holds a profile counts.
    found: list[ProfileRef] = []
    try:
        folders = sorted(root.iterdir()) if root.is_dir() else []
    except OSError:
        folders = []
    for folder in folders:
        try:
            if not folder.is_dir():
                continue
        except OSError:
            continue
        candidate = folder / PROFILE_NAME
        if candidate.is_file() or (folder / (PROFILE_NAME + LIVE_SUFFIX)).is_file():
            found.append(ProfileRef(folder.name, folder.name, str(candidate)))
    return tuple(found)


def live_path(profile_path_text: str) -> Path:
    return Path(profile_path_text + LIVE_SUFFIX)


def _mtime_of(path: Path) -> float:
    exists, _length, mtime = _stat(path)
    return mtime if exists else 0.0


def pick_feed(
    refs: Sequence[ProfileRef],
    now: float | None = None,
    running_key: str = "",
) -> Feed:
    """The newest feed; a stale live file falls back to a saved profile.

    The legacy rule (``Screen-Experts``): use ``<profile>.live`` only when it is
    at least as new as the profile and under an hour old.  A live feed chosen
    here is reported with its age; an older one is named stale and the saved
    profile is shown instead, preferring a ready model that is not running.
    """
    if not refs:
        return Feed(profile=ExpertProfile(error="no model pack found"))
    clock = now if now is not None else _now()
    ordered = sorted(
        refs,
        key=lambda ref: max(_mtime_of(Path(ref.path)), _mtime_of(live_path(ref.path))),
        reverse=True,
    )
    newest = ordered[0]
    live_file = live_path(newest.path)
    live_mtime = _mtime_of(live_file)
    profile_mtime = _mtime_of(Path(newest.path))
    note = ""
    if live_mtime > 0:
        age = max(0.0, clock - live_mtime)
        newer = continuous(live_mtime, profile_mtime)
        if newer and age < LIVE_STALE_SECONDS:
            profile = parse_live(live_file)
            if profile is not None:
                return Feed(
                    profile=profile,
                    key=newest.key,
                    title=newest.title,
                    source="live",
                    note=feed_age_text(age),
                    live_age=age,
                )
        if age >= LIVE_STALE_SECONDS:
            note = (
                f"live feed is stale ({age_text(age)} old); "
                "showing the last saved profile"
            )
        elif not newer:
            note = "live feed is older than the saved profile; showing the saved profile"
    # Saved profile fallback: a ready model that is not running comes first.
    candidates = [ref for ref in ordered if ref.ready]
    if running_key:
        idle = [ref for ref in candidates if ref.key != running_key]
        if idle:
            candidates = idle
    if not candidates:
        candidates = ordered
    chosen = candidates[0]
    profile = parse_profile(chosen.path)
    if not profile.exists and chosen is not newest:
        profile = parse_profile(newest.path)
        chosen = newest
    if not note:
        note = profile.error or "saved profile"
    return Feed(
        profile=profile,
        key=chosen.key,
        title=chosen.title,
        source="saved" if profile.exists else "none",
        note=note,
        stale=bool(live_mtime > 0 and clock - live_mtime >= LIVE_STALE_SECONDS),
    )


def continuous(live_mtime: float, profile_mtime: float) -> bool:
    """A live file written in the same or a later second than the profile."""
    return live_mtime >= profile_mtime


def _now() -> float:
    return time.time()


def age_text(seconds: float) -> str:
    value = int(max(0.0, seconds))
    if value >= 3600:
        return f"{value // 3600}h {(value % 3600) // 60}m"
    if value >= 60:
        return f"{value // 60}m {value % 60}s"
    return f"{value}s"


def feed_age_text(seconds: float) -> str:
    """The live badge: 'live now', 'live 12s ago' or 'LIVE STALE 3m'."""
    value = int(max(0.0, seconds))
    if value < 2:
        return "live now"
    if value >= LIVE_AGING_SECONDS:
        return f"LIVE STALE {age_text(seconds)}"
    return f"live {age_text(seconds)} ago"


def model_mismatch(profile: ExpertProfile, gguf_bytes: int | None) -> bool:
    """True only when a format 2 binding and the file on disk disagree."""
    if not gguf_bytes or gguf_bytes <= 0 or not profile.model_bytes:
        return False
    return profile.model_bytes != gguf_bytes


__all__ = [
    "LIVE_AGING_SECONDS",
    "LIVE_STALE_SECONDS",
    "PROFILE_NAME",
    "ExpertProfile",
    "Feed",
    "ProfileBinding",
    "ProfileHeader",
    "ProfileRef",
    "age_text",
    "binding",
    "continuous",
    "default_packs_root",
    "discover",
    "feed_age_text",
    "live_path",
    "model_mismatch",
    "pack_key",
    "parse_live",
    "parse_profile",
    "pick_feed",
    "profile_path",
    "read_header",
    "ref_for",
    "sanitize_key",
]
