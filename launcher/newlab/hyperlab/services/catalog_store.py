"""The model catalog store: read, merge, repair, quarantine and write.

Ported from ``legacy/lab/catalog.ps1`` and ``legacy/lab/data.ps1``.  The
runtime ``models.json`` in LAB_HOME wins; the shipped ``launcher/models.json``
is the defaults file.  Rows merge by id and are ordered by id.

A damaged file is never loaded as empty and saved over.  A plain read leaves
it where it is, opens the last good ``.bak`` and says so; the explicit
``repair_catalog`` step renames it ``.bad-<stamp>``.  Every write is atomic:
``.tmp``, copy the old file to ``.bak``, then replace.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

NOTE_CAP = 6


class CatalogUnreadable(RuntimeError):
    """The catalog is damaged and could not be moved aside."""


@dataclass(frozen=True)
class JsonState:
    exists: bool = False
    ok: bool = False
    json: Any = None
    reason: str = ""
    # True when the file could not be read at all.  That is not damage: the
    # file is left where it is, because moving it aside can lose a good list.
    read_error: bool = False


@dataclass(frozen=True)
class CatalogState:
    rows: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)
    status: str = ""
    path: Path | None = None
    load_failed: bool = False
    first_run: bool = False
    repaired: bool = False
    #: The catalog still needs an explicit repair (a damaged file, or rows the
    #: normalizer changed).  A plain read never writes; ``repair_catalog`` does.
    needs_repair: bool = False

    @property
    def write_blocked(self) -> bool:
        """True while the file on disk cannot be read, so a write is refused."""
        return self.load_failed


@dataclass(frozen=True)
class WriteFailure:
    """A refused write: false, with one sentence naming the folder and reason."""

    path: Path | None
    message: str
    ok: bool = False

    def __bool__(self) -> bool:
        return False

    def __str__(self) -> str:
        return self.message

    def __fspath__(self) -> str:
        return str(self.path or "")

    @property
    def name(self) -> str:
        return self.path.name if self.path else ""

    @property
    def parent(self) -> Path:
        return self.path.parent if self.path else Path(".")


def write_failure(path: str | Path, action: str, exc: BaseException) -> WriteFailure:
    """One sentence: what could not be saved, in which folder, and why."""
    target = Path(path)
    reason = " ".join(str(exc).split()) or exc.__class__.__name__
    message = f"{action} could not be saved in {target.parent}: {reason}."
    if len(message) > 300:
        message = message[:297] + "..."
    return WriteFailure(target, message)


# --------------------------------------------------------------------------
# JSON and atomic writes
# --------------------------------------------------------------------------
def atomic_write(path: str | Path, text: str) -> None:
    """Write ``<path>.tmp``, keep the old file as ``<path>.bak``, then replace.

    On any OS error the temporary file is removed and the old file is left
    exactly as it was, so a read-only folder leaves no ``.tmp`` behind.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    try:
        temp.write_text(text, encoding="utf-8", newline="\n")
        if target.is_file():
            try:
                shutil.copyfile(target, target.with_name(target.name + ".bak"))
            except OSError:
                pass
        os.replace(temp, target)
    except OSError:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_json_state(path: str | Path) -> JsonState:
    """Parse one JSON file and say whether it was readable."""
    target = Path(path)
    if not target.is_file():
        return JsonState()
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except OSError:
        return JsonState(
            exists=True, reason="the file cannot be read", read_error=True
        )
    if not raw.strip():
        return JsonState(exists=True, reason="the file is empty")
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return JsonState(exists=True, reason="the JSON does not parse")
    if value is None:
        return JsonState(exists=True, reason="the file holds no JSON")
    return JsonState(exists=True, ok=True, json=value)


def rows_of(raw: Any) -> list[dict[str, Any]]:
    """A model list is either a bare array or {"models": [...]}."""
    if isinstance(raw, dict):
        raw = raw.get("models", [])
    if not isinstance(raw, list):
        return []
    return [row for row in raw if isinstance(row, dict)]


def add_repair_note(notes: list[str], text: str) -> None:
    """Add one single-line note, capped, newest last."""
    line = " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split())
    if not line or line in notes:
        return
    notes.append(line)
    if len(notes) > NOTE_CAP:
        del notes[:-NOTE_CAP]


# --------------------------------------------------------------------------
# Merge and ids
# --------------------------------------------------------------------------
def merge_catalog(
    defaults: Iterable[dict[str, Any]],
    user: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge by id: a user row wins over a shipped row, key by key.

    Shipped rows keep their file order; a user row with a new id follows, in the
    user's own order.  No row is dropped here.
    """
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in defaults:
        key = str(row.get("id") or "")
        if key and key not in by_id:
            by_id[key] = dict(row)
            order.append(key)
    for row in user:
        key = str(row.get("id") or "")
        if not key:
            continue
        if key in by_id:
            merged = dict(by_id[key])
            merged.update(row)
            by_id[key] = merged
        else:
            by_id[key] = dict(row)
            order.append(key)
    return [by_id[key] for key in order]


def _engine_stem(row: dict[str, Any]) -> str:
    """The engine serial a launcher runs, from its own exe/engine fields.

    A saved launcher names the exact binary it runs (``exe`` in a run
    config, ``engine`` on some rows); its stem is that engine's serial in
    the sort, so launchers group by the engine they run, newest stamps
    together, not merely by arch family.
    """
    for key in ("exe", "engine", "engine_id"):
        value = str(row.get(key) or "").strip()
        if value:
            return Path(value).stem.lower()
    return ""


_VERSION_RE = re.compile(r"(\d+(?:\.\d+)*)")


def _engine_version_key(stem: str) -> tuple[tuple[int, ...], str]:
    """(negated version tuple, stem without the version) for one serial.

    Newest first within the same engine line, numerically: 0.10.0 sorts
    ahead of 0.9.0, which a plain string sort gets wrong.
    """
    match = _VERSION_RE.search(stem or "")
    if not match:
        return ((0, 0, 0, 0), stem or "")
    parts = [int(p) for p in match.group(1).split(".")]
    parts += [0] * (4 - len(parts))
    negated = tuple(-p for p in parts[:4])
    line = (stem[: match.start()] + stem[match.end() :]).strip("-_")
    return (negated, line)


def model_sort_key(row: dict[str, Any]) -> tuple:
    """The one catalog order: engine group, engine serial, then model name.

    Every list that reads the store is grouped by the model's own engine, not
    by the id it happened to be given.  A row that names only its GGUF arch is
    resolved through the same family table, so a launcher added by a scan and
    one added by hand land beside each other.  Within an arch group, rows
    naming a specific engine binary sort by that binary's stem, so a new
    engine's launchers sit together instead of interleaving with the old
    binary's.
    """
    from . import archs

    family = str(row.get("family") or "").strip()
    arch = str(row.get("arch") or "").strip()
    found = archs.arch_row(family) or archs.arch_row(arch)
    neg_version, stem_line = _engine_version_key(_engine_stem(row))
    if found is None:
        return (len(archs.ARCH_TABLE), family or arch or "unknown", stem_line, neg_version, "", str(row.get("id") or "").lower())
    try:
        group = archs.ARCH_TABLE.index(found)
    except ValueError:
        group = len(archs.ARCH_TABLE)
    title = str(row.get("name") or row.get("title") or row.get("id") or "").lower()
    return (group, found.family, stem_line, neg_version, title, str(row.get("id") or "").lower())


def sort_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=model_sort_key)


def unique_model_id(base: str, gguf: str, taken: Iterable[str] = ()) -> str:
    """A stable id: base plus the first 4 bytes of SHA1 of the lowercased path."""
    prefix = str(base or "").strip() or "model"
    digest = hashlib.sha1((gguf or "").lower().encode("utf-8")).hexdigest()[:8]
    candidate = f"{prefix}-{digest}"
    names = {str(item).lower() for item in taken if item}
    if candidate.lower() not in names:
        return candidate
    index = 2
    while f"{candidate}-{index}".lower() in names:
        index += 1
    return f"{candidate}-{index}"


# --------------------------------------------------------------------------
# Load and save
# --------------------------------------------------------------------------
def runtime_catalog_path(lab: Any) -> Path:
    return Path(lab.runtime_models_file)


def defaults_catalog_path(lab: Any) -> Path:
    return Path(lab.models_file)


def _preset_ids(lab: Any) -> set[str]:
    state = read_json_state(defaults_catalog_path(lab))
    if not state.ok:
        return set()
    return {
        str(row.get("id") or "").lower()
        for row in rows_of(state.json)
        if row.get("id")
    }


def load_catalog(lab: Any, *, repair: bool = False) -> CatalogState:
    """Read the runtime catalog, merge defaults, and note any damage.

    A plain read never writes: a damaged file is left where it is and the last
    good ``.bak`` is opened.  ``repair=True`` is the explicit maintenance step
    that quarantines the damaged file and saves normalized rows.
    """
    from . import args as args_service

    path = runtime_catalog_path(lab)
    notes: list[str] = []
    first_run = False
    load_failed = False
    rows: list[dict[str, Any]] = []
    needs_repair = False
    damaged = False
    state = read_json_state(path)
    if not state.exists:
        first_run = True
    elif state.ok:
        rows = rows_of(state.json)
    else:
        if not state.exists:
            # vanishes between stat and read: treat as a first run
            first_run = True
        elif state.read_error:
            # A read error is not damage.  Never move the file: the next read
            # can succeed, and moving it aside is how a good list is lost.
            load_failed = True
            add_repair_note(
                notes,
                "the model list could not be read this time; it was left "
                "where it is and will not be overwritten",
            )
            backup = read_json_state(path.with_name(path.name + ".bak"))
            rows = rows_of(backup.json) if backup.ok else []
        else:
            needs_repair = True
            damaged = True
            if repair:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                bad = path.with_name(path.name + f".bad-{stamp}")
                try:
                    os.replace(path, bad)
                    note = (
                        f"the model list was damaged ({state.reason}); "
                        f"the lab opened the last good copy. The damaged file is kept as {bad.name}"
                    )
                except OSError:
                    load_failed = True
                    note = (
                        f"the model list was damaged ({state.reason}) and could not be "
                        "moved aside; the lab will not overwrite it"
                    )
            else:
                note = (
                    f"the model list was damaged ({state.reason}); "
                    "the lab opened the last good copy. O repairs it"
                )
            add_repair_note(notes, note)
            backup = read_json_state(path.with_name(path.name + ".bak"))
            rows = rows_of(backup.json) if backup.ok else []

    defaults_state = read_json_state(defaults_catalog_path(lab))
    defaults = rows_of(defaults_state.json) if defaults_state.ok else []
    merged = merge_catalog(defaults, rows)

    # A shipped id with no file is a leftover seed.  A row the user made keeps
    # its own id; a row with a file stays even when its drive is offline.
    preset = _preset_ids(lab)
    kept = [
        row
        for row in merged
        if row.get("gguf") or str(row.get("id") or "").lower() not in preset
    ]
    kept = sort_rows(kept)
    changed = len(kept) != len(merged)

    repaired = False
    for row in kept:
        try:
            if args_service.normalize(row):
                repaired = True
        except Exception:  # noqa: BLE001 - a bad row never stops the load
            add_repair_note(notes, f"{row.get('id') or 'a row'}: the launcher was not repaired")
    changed = changed or repaired
    needs_repair = needs_repair or changed

    save_failed = False
    should_save = changed or (repair and damaged)
    if repair and should_save and not load_failed:
        try:
            saved = save_catalog(lab, kept, notes=notes)
        except CatalogUnreadable:
            save_failed = True
            add_repair_note(notes, "the model list could not be saved")
        else:
            if isinstance(saved, WriteFailure):
                save_failed = True
                add_repair_note(notes, saved.message)
    if repair and not load_failed and not save_failed:
        # Quarantine and any row rewrite are done; nothing is left pending.
        needs_repair = False
    if not state.exists and not defaults_state.exists:
        status = f"missing: {path.name}"
    elif load_failed:
        status = f"the model list at {path.name} could not be read"
    else:
        status = f"{len(kept)} model(s) from {path.name}"
    return CatalogState(
        kept,
        notes,
        status,
        path,
        load_failed,
        first_run,
        repaired,
        needs_repair,
    )


def repair_catalog(lab: Any) -> CatalogState:
    """The explicit maintenance step: quarantine damage and save repairs.

    Nothing in a page's read path calls this.  A user action does, so a plain
    reload can never move a file or rewrite the catalog behind the user.
    """
    return load_catalog(lab, repair=True)


def save_catalog(
    lab: Any,
    rows: Iterable[dict[str, Any]],
    notes: list[str] | None = None,
) -> Path | WriteFailure:
    """Normalize the args maps, then write the catalog atomically.

    A read-only or missing folder returns :class:`WriteFailure`; the old file
    stays as it was and no temporary file is left behind.
    """
    from . import args as args_service

    path = runtime_catalog_path(lab)
    # The file itself is the evidence, so no process-wide "failed" flag can
    # linger from an earlier page: a successful read clears the block.
    state = read_json_state(path)
    if state.exists and not state.ok:
        raise CatalogUnreadable(
            "the model list could not be read; it will not be overwritten"
        )
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            if not args_service.convert_args_to_map(item):
                args_service.initialize(item)
            args_service.normalize(item)
            args_service.sync_args_to_fields(item)
        except Exception:  # noqa: BLE001 - keep the row as it stands
            if notes is not None:
                add_repair_note(notes, f"{item.get('id') or 'a row'}: the launcher was not normalized")
        out.append(item)
    # Persisted in catalog order (engine group, engine serial, name): a save
    # must never scramble the grouping the lists show.
    out = sort_rows(out)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps({"models": out}, indent=2) + "\n")
    except OSError as exc:
        return write_failure(path, "the model list", exc)
    return path


__all__ = [
    "CatalogState",
    "CatalogUnreadable",
    "JsonState",
    "NOTE_CAP",
    "WriteFailure",
    "add_repair_note",
    "atomic_write",
    "defaults_catalog_path",
    "load_catalog",
    "merge_catalog",
    "read_json_state",
    "repair_catalog",
    "rows_of",
    "runtime_catalog_path",
    "save_catalog",
    "unique_model_id",
    "write_failure",
]
