"""Gate notes and pack paths.

Two small jobs the legacy catalog owned:

* C09: the pack root, the per-model pack key, the pack folder and the
  ``expert-profile.txt`` path a run config names.
* C13: the server writes ``<run config>.gate.json`` when the engine refused a
  flag; this module removes that flag from the launcher, saves once and deletes
  the note.

Nothing here starts the engine or touches a model file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import args, catalog_store


def packs_root(lab: Any) -> Path:
    """The packs root; model packs live under it, one folder per model."""
    base = getattr(lab, "packs_dir", None)
    if base:
        return Path(base)
    return Path(lab.lab_home) / "packs"


def pack_key(row: dict[str, Any] | None) -> str:
    """A per-model pack key, sanitized and stable across runs."""
    raw = str((row or {}).get("id") or "")
    if not raw and row:
        raw = Path(str(row.get("gguf") or "")).stem
    if not raw and row:
        raw = str(row.get("family") or "")
    if not raw:
        raw = "model"
    key = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    return key or "model"


def model_pack(lab: Any, row: dict[str, Any] | None) -> Path:
    """The model's own pack folder: <packs>/<key>."""
    return packs_root(lab) / pack_key(row)


def expert_profile_path(lab: Any, row: dict[str, Any] | None) -> Path:
    """The profile file a run reads and the engine writes."""
    return model_pack(lab, row) / "expert-profile.txt"


def tokenizer_path(lab: Any, row: dict[str, Any] | None) -> Path:
    """The tokenizer pack the server is started with."""
    return model_pack(lab, row) / "tokenizer"


def remove_model_flag(row: dict[str, Any], flag: str) -> bool:
    """Remove one engine flag; the key stays blank so repair cannot refill it."""
    return args.remove_flag(row, flag)


@dataclass(frozen=True)
class GateResult:
    changed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.changed)


def _lab(lab: Any = None) -> Any:
    if lab is not None:
        return lab
    from hyperlab import catalog

    return catalog.paths()


def apply_gate_results(
    lab: Any = None,
    rows: Iterable[dict[str, Any]] | None = None,
    save: bool = True,
) -> GateResult:
    """Apply every ``run/*.gate.json`` note to the catalog rows."""
    base = _lab(lab)
    run_dir = Path(base.run_dir)
    if not run_dir.is_dir():
        return GateResult()
    files = sorted(run_dir.glob("*.gate.json"))
    if not files:
        return GateResult()
    row_list = list(rows) if rows is not None else list(catalog_store.load_catalog(base).rows)
    by_id = {str(row.get("id") or ""): row for row in row_list}
    changed: list[str] = []
    notes: list[str] = []
    orphans: list[str] = []
    done: list[Path] = []
    for note_path in files:
        state = catalog_store.read_json_state(note_path)
        data = state.json if state.ok and isinstance(state.json, dict) else None
        applied = False
        if data is not None:
            ident = str(data.get("launcher_id") or "")
            if not ident:
                ident = re.sub(r"\.json$", "", str(data.get("config") or ""))
            row = by_id.get(ident)
            if row is not None:
                row_changed = False
                for flag in data.get("removed") or []:
                    if remove_model_flag(row, str(flag)):
                        row_changed = True
                        notes.append(f"{flag} from {row.get('title') or ident}")
                if row_changed:
                    args.normalize(row)
                    if ident not in changed:
                        changed.append(ident)
                applied = True
        if applied:
            done.append(note_path)
        else:
            orphan = note_path.with_name(re.sub(r"\.gate\.json$", ".gate.orphan.json", note_path.name))
            try:
                note_path.replace(orphan)
                orphans.append(str(orphan))
            except OSError:
                pass
    if changed and save:
        try:
            catalog_store.save_catalog(base, row_list)
        except (OSError, catalog_store.CatalogUnreadable):
            pass
    for path in done:
        try:
            path.unlink()
        except OSError:
            pass
    return GateResult(changed, notes, orphans)


__all__ = [
    "GateResult",
    "apply_gate_results",
    "expert_profile_path",
    "model_pack",
    "pack_key",
    "packs_root",
    "remove_model_flag",
    "tokenizer_path",
]
