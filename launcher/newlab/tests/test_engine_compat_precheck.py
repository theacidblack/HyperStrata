"""Engine-update compatibility precheck (fast lane, no build, no card).

Every arch must ship its preset inside its binary and its evolution record
beside it, or a new release can break a user setup silently:

- ``arch/<arch>/UPDATES.md`` exists with at least one ``## `` release section.
- ``arch/<arch>/**/defaults.hpp`` exists and carries `--defaults` rows.
- Every field a lab preset (``dev/launcher/presets.json``) sets for that
  family has a `--defaults` row in the engine (core fields), so the lab can
  always read the preset truth from the binary it resolved the row against.

A new engine default or preset field that skips these fails here first.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]  # repo root (dev/ sits below it)
ARCHES = {
    "qwen4": "qwen4",
    "flint": "flint",
    "inkling2": "inkling2",
    "qwen36": "qwen35",
}

# Preset field -> --defaults row name (aliases the lab/editor spellings use).
FIELD_TO_ROW = {
    "ctx": "max-context",
    "kv": "kv",
    "kv_whole": "kv-whole",
    "kv_rotate": "kv-rotate",
    "batch": "prompt-batch",
    "window": "window",
    "tail_skip": "tail-skip",
    "swaps": "expert-swaps",
    "threads": "threads",
    "draft": "draft",
    "mtp": "mtp",
    "mtp_guesses": "mtp-guesses",
    "ngram": "ngram",
    "ngram_guesses": "ngram-guesses",
    "ngram_match": "ngram-match",
    "ram_experts": "ram-experts-mib",
    "vram_reserve": "vram-reserve-mib",
    "phase_prefill": "phase-prefill-mib",
    "phase_decode": "phase-decode-mib",
    "expert_stage_mib": "expert-stage-mib",
}

_ROW_RE = re.compile(r'\{\s*"([a-z0-9][a-z0-9-]*)"\s*,')


def _defaults_rows(arch_dir: Path) -> set[str]:
    names: set[str] = set()
    for path in arch_dir.rglob("defaults.hpp"):
        names |= set(_ROW_RE.findall(path.read_text(encoding="utf-8", errors="replace")))
    return names


def _presets() -> list[dict]:
    data = json.loads((ROOT / "dev" / "launcher" / "presets.json").read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("presets", [])


@pytest.mark.parametrize("family,arch", sorted(ARCHES.items()))
def test_engine_ships_updates_record(family: str, arch: str) -> None:
    updates = ROOT / "dev" / "src" / "hyper" / "arch" / arch / "UPDATES.md"
    assert updates.is_file(), f"{arch} has no UPDATES.md shipped with the engine"
    text = updates.read_text(encoding="utf-8")
    assert re.search(r"^## \S", text, flags=re.M), f"{arch} UPDATES.md has no release section"


@pytest.mark.parametrize("family,arch", sorted(ARCHES.items()))
def test_engine_defaults_table_covers_core_preset_fields(family: str, arch: str) -> None:
    arch_dir = ROOT / "dev" / "src" / "hyper" / "arch" / arch
    rows = _defaults_rows(arch_dir)
    assert len(rows) >= 10, f"{arch} --defaults table missing or near-empty: {sorted(rows)}"
    preset_fields: set[str] = set()
    for row in _presets():
        if row.get("family") == family:
            preset_fields |= set((row.get("fields") or {}).keys())
    missing = [
        field
        for field in sorted(preset_fields & FIELD_TO_ROW.keys())
        if FIELD_TO_ROW[field] not in rows
    ]
    assert not missing, f"{arch} preset fields with no engine --defaults row: {missing}"
