"""Presets: the shipped ``presets.json`` and the user's own beside the catalog.

Ported from ``legacy/lab/presets.ps1``.  A preset is the tuning half of a
launcher (context, sampling, batch, cache); the file path, name, title, arch and
port are never part of it.  The shipped file is read, never edited.  A preset
the user saves lives beside the runtime catalog, in the lab's own folder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import archs, args, catalog_store

_PRESET_FIELDS: tuple[str, ...] = (
    "ctx",
    "kv",
    "kv_whole",
    "kv_rotate",
    "temp",
    "top_p",
    "top_k",
    "min_p",
    "presence",
    "preserve_thinking",
    "batch",
    "window",
    "sequences",
    "kv_slab",
    "draft",
    "draft_vocab",
    "mtp",
    "mtp_guesses",
    "ngram",
    "ngram_guesses",
    "ngram_match",
    "idx_kv",
    "tail_skip",
    "swaps",
    "expert_policy",
    "expert_admit",
    "expert_stage_mib",
    "expert_adapt_every",
    "expert_hit_target",
    "expert_half_min",
    "expert_half_max",
    "expert_half_step",
    "expert_admit_margin",
    "expert_margin",
    "expert_stage_min_share",
    "threads",
    "pin",
    "ram_experts",
    "vram_reserve",
    # The arch environment rows a preset may carry.  They reach the run config's env, never argv.
    "HYPER_AUTOTUNE_EXPERTS",
    "HYPER_KV_HOST",
    "HYPER_BRAIN",
    "HYPER_SCHEDULE",
    "HYPER_EXPERT_PREFETCH",
    "HYPER_EXPERT_PREFETCH_SLOTS",
    "HYPER_QWEN4_DOORBELL",
    "HYPER_QWEN4_SEL_ASYNC",
    "HYPER_QWEN4_CPU_POST",
    "HYPER_QWEN4_CACHE_DECAY",
    "HYPER_QWEN4_HEAD_SUBSET",
    "HYPER_QWEN4_PLE_SPLIT",
    "HYPER_QWEN4_PLE_LATENCY",
    "HYPER_QWEN4_KEEPWARM",
    "HYPER_QWEN4_CACHE_FLOOR",
    "HYPER_QWEN4_ADAPT_WINDOW",
    "HYPER_QWEN4_DRAFT_MAX",
    "--ple-cache-mb",
    "--qsa-top",
    "--mtp-min-p",
    "--mtp-top-p",
    "--mtp-temperature",
    "--mtp-max-depth",
    "phase_prefill",
    "phase_decode",
    "extra",
)


def _lab(lab: Any = None) -> Any:
    if lab is not None:
        return lab
    from hyperlab import catalog

    return catalog.paths()


def preset_file(lab: Any = None) -> Path:
    """The shipped presets file (read only)."""
    base = _lab(lab)
    path = getattr(base, "presets_file", None)
    if path:
        return Path(path)
    return Path(base.models_file).parent / "presets.json"


def user_preset_file(lab: Any = None) -> Path:
    """A preset the user saves lives beside the catalog."""
    base = _lab(lab)
    path = getattr(base, "user_presets_file", None)
    if path:
        return Path(path)
    return Path(base.runtime_models_file).parent / "presets.json"


def read_presets(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    """Read one preset array; a missing or damaged file is an empty list."""
    state = catalog_store.read_json_state(path)
    if not state.exists:
        return [], f"missing: {Path(path).name}"
    if not state.ok:
        return [], f"unreadable: {Path(path).name} ({state.reason})"
    raw = state.json
    if isinstance(raw, dict):
        raw = raw.get("presets", [])
    if not isinstance(raw, list):
        return [], f"unreadable: {Path(path).name} (not a list)"
    rows = [row for row in raw if isinstance(row, dict)]
    return rows, f"{len(rows)} preset(s) from {Path(path).name}"


def _family(key: str) -> str:
    row = archs.arch_row(key)
    return row.family if row else str(key or "")


#: Preset field -> the --defaults row the engine prints for it.
_FIELD_TO_ROW = {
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

#: family -> the --arch name its engine answers to.
_FAMILY_ARCH = {
    "qwen36": "qwen35",
    "qwen4": "qwen4",
    "flint": "flint",
    "inkling2": "inkling2",
}

_INT_FIELDS = {
    "ctx", "batch", "window", "tail_skip", "swaps", "threads",
    "mtp_guesses", "ngram_guesses", "ngram_match", "expert_stage_mib",
}
_BOOL_FIELDS = {"kv_whole", "kv_rotate", "draft", "mtp", "ngram"}


def overlay_engine_defaults(
    preset: dict[str, Any], defaults: dict[str, str]
) -> dict[str, Any]:
    """One shipped preset row with the engine binary's values laid over it.

    The engine is the source of truth: where its ``--defaults`` prints a
    row for a preset field, that value wins; fields it does not print keep
    the shipped row's value.  User-saved presets never reach here.
    """
    if not defaults:
        return preset
    fields = preset.get("fields")
    if not isinstance(fields, dict):
        return preset
    merged = dict(fields)
    for field, row_name in _FIELD_TO_ROW.items():
        if row_name not in defaults or field not in merged:
            continue
        raw = str(defaults[row_name]).strip()
        # Sentinel spellings stay the shipped row's: a negative phase/ram/
        # reserve row is "engine computes it", and threads 0 is "auto".
        # (swaps keeps -1: that is its real preset value, the derived floor.)
        if field in {"phase_prefill", "phase_decode", "ram_experts", "vram_reserve"} and raw.startswith("-"):
            continue
        if field == "threads" and raw == "0":
            continue
        if field in _BOOL_FIELDS:
            merged[field] = raw == "on"
        elif field in _INT_FIELDS:
            try:
                merged[field] = int(float(raw))
            except ValueError:
                continue
        else:
            merged[field] = raw
    return {**preset, "fields": merged}


def list_presets(lab: Any = None, family: str = "") -> list[dict[str, Any]]:
    """The presets for one family: the shipped list, user rows winning by name."""
    if not family:
        return []
    base = _lab(lab)
    shipped, _ = read_presets(preset_file(base))
    user, _ = read_presets(user_preset_file(base))
    fam = _family(family)
    mine = [row for row in user if str(row.get("family") or "") == fam]
    # The selected engine binary is the preset source of truth: its
    # --defaults values overlay the shipped rows at read time.  A binary
    # that cannot answer (or a family it does not carry) leaves rows as-is.
    engine_defaults: dict[str, str] = {}
    try:
        from . import runconfig

        engine_defaults = runconfig.engine_preset_defaults(
            runconfig.resolve_engine(base), _FAMILY_ARCH.get(fam, fam)
        )
    except Exception:  # noqa: BLE001 - a preset list never fails on a probe
        engine_defaults = {}
    out: list[dict[str, Any]] = []
    for preset in shipped:
        if str(preset.get("family") or "") != fam:
            continue
        replace = next(
            (row for row in mine if str(row.get("name") or "") == str(preset.get("name") or "")),
            None,
        )
        # A user-saved preset wins whole; only shipped rows take engine values.
        out.append(replace or overlay_engine_defaults(preset, engine_defaults))
    for preset in mine:
        name = str(preset.get("name") or "")
        if not any(str(row.get("name") or "") == name for row in out):
            out.append(preset)
    return out


def default_preset(lab: Any = None, family: str = "") -> dict[str, Any] | None:
    presets = list_presets(lab, family)
    return presets[0] if presets else None


def arch_template(lab: Any = None, arch: str = "") -> dict[str, Any] | None:
    """The preset for an engine arch.  An alias resolves through the table."""
    base = _lab(lab)
    rows, _ = read_presets(preset_file(base))
    flag_arch = archs.arch_flag_name(arch) or arch
    if flag_arch:
        for preset in rows:
            if str(preset.get("arch") or "") == flag_arch:
                return preset
    fam = archs.family_for_arch(arch)
    if not fam:
        fam = _family(arch)
    if not fam:
        return None
    for preset in rows:
        if str(preset.get("family") or "") == fam:
            return preset
    return None


def preset_fields_from_model(row: dict[str, Any]) -> dict[str, Any]:
    """The tuning a launcher carries now, in the same shape presets.json uses."""
    out = {key: row.get(key, "") for key in _PRESET_FIELDS}
    # The env rows and the arch flags live in the row's args map, not on top.
    mapping = args.convert_args_to_map(row) or {}
    for key in _PRESET_FIELDS:
        if key.startswith("--") or key.startswith("HYPER_"):
            out[key] = mapping.get(key, "")
    return out


def apply_preset(row: dict[str, Any], preset: dict[str, Any] | None) -> None:
    """Lay a preset over a row and write the same values into its args map."""
    if not row or not preset:
        return
    fields = preset.get("fields")
    if not isinstance(fields, dict):
        fields = {}
    for key, value in fields.items():
        row[key] = value
    row["preset"] = str(preset.get("name") or "")
    arch = str(row.get("arch") or "")
    if not archs.is_known_arch(arch):
        return
    mapping = args.convert_args_to_map(row)
    if not mapping:
        mapping = args.new_model_flags(arch)
    if mapping is None:
        return
    for name, field in args.ARG_FIELD_PAIRS.items():
        if field not in row:
            continue
        value = args.arg_value(row.get(field))
        if value == "":
            mapping.pop(name, None)
            continue
        mapping[name] = value
    prefill = args.arg_value(row.get("phase_prefill"))
    decode = args.arg_value(row.get("phase_decode"))
    if prefill and decode:
        mapping["--phase-swap"] = f"{prefill},{decode}"
    else:
        mapping.pop("--phase-swap", None)
    for switch_name, field_name in (
        ("--draft", "draft"),
        ("--mtp", "mtp"),
        ("--ngram", "ngram"),
    ):
        if field_name in row:
            mapping[switch_name] = "on" if args.row_on(row.get(field_name)) else "off"
    for name, field in (("--kv-whole", "kv_whole"), ("--kv-rotate", "kv_rotate")):
        if row.get(field) is not None:
            mapping[name] = "on" if args.row_on(row.get(field)) else "off"
    # A preset may also carry the arch environment rows and the arch flags the
    # map owns by name (--ple-cache-mb and its kind).  They are not in
    # ARG_FIELD_PAIRS: an env row never reaches argv, and an arch flag is set by
    # name, so both are copied from the preset's own keys here.  An empty value
    # clears the row, which is how an owner runs the control arm.
    from . import flags as flag_service

    for key, value in fields.items():
        text = "" if value is None else str(value).strip()
        flag_row = flag_service.flag(key)
        if flag_row is not None and flag_row.env:
            if text == "-":
                text = ""
            if text:
                mapping[key] = text
            else:
                mapping.pop(key, None)
        elif key.startswith("--"):
            if text == "-":
                text = ""
            if text:
                mapping[key] = text
            else:
                mapping.pop(key, None)
    row["extra"] = args.merge_extra_to_args(row, mapping)
    args.apply_caps(row, mapping)
    args.set_model_args(row, mapping)


def save_user_preset(
    lab: Any,
    family: str,
    name: str,
    fields: dict[str, Any],
    note: str = "saved from a launcher",
) -> bool | catalog_store.WriteFailure:
    """Save a preset under the launcher's family; the same name is replaced."""
    if not name or not str(name).strip():
        return False
    base = _lab(lab)
    path = user_preset_file(base)
    existing, _ = read_presets(path)
    fam = _family(family)
    entry = {
        "family": fam,
        "name": str(name),
        "note": note,
        "fields": dict(fields),
    }
    out: list[dict[str, Any]] = []
    replaced = False
    for preset in existing:
        if str(preset.get("family") or "") == fam and str(preset.get("name") or "") == entry["name"]:
            out.append(entry)
            replaced = True
        else:
            out.append(preset)
    if not replaced:
        out.append(entry)
    try:
        catalog_store.atomic_write(path, json.dumps(out, indent=2) + "\n")
    except OSError as exc:
        return catalog_store.write_failure(path, "the preset list", exc)
    return True


__all__ = [
    "apply_preset",
    "arch_template",
    "default_preset",
    "list_presets",
    "preset_fields_from_model",
    "preset_file",
    "read_presets",
    "save_user_preset",
    "user_preset_file",
]
