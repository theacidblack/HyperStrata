"""The per-model ``args`` map: normalisation, repair, caps and the MTP rules.

Ported from ``legacy/lab/modelargs.ps1``.  ``args`` is the launcher's whole
configuration and the authoritative value store: flag name to string, ``on`` or
``off`` for a switch, ``""`` for the engine default (never emitted).  The
legacy model fields (``ctx``, ``kv``, ``threads`` ...) are display twins,
refreshed from ``args`` by :func:`sync_args_to_fields`, never the other way.

The map is written and read in the flag registry's own order, so the argv the
server starts is the argv the legacy lab produced.
"""

from __future__ import annotations

from typing import Any

from . import archs, discovery, flags

ARG_FIELD_PAIRS: dict[str, str] = {
    "--max-context": "ctx",
    "--kv": "kv",
    "--threads": "threads",
    "--prompt-batch": "batch",
    "--window": "window",
    "--tail-skip": "tail_skip",
    "--expert-policy": "expert_policy",
    "--expert-stage-mib": "expert_stage_mib",
    "--expert-admit": "expert_admit",
    "--expert-adapt-every": "expert_adapt_every",
    "--expert-hit-target": "expert_hit_target",
    "--expert-half-min": "expert_half_min",
    "--expert-half-max": "expert_half_max",
    "--expert-half-step": "expert_half_step",
    "--expert-admit-margin": "expert_admit_margin",
    "--expert-margin": "expert_margin",
    "--expert-stage-min-share": "expert_stage_min_share",
    "--expert-swaps": "swaps",
    "--ram-experts-mib": "ram_experts",
    "--vram-reserve-mib": "vram_reserve",
    "--temperature": "temp",
    "--top-p": "top_p",
    "--top-k": "top_k",
    "--min-p": "min_p",
    "--mtp-guesses": "mtp_guesses",
    "--ngram-guesses": "ngram_guesses",
    "--ngram-match": "ngram_match",
    "--draft-vocab": "draft_vocab",
    "--draft-model": "draft_model",
    "--mtp-min-p": "mtp_min_p",
    "--mtp-top-p": "mtp_top_p",
    "--mtp-temperature": "mtp_temperature",
    "--mtp-max-depth": "mtp_max_depth",
    "--batch-mtp": "batch_mtp",
    "--stage-mib": "stage_mib",
    "--stage-ahead": "stage_ahead",
    "--stage-read-mib": "stage_read_mib",
    "--cpu-share": "cpu_share",
    "--idx-kv": "idx_kv",
}

# preset field name -> flag name, as New-ModelFlags reads a template
_TEMPLATE_FIELDS: dict[str, str] = {
    "ctx": "--max-context",
    "kv": "--kv",
    "threads": "--threads",
    "swaps": "--expert-swaps",
    "ram_experts": "--ram-experts-mib",
    "vram_reserve": "--vram-reserve-mib",
    "kv_whole": "--kv-whole",
    "kv_rotate": "--kv-rotate",
    "batch": "--prompt-batch",
    "window": "--window",
    "tail_skip": "--tail-skip",
    "expert_policy": "--expert-policy",
    "expert_stage_mib": "--expert-stage-mib",
    "expert_admit": "--expert-admit",
    "expert_adapt_every": "--expert-adapt-every",
    "expert_hit_target": "--expert-hit-target",
    "expert_half_min": "--expert-half-min",
    "expert_half_max": "--expert-half-max",
    "expert_half_step": "--expert-half-step",
    "expert_admit_margin": "--expert-admit-margin",
    "expert_margin": "--expert-margin",
    "expert_stage_min_share": "--expert-stage-min-share",
    "draft": "--draft",
    "mtp": "--mtp",
    "ngram": "--ngram",
    "mtp_guesses": "--mtp-guesses",
    "ngram_guesses": "--ngram-guesses",
    "ngram_match": "--ngram-match",
    "draft_vocab": "--draft-vocab",
    "draft_model": "--draft-model",
    "mtp_min_p": "--mtp-min-p",
    "mtp_top_p": "--mtp-top-p",
    "mtp_temperature": "--mtp-temperature",
    "mtp_max_depth": "--mtp-max-depth",
    "batch_mtp": "--batch-mtp",
    "stage_mib": "--stage-mib",
    "stage_ahead": "--stage-ahead",
    "stage_read_mib": "--stage-read-mib",
    "cpu_share": "--cpu-share",
    "idx_kv": "--idx-kv",
    "temp": "--temperature",
    "top_k": "--top-k",
    "top_p": "--top-p",
    "min_p": "--min-p",
}


def arg_value(value: Any) -> str:
    """A JSON value as the engine's string form."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


def row_on(value: Any) -> bool:
    """A row field that may be a boolean or the word a JSON round trip leaves."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("on", "true", "1", "yes")


# --------------------------------------------------------------------------
# Map access
# --------------------------------------------------------------------------
def convert_args_to_map(row: dict[str, Any] | None) -> dict[str, str] | None:
    """One ordered copy of a row's args, whether a dict or a JSON object."""
    if not isinstance(row, dict):
        return None
    raw = row.get("args")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None
    return {str(key): arg_value(value) for key, value in raw.items()}


def set_model_args(row: dict[str, Any], mapping: dict[str, str]) -> None:
    row["args"] = mapping


def test_model_arg(row: dict[str, Any] | None, name: str) -> bool:
    mapping = convert_args_to_map(row)
    return bool(name and mapping is not None and name in mapping)


def get_model_arg_value(row: dict[str, Any] | None, name: str) -> str:
    mapping = convert_args_to_map(row)
    if not name or mapping is None:
        return ""
    return str(mapping.get(name, ""))


def set_model_arg_value(row: dict[str, Any], name: str, value: Any) -> None:
    """Write one flag and keep the boolean and display twins in step."""
    if not row or not name:
        return
    mapping = convert_args_to_map(row) or {}
    mapping[name] = arg_value(value)
    if name == "--mtp" and arg_value(value) == "on":
        mapping["--draft"] = "off"
        row["draft"] = False
    if name == "--draft" and arg_value(value) == "on":
        mapping["--mtp"] = "off"
        row["mtp"] = False
    set_model_args(row, mapping)
    if name == "--kv-whole":
        row["kv_whole"] = str(arg_value(value)) == "on"
    if name == "--kv-rotate":
        row["kv_rotate"] = str(arg_value(value)) == "on"
    for switch_name, field_name in (
        ("--draft", "draft"),
        ("--mtp", "mtp"),
        ("--ngram", "ngram"),
    ):
        if name == switch_name:
            row[field_name] = arg_value(value) == "on"
    field = ARG_FIELD_PAIRS.get(name)
    if field:
        row[field] = arg_value(value)


def sync_args_to_fields(row: dict[str, Any]) -> None:
    """Refresh the legacy display twins from the authoritative map."""
    mapping = convert_args_to_map(row)
    if mapping is None:
        return
    for name, field in ARG_FIELD_PAIRS.items():
        if name in mapping:
            row[field] = mapping[name]
    for name, field in (
        ("--draft", "draft"),
        ("--mtp", "mtp"),
        ("--ngram", "ngram"),
    ):
        if name in mapping:
            row[field] = mapping[name] == "on"
    if row.get("draft") and row.get("mtp"):
        row["mtp"] = False
    for name, field in (("--kv-whole", "kv_whole"), ("--kv-rotate", "kv_rotate")):
        if name in mapping:
            row[field] = mapping[name] == "on"


def sync_fields_to_args(row: dict[str, Any]) -> None:
    """Copy legacy fields into args for save; MTP is made explicit here."""
    if not row:
        return
    mapping = convert_args_to_map(row)
    if mapping is None:
        arch = str(row.get("arch") or row.get("family") or "")
        mapping = new_model_flags(arch)
    if mapping is None:
        # A row with no arch and no map (a new launcher): keep what it has.
        mapping = {}
    for field, name in _TEMPLATE_FIELDS.items():
        if name not in ARG_FIELD_PAIRS:
            continue
        if field not in row:
            continue
        value = row.get(field)
        if value in (None, ""):
            mapping.pop(name, None)
            continue
        mapping[name] = arg_value(value)
    prefill = row.get("phase_prefill", "")
    decode = row.get("phase_decode", "")
    if arg_value(prefill) and arg_value(decode):
        mapping[flags.PHASE_SWAP] = f"{arg_value(prefill)},{arg_value(decode)}"
    else:
        mapping.pop(flags.PHASE_SWAP, None)
    if row_on(row.get("draft")) and row_on(row.get("mtp")):
        row["mtp"] = False
    for switch_name, field_name in (
        ("--draft", "draft"),
        ("--mtp", "mtp"),
        ("--ngram", "ngram"),
    ):
        if field_name in row:
            mapping[switch_name] = "on" if row_on(row.get(field_name)) else "off"
    for name, field in (("--kv-whole", "kv_whole"), ("--kv-rotate", "kv_rotate")):
        if field in row:
            mapping[name] = "on" if row_on(row.get(field)) else "off"
    set_model_args(row, mapping)


# --------------------------------------------------------------------------
# Template and extra
# --------------------------------------------------------------------------
def merge_extra_to_args(row: dict[str, Any], mapping: dict[str, str]) -> str:
    """Move registry tokens out of a row's free text into its args map."""
    extra = str(row.get("extra") or "")
    if not extra.strip():
        return extra
    tokens = extra.split()
    keep: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            keep.append(token)
            index += 1
            continue
        name = token
        inline = ""
        if "=" in token:
            name, inline = token.split("=", 1)
        flag_row = flags.flag(name)
        known = bool(
            flag_row
            and not (flag_row.env or flag_row.test or flag_row.src)
            and flags.test_flag_arch(flag_row, flags.arch_for_row(row))
        )
        if not known:
            keep.append(token)
            index += 1
            if (
                "=" not in token
                and index < len(tokens)
                and not tokens[index].startswith("--")
            ):
                keep.append(tokens[index])
                index += 1
            continue
        if flag_row.kind == "switch":
            mapping[name] = "on"
            index += 1
            continue
        value = ""
        if inline:
            value = inline
            index += 1
        elif index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            value = tokens[index + 1]
            index += 2
        else:
            index += 1
        mapping[name] = value
    return " ".join(keep)


def new_model_flags(arch: str, template: dict[str, Any] | None = None) -> dict[str, str]:
    """Every flag this arch can use, in registry order, with its value."""
    if template is None:
        try:
            from . import presets as presets_service

            template = presets_service.arch_template(None, arch)
        except Exception:  # noqa: BLE001 - a missing presets.json is no template
            template = None
    flag_arch = archs.arch_flag_name(arch) or arch
    row = archs.arch_row(arch)
    fields = template.get("fields", {}) if isinstance(template, dict) else {}
    if not isinstance(fields, dict):
        fields = {}
    values: dict[str, str] = {
        "--max-context": "131072",
        "--kv": "q4_0",
        "--kv-whole": "off",
        "--kv-rotate": "on",
        "--threads": "auto",
        "--expert-swaps": "64",
        "--ram-experts-mib": "",
        "--lock-experts": "off",
        "--no-gpu-experts": "off",
        "--vram-reserve-mib": "",
        "--vram-pool": "off",
        "--layer-split": "auto",
        "--any-node": "off",
        "--prompt-batch": "1024",
        "--stage-mib": "",
        "--stage-ahead": "",
        "--stage-read-mib": "",
        "--cpu-share": "",
        flags.PHASE_SWAP: "",
        "--window": "8",
        "--draft": "on",
        "--mtp": "on",
        "--mtp-guesses": "auto",
        "--draft-model": "",
        "--draft-vocab": "131072",
        # The MTP pick knobs start at the engine's compiled value ("-" is that
        # value shown), so a fresh launcher emits no flag and a bare run agrees.
        "--mtp-min-p": "",
        "--mtp-top-p": "",
        "--mtp-temperature": "",
        "--mtp-max-depth": "",
        "--ngram": "on",
        "--ngram-guesses": "auto",
        "--ngram-match": "3",
        "--no-graphs": "off",
        "--batch": "0",
        "--slots": "",
        "--batch-mtp": "off",
        "--eos-ids": "",
        "--prompt-cache": "6",
        "--prompt-cache-every": "2048",
        "--conversation-cache-mib": "0",
        "--conversation-cache-slots": "4",
        "--conversation-cache-min-tokens": "1024",
        "--conversation-cache-min-free-mib": "2560",
        "--pinned-session": "",
        "--tail-skip": "0",
        "--expert-policy": "classic",
        "--expert-stage-mib": "0",
        "--expert-admit": "",
        "--expert-adapt-every": "",
        "--expert-hit-target": "",
        "--expert-half-min": "",
        "--expert-half-max": "",
        "--expert-half-step": "",
        "--expert-admit-margin": "",
        "--expert-margin": "",
        "--expert-stage-min-share": "",
        "--skip-weight": "",
        "--cache-bias": "0",
        "--attn-requant": "",
        "--loop-bf16": "off",
        "--ple-cache-mb": "",
        "--qsa-top": "",
        "--idx-kv": "q4_0",
        "--temperature": "",
        "--top-k": "",
        "--top-p": "",
        "--min-p": "",
    }
    if row is not None:
        values["--ram-experts-mib"] = str(row.ram_experts)
        values["--vram-reserve-mib"] = str(row.vram_reserve)
        values["--tail-skip"] = str(row.tail_skip)
        values["--expert-policy"] = str(row.expert_policy)
        values["--expert-stage-mib"] = (
            str(row.expert_stage_mib) if row.expert_stage_mib > 0 else ""
        )
        values["--expert-admit"] = str(row.expert_admit) if row.expert_admit else ""
        values["--expert-adapt-every"] = (
            str(row.expert_adapt_every) if row.expert_adapt_every > 0 else ""
        )
        values["--expert-hit-target"] = (
            str(row.expert_hit_target) if row.expert_hit_target > 0 else ""
        )
        values["--window"] = str(row.window)
        values["--draft"] = "on" if row.draft_on else "off"
        values["--mtp"] = "on" if row.mtp else "off"
        values["--mtp-guesses"] = str(row.mtp_guesses)
        values["--ngram"] = "on" if row.ngram else "off"
        values["--ngram-guesses"] = str(row.ngram_guesses)
        values["--ngram-match"] = str(row.ngram_match)
        values["--draft-vocab"] = "131072" if row.mtp else ""
        if row.attn_requant:
            values["--attn-requant"] = row.attn_requant
        if row.loop_bf16:
            values["--loop-bf16"] = row.loop_bf16
        if row.cache_bias:
            values["--cache-bias"] = "0"
    for field, name in _TEMPLATE_FIELDS.items():
        if field not in fields:
            continue
        value = arg_value(fields.get(field))
        if value == "":
            continue
        values[name] = value
    prefill = arg_value(fields.get("phase_prefill"))
    decode = arg_value(fields.get("phase_decode"))
    if prefill and decode:
        values[flags.PHASE_SWAP] = f"{prefill},{decode}"
    extra = str(fields.get("extra") or "").strip()
    if extra:
        tokens = extra.split()
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if not token.startswith("--"):
                index += 1
                continue
            value = ""
            if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                value = tokens[index + 1]
                index += 1
            flag_row = flags.flag(token)
            if (
                flag_row
                and not (flag_row.env or flag_row.test or flag_row.src)
                and flags.test_flag_arch(flag_row, flag_arch)
            ):
                if flag_row.kind == "switch":
                    values[token] = "on"
                elif value:
                    values[token] = value
            index += 1
    out: dict[str, str] = {}
    for flag_row in flags.all_rows():
        if flag_row.env or flag_row.test or flag_row.src:
            continue
        if not flags.test_flag_arch(flag_row, flag_arch):
            continue
        out[flag_row.name] = values.get(flag_row.name, "")
    if flag_arch == "qwen4exp":
        # The speed arms are on in the engine's compiled default.  A Qwen4
        # launcher carries them explicitly, so the row's "on" and the run
        # config's 1 cannot disagree on a fresh row.
        for env_name in (
            "HYPER_QWEN4_DOORBELL",
            "HYPER_QWEN4_SEL_ASYNC",
            "HYPER_QWEN4_CPU_POST",
            "HYPER_QWEN4_CACHE_DECAY",
            "HYPER_QWEN4_HEAD_SUBSET",
            "HYPER_QWEN4_PLE_SPLIT",
            "HYPER_QWEN4_PLE_LATENCY",
            "HYPER_QWEN4_KEEPWARM",
            "HYPER_QWEN4_CACHE_FLOOR",
            "HYPER_QWEN4_PHASE_WARM",
            "HYPER_QWEN4_KV_ASYNC",
            "HYPER_QWEN4_PREFILL_STAGE",
            "HYPER_QWEN4_PREFILL_ROOM",
            "HYPER_QWEN4_CPU_PIPE",
            "HYPER_QWEN4_RING_GUARD",
            "HYPER_QWEN4_ADAPT_WINDOW",
        ):
            out.setdefault(env_name, "on")
        out.setdefault("HYPER_QWEN4_DRAFT_MAX", "3")
    return out


# --------------------------------------------------------------------------
# Caps and MTP
# --------------------------------------------------------------------------
def apply_caps(row: dict[str, Any], mapping: dict[str, str]) -> bool:
    """Let the model file decide MTP and pictures over a family preset."""
    if not row or mapping is None:
        return False
    caps = discovery.model_caps(row)
    if not caps.known:
        return False
    changed = False
    draft_model = str(mapping.get("--draft-model", ""))
    if draft_model and not caps.draft_file:
        mapping["--draft-model"] = ""
        draft_model = ""
        changed = True
    if draft_model:
        want_draft, want_mtp = "on", "off"
    elif caps.mtp:
        # The file's block makes MTP the default, never an order.  A row the owner set to off keeps it:
        # the engine runs one row a pass then (--mtp off), which is slower on this family but is their call.
        want_draft = "off"
        want_mtp = "off" if mapping.get("--mtp") == "off" else "on"
    else:
        want_draft, want_mtp = "off", "off"
    # A family whose MTP drafter has not landed keeps its block off even when the file carries one.
    arch_row = archs.arch_row(str(row.get("arch") or flags.arch_for_row(row)))
    if arch_row is not None and not arch_row.mtp_ready:
        want_mtp = "off"
    if mapping.get("--draft") != want_draft:
        mapping["--draft"] = want_draft
        changed = True
    if mapping.get("--mtp") != want_mtp:
        mapping["--mtp"] = want_mtp
        changed = True
    row["draft"] = want_draft == "on"
    row["mtp"] = want_mtp == "on"
    if (want_mtp == "on" or draft_model) and not mapping.get("--draft-vocab", ""):
        mapping["--draft-vocab"] = "131072"
        changed = True
    if want_mtp == "off" and not draft_model and mapping.get("--draft-vocab", ""):
        mapping["--draft-vocab"] = ""
        changed = True
    if "--window" not in mapping:
        mapping["--window"] = "8"
        changed = True
    if want_mtp == "off" and not draft_model:
        if mapping.get("--batch-mtp", "") == "on":
            mapping["--batch-mtp"] = "off"
            changed = True
    if not caps.vision_arch:
        if row_on(row.get("vision")):
            row["vision"] = False
            changed = True
        if row.get("mmproj"):
            row["mmproj"] = ""
            changed = True
    elif row_on(row.get("vision")) and not caps.mmproj:
        row["vision"] = False
        changed = True
    return changed


def mtp_setting(row: dict[str, Any]) -> str:
    """One line when MTP and the rest of the decode block disagree, else ""."""
    if not row:
        return ""
    mapping = convert_args_to_map(row)
    if mapping is None:
        return ""
    caps = discovery.model_caps(row)
    mtp = mapping.get("--mtp", "")
    window = mapping.get("--window", "")
    if window:
        try:
            number = int(window)
        except ValueError:
            return "window must be 1 or more (--window)"
        if number < 1:
            return "window must be 1 or more (--window)"
    if caps.known and not caps.mtp and mtp != "off":
        return (
            "this file has no MTP block, so MTP must be off "
            f"(--mtp off): {caps.mtp_why}"
        )
    if not caps.known:
        arch = str(row.get("arch") or flags.arch_for_row(row))
        arch_row = archs.arch_row(arch)
        if arch_row and not arch_row.mtp and mtp not in ("on", "off"):
            return "the launcher must say MTP on or off (--mtp)"
    if mapping.get("--batch-mtp") == "on":
        batch = mapping.get("--batch", "")
        try:
            batch_ok = bool(batch) and int(batch) >= 1
        except ValueError:
            batch_ok = False
        if not batch_ok:
            return "batch-mtp needs --batch of 1 or more (--batch-mtp)"
        if caps.known and not caps.mtp:
            return "batch-mtp needs an MTP block in the model (--batch-mtp)"
        if mtp != "on" and not mapping.get("--draft-model", ""):
            return "batch-mtp needs a draft block (--batch-mtp)"
    draft_model = mapping.get("--draft-model", "")
    if draft_model:
        if not caps.draft_file:
            return f"{caps.draft_why} (--draft-model)"
        problem = discovery.draft_problem(row, draft_model)
        if problem:
            return f"draft file: {problem} (--draft-model)"
    vocab = mapping.get("--draft-vocab", "")
    if vocab and caps.known and not caps.mtp and not draft_model:
        return "draft-vocab needs an MTP block or a draft file (--draft-vocab)"
    if vocab and mtp != "on" and not draft_model:
        return "draft-vocab needs a draft block (--draft-vocab)"
    return ""


# --------------------------------------------------------------------------
# Initialize, repair, normalize
# --------------------------------------------------------------------------
def initialize(row: dict[str, Any]) -> bool:
    """Build a complete launcher from an old row.  Returns true when created."""
    if not row:
        return False
    existing = convert_args_to_map(row)
    if existing is not None and existing:
        return False
    arch = str(row.get("arch") or row.get("family") or "")
    if not archs.test_scan_arch(arch):
        return False
    mapping = new_model_flags(arch)
    if mapping is None:
        return False
    for name, field in ARG_FIELD_PAIRS.items():
        value = row.get(field)
        if value in (None, ""):
            continue
        mapping[name] = arg_value(value)
    for switch_name, field_name in (
        ("--draft", "draft"),
        ("--mtp", "mtp"),
        ("--ngram", "ngram"),
    ):
        if field_name in row:
            mapping[switch_name] = "on" if row_on(row.get(field_name)) else "off"
    if mapping.get("--draft") == "on" and mapping.get("--mtp") == "on":
        mapping["--mtp"] = "off"
        row["mtp"] = False
    if row.get("kv_whole") is not None:
        mapping["--kv-whole"] = "on" if row_on(row.get("kv_whole")) else "off"
    if row.get("kv_rotate") is not None:
        mapping["--kv-rotate"] = "on" if row_on(row.get("kv_rotate")) else "off"
    row["extra"] = merge_extra_to_args(row, mapping)
    apply_caps(row, mapping)
    set_model_args(row, mapping)
    return True


def repair(row: dict[str, Any]) -> bool:
    """Fill missing arch flags, drop flags this arch does not take, apply caps."""
    if not row:
        return False
    mapping = convert_args_to_map(row)
    if mapping is None:
        return False
    arch = str(row.get("arch") or flags.arch_for_row(row))
    if not arch or not archs.test_scan_arch(arch):
        return False
    base = new_model_flags(arch, {})
    if base is None:
        return False
    changed = False
    for name, value in base.items():
        if name not in mapping:
            mapping[name] = value
            changed = True
    for flag_row in flags.all_rows():
        if flag_row.test or flag_row.src:
            continue
        if flag_row.env and not flag_row.row_set:
            continue
        if flag_row.name not in mapping:
            continue
        if not flags.test_flag_arch(flag_row, arch):
            del mapping[flag_row.name]
            changed = True
    for name in ("--cpu-cores", "--cpu-threads"):
        if name in mapping:
            del mapping[name]
            changed = True
    if apply_caps(row, mapping):
        changed = True
    if "--kv-whole" in mapping:
        row["kv_whole"] = mapping["--kv-whole"] == "on"
    if "--kv-rotate" in mapping:
        row["kv_rotate"] = mapping["--kv-rotate"] == "on"
    if changed:
        set_model_args(row, mapping)
    return changed


def normalize(row: dict[str, Any]) -> bool:
    """Repair, then leave one of each conflicting pair in the map."""
    if not row:
        return False
    changed = repair(row)
    mapping = convert_args_to_map(row)
    if mapping is None:
        return changed
    if mapping.get("--slots", ""):
        if mapping.get("--batch", ""):
            mapping["--batch"] = ""
            changed = True
    if mapping.get("--skip-weight", ""):
        if mapping.get("--tail-skip", ""):
            mapping["--tail-skip"] = ""
            changed = True
    if changed:
        set_model_args(row, mapping)
    return changed


# --------------------------------------------------------------------------
# argv
# --------------------------------------------------------------------------
PARALLEL_MAX: int = 8
"""The engine's ``--parallel`` window (Qwen4 runtime/cli/args.cpp): 1 to 8 runners.

The engine counts the extra sequences (``--batch N`` is N+1 runners), while
``--parallel N`` names the runner count itself.  A launcher writes the runner
count as ``--parallel`` per owner order, never the legacy ``--batch``.
"""


def parallel_runners(row: dict[str, Any] | None) -> int:
    """The runner count a Qwen4 row asks for, clamped to the engine's 1..8 window.

    The row's ``sequences`` ladder is the runner count (1, 2, 3, 4, 6, 8); a row
    that carries none asks for the engine's own default of one.
    """
    value = (row or {}).get("sequences")
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 1
    if number > PARALLEL_MAX:
        # The same sentence serve/config.py prints for an oversize "parallel".
        print(
            f'[hyper] "parallel": {number} - the engine runs at most '
            f"{PARALLEL_MAX} requests together; it will use {PARALLEL_MAX}",
            flush=True,
        )
    return max(1, min(PARALLEL_MAX, number))


def _explicit_runner_flag(work: dict[str, str]) -> bool:
    """True when the owner set ``--batch`` or ``--slots`` themselves.

    The map's ``--batch`` default is ``"0"`` (one runner); a different value, or
    any ``--slots`` value, is the owner's own and wins over the runner count.
    """
    if str(work.get("--slots", "")).strip():
        return True
    batch = str(work.get("--batch", "")).strip()
    return bool(batch) and batch != "0"


def model_engine_args(row: dict[str, Any]) -> list[str]:
    """The engine arguments a launcher writes, in registry order."""
    if not row:
        return []
    mapping = convert_args_to_map(row)
    if not mapping:
        initialize(row)
        mapping = convert_args_to_map(row)
    if mapping is None:
        return []
    work = dict(mapping)
    prefill = row.get("phase_prefill", "")
    decode = row.get("phase_decode", "")
    if arg_value(prefill) and arg_value(decode):
        work[flags.PHASE_SWAP] = f"{arg_value(prefill)},{arg_value(decode)}"
    else:
        work.pop(flags.PHASE_SWAP, None)
    for name, field in ARG_FIELD_PAIRS.items():
        if arg_value(row.get(field)) == "" and field in row:
            work.pop(name, None)
    slots_set = bool(work.get("--slots", ""))
    skip_set = bool(work.get("--skip-weight", ""))
    stage = str(work.get("--expert-stage-mib", ""))
    stage_off = False
    if stage:
        try:
            stage_off = int(float(stage)) <= 0
        except ValueError:
            stage_off = False
    # Qwen4 names the runner count with --parallel (1..8); the legacy --batch
    # default is dropped.  An explicit --batch/--slots is the owner's own value
    # and wins, exactly as serve/config.py leaves an explicit flag alone.
    arch = str(row.get("arch") or flags.arch_for_row(row))
    emit_parallel = (
        (archs.arch_flag_name(arch) or arch) == "qwen4exp"
        and not _explicit_runner_flag(work)
    )
    runners = parallel_runners(row) if emit_parallel else 0
    if emit_parallel:
        work.pop("--batch", None)
    out: list[str] = []
    for flag_row in flags.all_rows():
        if flag_row.env or flag_row.test or flag_row.src:
            continue
        name = flag_row.name
        if name not in work:
            continue
        if slots_set and name == "--batch":
            continue
        if skip_set and name == "--tail-skip":
            continue
        if stage_off and name == "--expert-stage-mib":
            continue
        value = str(work[name])
        if flag_row.kind == "switch":
            if name in ("--draft", "--mtp", "--ngram"):
                out.extend([name, value or "off"])
            elif value == "on":
                out.append(name)
            continue
        if value:
            out.extend([name, value])
    if emit_parallel:
        out.extend(["--parallel", str(runners)])
    return out


def launcher_complete(row: dict[str, Any]) -> list[str]:
    """The registry rows this launcher still lacks."""
    missing: list[str] = []
    mapping = convert_args_to_map(row)
    arch = flags.arch_for_row(row)
    for flag_row in flags.all_rows():
        if flag_row.env or flag_row.test or flag_row.src:
            continue
        if not flags.test_flag_arch(flag_row, arch):
            continue
        if mapping is None or flag_row.name not in mapping:
            missing.append(flag_row.name)
    return missing


def remove_flag(row: dict[str, Any], name: str) -> bool:
    """Blank one flag, or set a switch off, so repair cannot refill it."""
    if not row or not name:
        return False
    mapping = convert_args_to_map(row)
    if mapping is None or name not in mapping:
        return False
    flag_row = flags.flag(name)
    if flag_row is not None and flag_row.kind == "switch":
        mapping[name] = "off"
    else:
        mapping[name] = ""
    set_model_args(row, mapping)
    return True


__all__ = [
    "ARG_FIELD_PAIRS",
    "apply_caps",
    "arg_value",
    "convert_args_to_map",
    "get_model_arg_value",
    "initialize",
    "launcher_complete",
    "merge_extra_to_args",
    "model_engine_args",
    "mtp_setting",
    "new_model_flags",
    "normalize",
    "remove_flag",
    "repair",
    "row_on",
    "set_model_arg_value",
    "set_model_args",
    "sync_args_to_fields",
    "sync_fields_to_args",
    "test_model_arg",
]
