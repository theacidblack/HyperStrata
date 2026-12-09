"""Editor fields: the row model, the field table and one setter.

Split out of :mod:`hyperlab.services.models`; the public names are re-exported
there so every page keeps importing ``models.EDITOR_FIELDS`` and friends.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gguf import read_header

CTX_MIN = 131072
CTX_MAX = 262144


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    group: str
    kind: str = "text"
    step: float = 0
    minimum: float | None = None
    maximum: float | None = None


EDITOR_FIELDS: tuple[Field, ...] = (
    Field("name", "name", "MODEL"),
    Field("gguf", "GGUF file", "MODEL", "path"),
    Field("family", "family", "", "choice"),
    Field("vision", "pictures", "", "switch"),
    Field("mmproj", "mmproj file", "", "path"),
    Field("ctx", "context", "CONTEXT", "int", 4096, CTX_MIN, CTX_MAX),
    Field("threads", "threads", "", "int", 1, 1, 64),
    Field("batch", "prefill batch (tokens)", "", "int", 128, 128, 4096),
    Field("window", "window", "", "int", 1, 1, 4096),
    Field("tail_skip", "tail skip", "", "int", 1, 0, 64),
    Field("swaps", "decode expert swaps", "", "int", 8, 0, 1024),
    Field("stage_read_mib", "prefill stage MiB", "", "int", 128, 0, 65536),
    Field("stage_mib", "decode stage MiB", "", "int", 32, 0, 65536),
    Field("phase_prefill", "swap: prefill free MiB", "", "int", 128, 0, 65536),
    Field("phase_decode", "swap: decode free MiB", "", "int", 128, 0, 65536),
    Field("kv", "KV cache", "", "choice"),
    Field("kv_whole", "KV whole", "", "switch"),
    Field("kv_rotate", "KV rotate", "", "switch"),
    Field("draft", "draft block", "", "switch"),
    Field("mtp", "MTP block", "MTP", "switch"),
    Field("mtp_guesses", "MTP guesses", "", "int", 1, 0, 7),
    Field("ngram", "n-gram drafter", "", "switch"),
    Field("ngram_guesses", "n-gram guesses", "", "int", 1, 0, 7),
    Field("ngram_match", "n-gram match", "", "int", 1, 0, 8),
    Field("draft_vocab", "draft vocab", "", "int", 4096, 0, 262144),
    Field("draft_model", "draft file", "DRAFT HEAD", "path"),
    Field("batch_mtp", "batch MTP", "", "switch"),
    Field("temp", "temperature", "SAMPLING", "float", 0.05, 0, 2),
    Field("top_p", "top_p", "", "float", 0.05, 0, 1),
    Field("top_k", "top_k", "", "int", 1, 0, 1000),
    Field("min_p", "min_p", "", "float", 0.01, 0, 1),
    Field("presence", "presence", "", "float", 0.1, -2, 2),
    Field("preserve_thinking", "preserve thinking", "", "switch"),
    Field("ram_experts", "RAM experts (auto)", "", "text"),
    Field("vram_reserve", "VRAM reserve MiB", "", "text"),
    Field("port", "port", "", "int", 1, 1024, 65535),
)

FIELD_HELP = {
    "name": "the launcher's name in both lists; save renames it",
    "gguf": "the model file this launcher runs",
    "family": "sets the preset, the KV list and the draft policy",
    "vision": "on adds the picture encoder; needs an mmproj file",
    "mmproj": "the picture encoder file; needed when pictures are on",
    "ctx": "tokens the model can hold; 131072 is the floor, step 4096",
    "threads": "CPU threads for the expert work; auto fits the card",
    "batch": "prompt batch size; 1024 is the tested value",
    "window": "the most tokens that go through the model at once",
    "tail_skip": "experts a window ranks past N are left out",
    "swaps": "experts on their way into VRAM during an answer",
    "stage_read_mib": "VRAM a prompt read's staging buffer may grow to",
    "stage_mib": "VRAM an answer's staging buffer holds",
    "phase_prefill": "free VRAM the cache gives up during a read",
    "phase_decode": "free VRAM left when the cache fills back",
    "kv": "q4_0 is the standard; q8_0 and fp16 use more VRAM",
    "kv_whole": "load the whole KV cache at start; off grows it",
    "kv_rotate": "rotate KV heads so q4_0 keeps more of them",
    "draft": "the master switch for every drafter",
    "mtp": "the model's own MTP block as a drafter",
    "mtp_guesses": "tokens the MTP block guesses each round",
    "ngram": "the suffix or n-gram lookup drafter",
    "ngram_guesses": "tokens the n-gram drafter guesses each round",
    "ngram_match": "shortest repeat the n-gram drafter trusts; 0 is never",
    "draft_vocab": "the block guesses among the first N ids",
    "draft_model": "a separate small model that proposes tokens",
    "batch_mtp": "with a batch: each answer checks its own guess",
    "temp": "sampling temperature",
    "top_p": "nucleus cut",
    "top_k": "top-k cut",
    "min_p": "minimum probability",
    "presence": "presence penalty",
    "preserve_thinking": "keep an earlier turn's thinking in the prompt",
    "ram_experts": "expert memory kept in RAM; auto keeps the most used",
    "vram_reserve": "VRAM left free for the desktop, in MiB",
    "port": "the server port; 8080 is the lab port",
}


def _flag(row: dict[str, Any], key: str) -> bool:
    value = row.get(key)
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("on", "true", "1", "yes")


def is_on(row: dict[str, Any], key: str) -> bool:
    """Public switch reading for the pages."""
    return _flag(row, key)


def field_label(row: dict[str, Any], spec: Field) -> str:
    from . import models

    family = models.family_for_key(str(row.get("family") or "")) or models.family_for_arch(
        str(row.get("arch") or "")
    )
    if spec.key == "draft" and family and family.key == "inkling2":
        return "draft on"
    return spec.label


def field_value(row: dict[str, Any], spec: Field) -> str:
    key = spec.key
    if spec.kind == "switch":
        return "on" if _flag(row, key) else "off"
    value = row.get(key, "")
    if value in (None, ""):
        return "-"
    if spec.kind == "int":
        return str(int(float(value))) if _is_number(value) else str(value)
    if spec.kind == "float":
        return f"{float(value):g}" if _is_number(value) else str(value)
    return str(value)


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def family_of_row(row: dict[str, Any]) -> Family | None:
    from . import models

    return models.family_for_key(str(row.get("family") or "")) or models.family_for_arch(
        str(row.get("arch") or "")
    )


def field_availability(row: dict[str, Any], key: str) -> tuple[bool, str]:
    """Why one editor row is n/a for this model, else (True, "")."""
    from . import models

    family = family_of_row(row)
    header = models.header_for(str(row.get("gguf") or ""))
    nextn = header.nextn if header.readable else int(row.get("nextn") or 0)
    draft_file = str(row.get("draft_model") or "")
    arch = str(row.get("arch") or header.arch or "")
    vision_arch = bool(family and family.vision and arch not in models.NO_VISION_ARCHS)
    if key in ("vision", "mmproj") and not vision_arch:
        if family and not family.vision:
            return False, f"the {family.display} family runs text only"
        return False, "the clover_moe architecture runs text only"
    if key == "vision" and not str(row.get("mmproj") or ""):
        return False, "no picture projector (mmproj) is paired with this file"
    if key == "draft":
        if family is None:
            return False, "this file's family is unknown, so no drafter is offered"
        if "mtp" in family.draft and "file" in family.draft and nextn > 0:
            return True, ""
        if "file" not in family.draft:
            return False, f"{family.display} has no draft: it does not take a separate draft file"
        if not draft_file:
            return False, "choose a draft file first; the draft head needs one"
        return True, ""
    if key == "draft_model":
        if family is None:
            return False, "this file's family is unknown, so no drafter is offered"
        if "mtp" in family.draft and nextn > 0:
            return False, "this model has its own MTP block; no separate draft model is needed"
        if "file" not in family.draft:
            if family.key == "flint":
                return False, "the Flint family has no draft head"
            return False, "this family has no separate draft head"
        if family.key == "inkling2" and str(row.get("kv") or "q4_0") != "q4_0":
            return False, "Inkling 2 drafts only with q4_0; set the KV cache to q4_0 first"
        return True, ""
    if key == "draft_vocab":
        if family is None:
            return False, "no family is set"
        if family.key == "flint":
            return False, "the Flint family has no draft"
        if "mtp" in family.draft and nextn > 0:
            return True, ""
        if "file" in family.draft and draft_file:
            return True, ""
        return False, "no MTP block and no draft file is set"
    if key == "batch_mtp":
        if family is None:
            return False, "no family is set"
        if family.key == "inkling2":
            return False, "the Inkling 2 engine takes one answer at a time; batch MTP stays off"
        if family.key == "flint":
            return False, "the Flint family has no draft"
        if nextn <= 0:
            return False, "this file carries no MTP block; batch MTP needs the block"
        return True, ""
    if key == "preserve_thinking" and not (family and family.preserve_thinking):
        return False, "only the Qwen3.6 template has this switch"
    if key == "kv" and family and str(row.get("kv") or "q4_0") not in family.kv_formats:
        return False, f"the {family.display} engine accepts {', '.join(family.kv_formats)}"
    return True, ""


@dataclass(frozen=True)
class EditorRow:
    group: str
    key: str
    label: str
    value: str
    kind: str
    ok: bool
    reason: str
    help: str


def editor_rows(row: dict[str, Any]) -> list[EditorRow]:
    out: list[EditorRow] = []
    last_group = None
    for spec in EDITOR_FIELDS:
        group = spec.group if spec.group != last_group else ""
        last_group = spec.group or last_group
        ok, reason = field_availability(row, spec.key)
        out.append(
            EditorRow(
                group=group,
                key=spec.key,
                label=field_label(row, spec),
                value=field_value(row, spec),
                kind=spec.kind,
                ok=ok,
                reason=reason,
                help=FIELD_HELP.get(spec.key, ""),
            )
        )
    return out


def field_spec(key: str) -> Field | None:
    for spec in EDITOR_FIELDS:
        if spec.key == key:
            return spec
    return None


def set_field(row: dict[str, Any], key: str, value: Any) -> tuple[bool, str]:
    """Set one editor field.  Refuses an n/a row and a bad value."""
    from . import models

    spec = field_spec(key)
    if spec is None:
        return False, f"unknown field {key}"
    ok, reason = field_availability(row, key)
    if not ok and key not in ("kv",):
        return False, reason
    if spec.kind == "switch":
        on = str(value).strip().lower() in ("on", "true", "1", "yes")
        row[key] = on
        if on and key == "draft":
            row["mtp"] = False
        if on and key == "mtp":
            row["draft"] = False
        return True, ""
    if spec.kind in ("int", "float"):
        # A field whose value the engine also chooses for itself takes "auto" as typed.
        if key in ("threads", "mtp_guesses", "ngram_guesses") and str(value).strip().lower() == "auto":
            row[key] = "auto"
            return True, ""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False, f"{spec.label} must be a number"
        if spec.kind == "int":
            if number != int(number):
                return False, f"{spec.label} must be a whole number"
            number = int(number)
        if spec.minimum is not None and number < spec.minimum:
            return False, f"{spec.label} is at least {spec.minimum:g}"
        if spec.maximum is not None and number > spec.maximum:
            return False, f"{spec.label} is at most {spec.maximum:g}"
        row[key] = number
        return True, ""
    if key == "family":
        family = models.family_for_key(str(value))
        if family is None:
            return False, f"unknown family {value}"
        row["family"] = family.key
        if str(row.get("kv") or "q4_0") not in family.kv_formats:
            row["kv"] = family.kv_formats[0]
        return True, ""
    if key == "kv":
        family = family_of_row(row)
        if family is None:
            return False, "no family is set"
        if str(value) not in family.kv_formats:
            return False, f"the {family.display} engine accepts {', '.join(family.kv_formats)}"
        row[key] = str(value)
        return True, ""
    if key == "gguf":
        text = str(value or "").strip()
        if not text:
            row["gguf"] = ""
            row["arch"] = ""
            row["quant"] = ""
            row["nextn"] = 0
            return True, ""
        header = read_header(text)
        if not header.readable:
            return False, header.reason or "the file has no readable GGUF header"
        family = models.family_for_arch(header.arch)
        if family is None:
            return False, f"the {header.arch} architecture is not one of the four families"
        row["gguf"] = header.path
        row["arch"] = header.arch
        row["quant"] = header.quant_name
        row["nextn"] = header.nextn
        if not str(row.get("family") or ""):
            row["family"] = family.key
        elif str(row.get("family")) != family.key:
            return False, (
                f"the file is {family.display}, not {models.family_display(str(row.get('family')))}"
            )
        return True, ""
    if key == "mmproj":
        text = str(value or "").strip()
        row["mmproj"] = text
        if not text:
            row["vision"] = False
            return True, ""
        if not Path(text).is_file():
            return False, "the projector file is not there"
        return True, ""
    if key == "draft_model":
        text = str(value or "").strip()
        if not text:
            row["draft_model"] = ""
            return True, ""
        problem = models.draft_problem(row, text)
        if problem:
            return False, problem
        row["draft_model"] = text
        return True, ""
    row[key] = str(value)
    return True, ""


def adjust_field(row: dict[str, Any], key: str, delta: int) -> tuple[bool, str]:
    spec = field_spec(key)
    if spec is None or spec.kind not in ("int", "float"):
        return False, "this row does not step"
    ok, reason = field_availability(row, key)
    if not ok:
        return False, reason
    current = row.get(key)
    if key == "threads" and str(current or "").lower() == "auto":
        current = 6
    try:
        number = float(current)
    except (TypeError, ValueError):
        number = float(spec.minimum or 0)
    result = number + spec.step * delta
    if spec.kind == "int":
        result = int(round(result))
    else:
        result = round(result, 2)
    return set_field(row, key, result)


def _int_value(value: Any, default: int) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def _float_value(value: Any, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default
