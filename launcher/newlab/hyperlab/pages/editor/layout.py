"""The editor's two categories: essentials on the left, advanced flags on the right.

This module owns presentation only.  The field list is still
:data:`hyperlab.services.models.EDITOR_FIELDS` and the flag list is still the
one engine registry in :mod:`hyperlab.services.flags`; nothing here invents a
flag or a family.  It answers three questions for the two panels:

* which fields are essential, in which order, and which the family cannot take;
* which registry flags are left over, and which group each one belongs to;
* what one plain sentence says when a control is unavailable.

The split is data, so a test can assert the arch matrix without rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hyperlab import platform
from hyperlab.services import flags as flag_service
from hyperlab.services import models as service

# --- left: essential controls ---------------------------------------------
LEFT_GROUP_ORDER: tuple[str, ...] = (
    "MODEL",
    "CONTEXT",
    "DRAFTER",
    "SAMPLING",
    "ENGINE",
    "SERVER",
)

LEFT_FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "MODEL": ("name", "gguf", "family", "vision", "mmproj"),
    "CONTEXT": ("ctx", "kv", "preserve_thinking"),
    "DRAFTER": ("draft", "draft_model", "lookup", "draft_vocab", "batch_mtp"),
    "SAMPLING": ("temp", "top_p", "top_k", "min_p"),
    "ENGINE": ("batch", "window", "tail_skip"),
    "SERVER": ("port",),
}

#: Registry flags the left pane already carries as its own control.
LEFT_FLAGS: frozenset[str] = frozenset(
    {
        "--max-context",
        "--kv",
        "--prompt-batch",
        "--window",
        "--lookup",
        "--tail-skip",
        "--temperature",
        "--top-p",
        "--top-k",
        "--min-p",
        "--no-draft",
        "--draft-model",
        "--draft-vocab",
        "--batch-mtp",
    }
)

# --- right: advanced flags, in meaningful groups --------------------------
RIGHT_GROUP_ORDER: tuple[str, ...] = (
    "MEMORY",
    "CPU",
    "CONVERSATION",
    "STAGING",
    "ROUTING",
    "DIAGNOSTICS",
)

RIGHT_GROUP_TITLES: dict[str, str] = {
    "MEMORY": "MEMORY / CACHE",
    "CPU": "CPU / THREADS",
    "CONVERSATION": "CONVERSATION CACHE",
    "STAGING": "STAGING",
    "ROUTING": "EXPERT ROUTING",
    "DIAGNOSTICS": "DIAGNOSTICS",
}

#: One group for every registry flag the left pane does not carry.
FLAG_GROUP: dict[str, str] = {
    "--kv-whole": "MEMORY",
    "--kv-rotate": "MEMORY",
    "--ram-experts-mib": "MEMORY",
    "--vram-reserve-mib": "MEMORY",
    "--vram-pool": "MEMORY",
    "--attn-requant": "MEMORY",
    "--loop-bf16": "MEMORY",
    "--threads": "CPU",
    "--cpu-cores": "CPU",
    "--cpu-threads": "CPU",
    "--prompt-cache": "CONVERSATION",
    "--prompt-cache-every": "CONVERSATION",
    "--conversation-cache-mib": "CONVERSATION",
    "--conversation-cache-slots": "CONVERSATION",
    "--conversation-cache-min-tokens": "CONVERSATION",
    "--conversation-cache-min-free-mib": "CONVERSATION",
    "--pinned-session": "CONVERSATION",
    "--stage-mib": "STAGING",
    "--stage-ahead": "STAGING",
    "--stage-read-mib": "STAGING",
    "--phase-swap": "STAGING",
    "--cpu-share": "STAGING",
    "--expert-swaps": "ROUTING",
    "--lock-experts": "ROUTING",
    "--no-gpu-experts": "ROUTING",
    "--expert-profile": "ROUTING",
    "--layer-split": "ROUTING",
    "--any-node": "ROUTING",
    "--skip-weight": "ROUTING",
    "--cache-bias": "ROUTING",
    "--no-graphs": "DIAGNOSTICS",
    "--batch": "DIAGNOSTICS",
    "--slots": "DIAGNOSTICS",
    "--eos-ids": "DIAGNOSTICS",
}

# One label column for both panes, so a value starts at the same cell in each.
LABEL_WIDTH_MIN = 12
LABEL_WIDTH_MAX = 26
VALUE_WIDTH_MIN = 8
STATE_WIDTH = 5


def label_width(panel_width: int) -> int:
    """The shared label column width for one pane of ``panel_width`` cells."""
    width = int(panel_width or 0)
    return min(LABEL_WIDTH_MAX, max(LABEL_WIDTH_MIN, width // 3))


def value_width(panel_width: int, label: int) -> int:
    """The value column left after the label, the state cell and padding."""
    # DataTable pads every cell by one cell on each side; three columns cost six.
    return max(VALUE_WIDTH_MIN, int(panel_width or 0) - int(label) - STATE_WIDTH - 6)


# --- per-row facts ---------------------------------------------------------
def nextn_for(row: dict[str, Any]) -> int:
    header = service.header_for(str(row.get("gguf") or ""))
    if header.readable:
        return int(header.nextn or 0)
    try:
        return int(row.get("nextn") or 0)
    except (TypeError, ValueError):
        return 0


def has_mtp_block(row: dict[str, Any]) -> bool:
    return nextn_for(row) > 0


def mtp_supported(row: dict[str, Any]) -> bool:
    family = service.family_of_row(row)
    return bool(family and "mtp" in family.draft and has_mtp_block(row))


def draft_file_allowed(row: dict[str, Any]) -> bool:
    """A separate draft file is offered only when it is the remaining path."""
    family = service.family_of_row(row)
    if family is None or "file" not in family.draft:
        return False
    # Qwen3.6 carries its own block; the file path opens when MTP is off.
    if has_mtp_block(row) and service.is_on(row, "draft"):
        return False
    return True


def vision_note_for(row: dict[str, Any], lab: Any = None) -> str:
    """The one sentence for a picture control that cannot be used here."""
    return vision_state(row, lab).note


@dataclass(frozen=True)
class VisionState:
    supported: bool
    available: bool
    value: str
    note: str


def _vision_exe(lab: Any) -> Path:
    dev_root = getattr(lab, "dev_root", "") if lab is not None else ""
    return Path(str(dev_root)) / "build" / f"hyper-vision{platform.binary_suffix()}"


def vision_state(row: dict[str, Any], lab: Any = None) -> VisionState:
    """Pictures in this project: a CPU vision process, never an engine flag.

    The server starts ``build/hyper-vision`` from the run config's ``vision``
    block, so the editor must look for that file, not for ``--mmproj`` in the
    engine's help.
    """
    family = service.family_of_row(row)
    arch = str(row.get("arch") or "")
    if family is None:
        return VisionState(
            False, False, "off", "this file's family is unknown, so pictures are not offered"
        )
    if not family.vision or arch in service.NO_VISION_ARCHS:
        return VisionState(False, False, "off", f"{family.display} runs text only")
    mmproj = str(row.get("mmproj") or "")
    if not mmproj:
        return VisionState(
            True, False, "off", "no picture projector (mmproj) is paired with this file"
        )
    exe = _vision_exe(lab)
    if not exe.is_file():
        return VisionState(
            True,
            False,
            "off",
            f"pictures need hyper-vision{platform.binary_suffix()}, which is not built",
        )
    return VisionState(True, True, "on" if service.is_on(row, "vision") else "off", "")


# --- left rows -------------------------------------------------------------
def _draft_row_label(row: dict[str, Any], label: str) -> str:
    if not mtp_supported(row):
        return "draft on"
    return label


def left_rows(row: dict[str, Any], lab: Any = None) -> list[service.EditorRow]:
    """The essential rows for one model, with inapplicable families hidden."""
    by_key = {item.key: item for item in service.editor_rows(row)}
    family = service.family_of_row(row)
    vision = vision_state(row, lab)
    out: list[service.EditorRow] = []
    for group in LEFT_GROUP_ORDER:
        first = True
        for key in LEFT_FIELD_GROUPS[group]:
            item = by_key.get(key)
            if item is None:
                continue
            if key == "preserve_thinking" and not (family and family.preserve_thinking):
                continue
            if key in ("vision", "mmproj") and not vision.supported:
                continue
            if key == "draft_model" and not draft_file_allowed(row):
                continue
            if key == "draft_vocab" and not (mtp_supported(row) or draft_file_allowed(row)):
                continue
            if key == "batch_mtp" and not mtp_supported(row):
                continue
            if key == "draft" and family is not None and "mtp" not in family.draft:
                continue
            if key == "vision":
                item = replace(
                    item,
                    value=vision.value,
                    ok=vision.available,
                    reason=vision.note,
                )
            if key == "draft":
                item = replace(item, label=_draft_row_label(row, item.label))
            out.append(replace(item, group=group if first else ""))
            first = False
    return out


def left_notes(row: dict[str, Any], lab: Any = None) -> dict[str, str]:
    """One short line per capability the family or file cannot offer."""
    family = service.family_of_row(row)
    vision = vision_state(row, lab)
    notes: dict[str, str] = {}
    if not vision.supported:
        notes["MODEL"] = vision.note
    elif not vision.available and "hyper-vision" in vision.note:
        notes["MODEL"] = vision.note
    if family is not None and not family.preserve_thinking:
        notes["CONTEXT"] = "preserve thinking is Qwen3.6 only"
    if family is None:
        notes["DRAFTER"] = "this file's family is unknown, so no drafter is offered"
    elif not family.draft:
        notes["DRAFTER"] = f"no draft: {family.display} runs no drafter"
    elif "mtp" in family.draft and not has_mtp_block(row):
        notes["DRAFTER"] = "no MTP block in this file; a draft file is the only draft path"
    elif "mtp" in family.draft and service.is_on(row, "draft"):
        notes["DRAFTER"] = (
            "no separate draft file: the file's own MTP block is the drafter"
        )
    elif family.key == "inkling2":
        notes["DRAFTER"] = "no MTP: Inkling 2 drafts from a separate file"
    return notes


# --- right rows ------------------------------------------------------------
@dataclass(frozen=True)
class FlagRow:
    """One advanced flag row: its heading group, value and availability."""

    group: str
    flag: flag_service.Flag
    value: str
    ok: bool
    reason: str


def engine_missing(lab: Any, name: str) -> str:
    """The one sentence for a flag this engine file does not list."""
    engine = getattr(lab, "engine_file", "") if lab is not None else ""
    if not engine:
        return ""
    try:
        from hyperlab.services import runconfig

        options = runconfig.probe_engine_options(engine)
    except Exception:  # noqa: BLE001 - a hint never stops the editor
        return ""
    if options is None or name in options:
        return ""
    return f"{name} is not in this engine build; the lab leaves it out"


def right_rows(row: dict[str, Any], lab: Any = None) -> list[FlagRow]:
    """Every remaining flag for this arch, grouped and in registry order."""
    arch = flag_service.arch_for_row(row)
    visible = [flag for flag in flag_service.visible_flags(arch) if flag.name not in LEFT_FLAGS]
    out: list[FlagRow] = []
    for group in RIGHT_GROUP_ORDER:
        first = True
        for flag_row in visible:
            if FLAG_GROUP.get(flag_row.name, "DIAGNOSTICS") != group:
                continue
            ok, reason = flag_service.availability(row, flag_row)
            if not ok:
                reason = _short_reason(reason)
            else:
                missing = engine_missing(lab, flag_row.name)
                if missing:
                    ok, reason = False, missing
            out.append(
                FlagRow(
                    group=RIGHT_GROUP_TITLES[group] if first else "",
                    flag=flag_row,
                    value=flag_service.flag_value(row, flag_row),
                    ok=ok,
                    reason=reason,
                )
            )
            first = False
    return out


def _short_reason(text: str) -> str:
    """Collapse an engine sentence to one line: first clause, one space."""
    sentence = " ".join(str(text or "").split())
    if "; " in sentence:
        sentence = sentence.split("; ", 1)[0]
    return sentence


def right_group_names() -> tuple[str, ...]:
    return tuple(RIGHT_GROUP_TITLES[name] for name in RIGHT_GROUP_ORDER)


__all__ = [
    "FLAG_GROUP",
    "FlagRow",
    "LABEL_WIDTH_MAX",
    "LABEL_WIDTH_MIN",
    "LEFT_FIELD_GROUPS",
    "LEFT_FLAGS",
    "LEFT_GROUP_ORDER",
    "RIGHT_GROUP_ORDER",
    "RIGHT_GROUP_TITLES",
    "VisionState",
    "draft_file_allowed",
    "engine_missing",
    "has_mtp_block",
    "label_width",
    "left_notes",
    "left_rows",
    "mtp_supported",
    "nextn_for",
    "right_group_names",
    "right_rows",
    "value_width",
    "vision_note_for",
    "vision_state",
]
