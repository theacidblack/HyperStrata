"""The editor's reading order: one curated list of fields and flags.

This module owns presentation only.  The field list is still
:data:`hyperlab.services.models.EDITOR_FIELDS` and the flag list is still the
one engine registry in :mod:`hyperlab.services.flags`; nothing here invents a
flag or a family.  It answers three questions for the one list:

* which field controls belong to which group, in reading order;
* which registry flags are left over, and where each one sits;
* what one plain sentence says when a control is unavailable.

The order is data, so a test can assert the arch matrix without rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hyperlab import platform
from hyperlab.services import archs
from hyperlab.services import flags as flag_service
from hyperlab.services import models as service

# --- the reading order ----------------------------------------------------
# Basic first, arcane last.  Each group is a fixed sequence of item tokens: a
# field key for a control the editor owns, or a ``--flag`` for the rest.  The
# EXPERIMENTAL tail takes any registry flag the arch still has unplaced.
LIST_GROUP_ORDER: tuple[str, ...] = (
    "MODEL",
    "CONTEXT",
    "DRAFT",
    "MTP",
    "NGRAM",
    "SAMPLING",
    "EXPERTS",
    "ARCH",
    "SERVER",
    "ADVANCED",
    "EXPERIMENTAL",
)

#: Groups above the divider are enough to run a model.
BASIC_GROUPS: tuple[str, ...] = LIST_GROUP_ORDER[:9]

#: The divider row sits after this group and before ADVANCED.
DIVIDER_AFTER = "SERVER"

LIST_GROUP_TITLES: dict[str, str] = {name: name for name in LIST_GROUP_ORDER}

#: One short purpose line for the header of each group.
GROUP_PURPOSE: dict[str, str] = {
    "MODEL": "the launcher and its file",
    "CONTEXT": "what the model reads",
    "DRAFT": "a separate draft head file",
    "MTP": "the model's own nextn block",
    "NGRAM": "the suffix lookup drafter",
    "SAMPLING": "how a token is picked",
    "EXPERTS": "the expert cache and threads",
    "ARCH": "only this family's flags",
    "SERVER": "the port and chat cache",
    "ADVANCED": "tuning and multi-request",
    "EXPERIMENTAL": "unlocated flags",
}

GROUP_ITEMS: dict[str, tuple[str, ...]] = {
    "MODEL": ("name", "gguf", "family", "vision", "mmproj"),
    "CONTEXT": ("ctx", "kv", "kv_whole", "kv_rotate"),
    "DRAFT": ("draft", "window", "draft_model"),
    "MTP": ("mtp", "mtp_guesses", "draft_vocab"),
    "NGRAM": ("ngram", "ngram_guesses", "ngram_match"),
    "SAMPLING": ("temp", "top_p", "top_k", "min_p"),
    "EXPERTS": (
        "ram_experts",
        "swaps",
        "--expert-policy",
        "--expert-stage-mib",
        "--expert-admit",
        "threads",
        "--cpu-cores",
        "vram_reserve",
    ),
    # ARCH is the family's own row: each flag is drawn only for the arch that
    # accepts it, so Qwen shows thinking and router bias while Inkling shows
    # its attention format and its BF16 loop.  A family with no flag of its
    # own draws no ARCH group at all.  The registry flags themselves live in
    # each family's ``arch_group`` (services.archs), not in this shared list.
    "ARCH": ("preserve_thinking",),
    "SERVER": (
        "port",
        "--prompt-cache",
        "--prompt-cache-every",
        "--conversation-cache-mib",
        "--conversation-cache-slots",
        "--conversation-cache-min-tokens",
        "--conversation-cache-min-free-mib",
        "--pinned-session",
        "--eos-ids",
    ),
    "ADVANCED": (
        "--batch",
        "--slots",
        "batch",
        "stage_mib",
        "--stage-ahead",
        "stage_read_mib",
        "--phase-swap",
        "--cpu-share",
        "--lock-experts",
        "--no-gpu-experts",
        "--layer-split",
        "--any-node",
        "--vram-pool",
        "--no-graphs",
        "--skip-weight",
        "--batch-mtp",
        "tail_skip",
    ),
    # The tail exists only for a registry flag this list has not placed yet;
    # the two Inkling 2 knobs above are that arch's own row, not strays.
    "EXPERIMENTAL": (),
}

#: Field controls that stand in front of a registry flag.
FIELD_TOKENS: frozenset[str] = frozenset(
    token
    for items in GROUP_ITEMS.values()
    for token in items
    if not token.startswith("--")
)

#: Registry flags the essential field controls already carry.
LEFT_FLAGS: frozenset[str] = frozenset(
    flag_service.FIELD_FLAG_MAP[key]
    for key in FIELD_TOKENS
    if key in flag_service.FIELD_FLAG_MAP
)

#: One group for every registry flag.  The EXPERIMENTAL tail is the default so
#: a new registry flag still appears, in the last group, until it is curated.
FLAG_GROUP: dict[str, str] = {}
for _group in LIST_GROUP_ORDER:
    for _token in GROUP_ITEMS[_group]:
        if _token.startswith("--"):
            FLAG_GROUP[_token] = _group
        else:
            _flag_name = flag_service.FIELD_FLAG_MAP.get(_token, "")
            if _flag_name:
                FLAG_GROUP.setdefault(_flag_name, _group)
for _flag_row in flag_service.all_rows():
    if _flag_row.test or _flag_row.src:
        continue
    FLAG_GROUP.setdefault(_flag_row.name, "EXPERIMENTAL")
# The shared expert-cache environment rows draw with the expert knobs they steer.
for _token in ("HYPER_EXPERT_CACHE", "HYPER_HEATMAP_EVERY"):
    FLAG_GROUP[_token] = "EXPERTS"
# Every family's own flag is the ARCH group, whichever family owns it.
for _arch_row in archs.arch_table():
    for _token in _arch_row.arch_group:
        FLAG_GROUP[_token] = "ARCH"
# Qwen4's 2026-12-10 registry arms draw with the family's other arms.
for _token in (
    "HYPER_QWEN4_GR_FAST",
    "HYPER_QWEN4_PICK_SPLIT",
    "HYPER_QWEN4_SPEC_COST",
    "HYPER_QWEN4_HC_MERGE_INJECT",
    "HYPER_QWEN4_PLE_EARLY_ISSUE",
    "HYPER_QWEN4_PROMPT_EVENT_SYNC",
    "HYPER_QWEN4_GRAPH_SPLIT",
    "HYPER_QWEN4_VERIFY_DEVICE_HITS",
    "HYPER_QWEN4_QSA_MULTI",
    "HYPER_QWEN4_BRAIN_STATS",
    "HYPER_QWEN4_BRAIN_READERS",
    "HYPER_QWEN4_BRAIN_EVICT_ROOM",
    "HYPER_QWEN4_EXPERT_FETCH",
    "HYPER_QWEN4_MOE_PERSISTENT",
    "HYPER_QWEN4_DFLASH2",
    "HYPER_QWEN4_DMTP",
    "HYPER_QWEN4_MULTI_SEG_BATCH",
    "HYPER_QWEN4_PLE_CACHE_ROWS",
    "HYPER_QWEN4_AUTO_EXPERT_PROFILE",
    "HYPER_QWEN4_KV_SNAPSHOT_PACK",
    "HYPER_QWEN4_GDN_AB_UNROLL",
    "HYPER_QWEN4_LIN_PATH",
    "HYPER_QWEN4_BASINKV_GATHER",
    "HYPER_QWEN4_PREFILL_CPU_SHARE",
    "HYPER_QWEN4_PREFILL_CPU_SHARE_NT",
    "HYPER_QWEN4_ROWS_PATH",
    "HYPER_QWEN4_GPU_GROUP",
    "HYPER_QWEN4_ROWS_DOWN",
    "HYPER_QWEN4_Q81_EPILOGUE",
    "HYPER_QWEN4_CAPTURE_PROBE",
    "HYPER_QWEN4_PREFILL_CHUNK",
):
    FLAG_GROUP[_token] = "ARCH"

#: Field groups, kept for callers that read the split as data.
LEFT_FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    group: tuple(token for token in items if not token.startswith("--"))
    for group, items in GROUP_ITEMS.items()
}

# Compatibility names for the old advanced-pane split.
RIGHT_GROUP_ORDER = LIST_GROUP_ORDER
RIGHT_GROUP_TITLES = LIST_GROUP_TITLES

# One label column for the list, so a value starts at a stable cell.
LABEL_WIDTH_MIN = 12
LABEL_WIDTH_MAX = 26
VALUE_WIDTH_MIN = 8
STATE_WIDTH = 5


def label_width(panel_width: int) -> int:
    """The label column width for one pane of ``panel_width`` cells."""
    width = int(panel_width or 0)
    return min(LABEL_WIDTH_MAX, max(LABEL_WIDTH_MIN, width // 3))


def value_width(panel_width: int, label: int) -> int:
    """The value column left after the label, the state cell and padding."""
    # DataTable pads every cell by one cell on each side; three columns cost six.
    return max(VALUE_WIDTH_MIN, int(panel_width or 0) - int(label) - STATE_WIDTH - 6)


# --- plain labels ----------------------------------------------------------
# A label is what the owner reads; the real flag name is kept, whole, in the
# description.  Every label here is 20 cells or fewer, so the column never
# cuts a word in half at any window width the editor supports.
FIELD_LABELS: dict[str, str] = {
    "name": "name",
    "gguf": "model file",
    "family": "family",
    "vision": "pictures",
    "mmproj": "projector",
    "ctx": "context",
    "kv": "KV cache",
    "kv_whole": "whole KV at load",
    "kv_rotate": "rotate KV heads",
    "draft": "draft head",
    "draft_model": "draft file",
    "draft_vocab": "draft vocabulary",
    "batch_mtp": "batch MTP",
    "window": "window",
    "mtp": "MTP block",
    "mtp_guesses": "MTP guesses",
    "ngram": "n-gram drafter",
    "ngram_guesses": "n-gram guesses",
    "ngram_match": "n-gram match",
    "tail_skip": "expert window",
    "temp": "temperature",
    "top_p": "top p",
    "top_k": "top k",
    "min_p": "min p",
    "ram_experts": "RAM experts",
    "swaps": "expert swaps",
    "threads": "threads",
    "vram_reserve": "VRAM free",
    "stage_mib": "stage VRAM",
    "stage_read_mib": "read stage VRAM",
    "port": "port",
    "preserve_thinking": "keep thinking",
    "batch": "prompt batch",
}

FLAG_LABELS: dict[str, str] = {
    "--prompt-cache": "prompt checkpoints",
    "--prompt-cache-every": "checkpoint every",
    "--conversation-cache-mib": "parked RAM",
    "--conversation-cache-slots": "parked chats",
    "--conversation-cache-min-tokens": "park min tokens",
    "--conversation-cache-min-free-mib": "park min free RAM",
    "--pinned-session": "pinned session",
    "--eos-ids": "end tokens",
    "--cache-bias": "VRAM router bias",
    "--batch": "answers at once",
    "--slots": "answers alias",
    "--draft": "draft head",
    "--mtp": "MTP block",
    "--mtp-guesses": "MTP guesses",
    "--ngram": "n-gram drafter",
    "--ngram-guesses": "n-gram guesses",
    "--ngram-match": "n-gram match",
    "--draft-model": "draft file",
    "--draft-vocab": "draft vocabulary",
    "--mtp-min-p": "MTP min p",
    "--mtp-top-p": "MTP top p",
    "--mtp-temperature": "MTP temperature",
    "--mtp-max-depth": "MTP max depth",
    "--batch-mtp": "batch MTP",
    "--stage-ahead": "stage ahead",
    "--phase-swap": "phase swap",
    "--cpu-share": "CPU share",
    "--lock-experts": "lock experts",
    "--no-gpu-experts": "CPU only experts",
    "--layer-split": "layer split",
    "--any-node": "any NUMA node",
    "--vram-pool": "VRAM pool",
    "--no-graphs": "no CUDA graphs",
    "--skip-weight": "skip by weight",
    "--expert-policy": "expert policy",
    "--expert-stage-mib": "expert stage MiB",
    "--expert-admit": "expert admit",
    "HYPER_EXPERT_CACHE": "expert cache gen",
    "HYPER_HEATMAP_EVERY": "heat map every",
    "--cpu-cores": "cpu cores (Settings)",
    "--attn-requant": "attention format",
    "--loop-bf16": "loop BF16",
    "--ple-cache-mb": "PLE cache MiB",
    "--qsa-top": "QSA top blocks",
    "HYPER_QWEN4_DOORBELL": "router doorbell",
    "HYPER_QWEN4_SEL_ASYNC": "selection doorbell",
    "HYPER_QWEN4_CPU_POST": "CPU post",
    "HYPER_QWEN4_CACHE_DECAY": "cache decay",
    "HYPER_QWEN4_HEAD_SUBSET": "head subset",
    "HYPER_QWEN4_PLE_SPLIT": "PLE split",
    "HYPER_QWEN4_PLE_LATENCY": "PLE latency",
    "HYPER_QWEN4_KEEPWARM": "keep VRAM warm",
    "HYPER_QWEN4_CACHE_FLOOR": "cache floor",
    "HYPER_QWEN4_PHASE_WARM": "phase warm",
    "HYPER_QWEN4_KV_ASYNC": "KV async",
    "HYPER_QWEN4_PREFILL_STAGE": "prefill stage",
    "HYPER_QWEN4_PREFILL_ROOM": "prefill room",
    "HYPER_QWEN4_CPU_PIPE": "cpu pipe",
    "HYPER_QWEN4_RING_GUARD": "ring guard",
    "HYPER_QWEN4_ADAPT_WINDOW": "adaptive window",
    "HYPER_QWEN4_DRAFT_MAX": "draft max",
    "HYPER_AUTOTUNE_EXPERTS": "autotune experts",
    "HYPER_SCHEDULE": "transfer schedule",
    "HYPER_QWEN4_GR_FAST": "float4 routed sum",
    "HYPER_QWEN4_PICK_SPLIT": "pick max split",
    "HYPER_QWEN4_SPEC_COST": "verify width cost",
    "HYPER_QWEN4_HC_MERGE_INJECT": "HC merge inject",
    "HYPER_QWEN4_PLE_EARLY_ISSUE": "PLE early issue",
    "HYPER_QWEN4_PROMPT_EVENT_SYNC": "prompt event sync",
    "HYPER_QWEN4_GRAPH_SPLIT": "graph split",
    "HYPER_QWEN4_VERIFY_DEVICE_HITS": "device hit plan",
    "HYPER_QWEN4_QSA_MULTI": "QSA multi-CTA",
    "HYPER_QWEN4_BRAIN_STATS": "brain stats",
    "HYPER_QWEN4_BRAIN_READERS": "brain readers",
    "HYPER_QWEN4_BRAIN_EVICT_ROOM": "brain evict room",
    "HYPER_QWEN4_EXPERT_FETCH": "expert fetch",
    "HYPER_QWEN4_MOE_PERSISTENT": "MoE persistent",
    "HYPER_QWEN4_DFLASH2": "DFlash2 ask",
    "HYPER_QWEN4_DMTP": "DMTP ask",
    "HYPER_QWEN4_MULTI_SEG_BATCH": "multi-seg batch",
    "HYPER_QWEN4_PLE_CACHE_ROWS": "PLE cache rows",
    "HYPER_QWEN4_AUTO_EXPERT_PROFILE": "auto expert profile",
    "HYPER_QWEN4_KV_SNAPSHOT_PACK": "KV snapshot pack",
    "HYPER_QWEN4_GDN_AB_UNROLL": "GDN a/b unroll",
    "HYPER_QWEN4_LIN_PATH": "GEMM line path",
    "HYPER_QWEN4_BASINKV_GATHER": "fused KV gather",
    "HYPER_QWEN4_PREFILL_CPU_SHARE": "prefill CPU share",
    "HYPER_QWEN4_PREFILL_CPU_SHARE_NT": "prefill share cap",
    "HYPER_QWEN4_ROWS_PATH": "expert rows path",
    "HYPER_QWEN4_GPU_GROUP": "gpu expert grouping",
    "HYPER_QWEN4_ROWS_DOWN": "native rows down",
    "HYPER_QWEN4_Q81_EPILOGUE": "act q8_1 epilogue",
    "HYPER_QWEN4_CAPTURE_PROBE": "capture probe",
    "HYPER_QWEN4_PREFILL_CHUNK": "prefill chunk rows",
}


def field_label(key: str) -> str:
    """The short label for a field key; the key itself when it has none."""
    return FIELD_LABELS.get(key, key)


def flag_label(name: str) -> str:
    """The short label for a flag; the flag itself when it has none."""
    return FLAG_LABELS.get(name, name)


# --- plain values ----------------------------------------------------------
# Values 0, -1, -, off and auto are engine words, not answers.  Each table says
# what the word means for that one knob.
VALUE_WORDS: dict[str, dict[str, str]] = {
    "--batch": {"0": "one at a time", "-": "one at a time"},
    "--slots": {"-": "not set; --batch decides"},
    "--conversation-cache-mib": {"0": "off"},
    "--cache-bias": {"0": "off"},
    "--cpu-share": {"-": "off"},
    "--phase-swap": {"-": "off"},
    "--skip-weight": {"-": "off"},
    "--expert-stage-mib": {"0": "off"},
    "--ple-cache-mb": {"0": "engine default", "-": "engine default"},
    "--qsa-top": {"0": "engine default", "-": "engine default"},
    "--ngram-match": {"0": "off (never)"},
    "--stage-ahead": {"-": "engine default"},
    "--pinned-session": {"-": "none"},
    "--eos-ids": {"-": "the file's"},
    "--layer-split": {"auto": "auto (even split)"},
    "--draft-vocab": {"0": "all ids"},
    "--cpu-cores": {"-": "off (auto)", "off": "off (auto)"},
    "ram_experts": {"-1": "auto (the most used)", "-": "auto (the engine)"},
    "vram_reserve": {"-": "auto (the card)"},
    "threads": {"auto": "auto (every core)", "-": "auto (every core)"},
    "tail_skip": {"0": "off", "auto": "auto (leaves experts out)"},
    "min_p": {"0": "off"},
    "mmproj": {"-": "none"},
    "draft_model": {"-": "none"},
}


def value_text(raw: Any, name: str = "", key: str = "") -> str:
    """One value as the owner reads it, never a bare engine word."""
    text = "" if raw is None else str(raw)
    for lookup in (name, key):
        if not lookup:
            continue
        words = VALUE_WORDS.get(lookup)
        if words and text in words:
            return words[text]
    if text in ("", "-"):
        return "engine default"
    return text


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
    return bool(family is not None and "file" in family.draft)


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


# --- left rows: the field controls ---------------------------------------
def _draft_row_label(row: dict[str, Any], label: str) -> str:
    return label


def _field_allowed(row: dict[str, Any], key: str, family: Any, vision: VisionState) -> bool:
    if key == "preserve_thinking" and not (family and family.preserve_thinking):
        return False
    if key in ("vision", "mmproj") and not vision.supported:
        return False
    if key == "draft_model" and not draft_file_allowed(row):
        return False
    if key == "draft_vocab" and not (mtp_supported(row) or draft_file_allowed(row)):
        return False
    if key == "batch_mtp" and not mtp_supported(row):
        return False
    return True


def left_rows(row: dict[str, Any], lab: Any = None) -> list[service.EditorRow]:
    """The essential field controls for one model, in reading order."""
    by_key = {item.key: item for item in service.editor_rows(row)}
    family = service.family_of_row(row)
    vision = vision_state(row, lab)
    out: list[service.EditorRow] = []
    for group in LIST_GROUP_ORDER:
        first = True
        for token in GROUP_ITEMS[group]:
            if token.startswith("--"):
                continue
            item = by_key.get(token)
            if item is None or not _field_allowed(row, token, family, vision):
                continue
            if token == "vision":
                item = replace(
                    item,
                    value=vision.value,
                    ok=vision.available,
                    reason=vision.note,
                )
            if token == "draft":
                item = replace(item, label=_draft_row_label(row, item.label))
            out.append(replace(item, group=group if first else ""))
            first = False
    return out


def family_flag_tokens(row: dict[str, Any]) -> tuple[str, ...]:
    """The ARCH tokens this row's family really has.

    A family flag is drawn only for the arch that owns it: Qwen keeps thinking
    text, router bias and its SSM sign; Inkling 2 has its attention format and
    BF16 loop; Qwen4 has its PLE switch and QSA mode; Flint has none.  The one
    source is the family's own ``arch_group``, so the group and its note agree.
    """
    family = service.family_of_row(row)
    arch = flag_service.arch_for_row(row)
    out: list[str] = []
    if family is not None and family.preserve_thinking:
        out.append("preserve_thinking")
    for token in archs.family_flags(arch):
        flag_row = flag_service.flag(token)
        if flag_row is not None and flag_service.test_flag_arch(flag_row, arch):
            out.append(token)
    return tuple(out)


def group_title(group: str, row: dict[str, Any] | None) -> str:
    """The heading one group draws.  ARCH is headed with the family's name."""
    if group == "ARCH":
        family = service.family_of_row(row) if row else None
        return family.display if family is not None else LIST_GROUP_TITLES["ARCH"]
    return LIST_GROUP_TITLES.get(group, group)


def left_notes(row: dict[str, Any], lab: Any = None) -> dict[str, str]:
    """One short line per capability the family or file cannot offer."""
    family = service.family_of_row(row)
    vision = vision_state(row, lab)
    notes: dict[str, str] = {}
    if not vision.supported:
        notes["MODEL"] = vision.note
    elif not vision.available and "hyper-vision" in vision.note:
        notes["MODEL"] = vision.note
    if family is None:
        notes["DRAFT"] = "family unknown; no drafter is offered"
    elif "file" not in family.draft:
        notes["DRAFT"] = f"no draft head: {family.display} has none"
    elif not str(row.get("draft_model") or ""):
        notes["DRAFT"] = "no draft file chosen; the draft head stays off"
    if family is not None:
        if "mtp" not in family.draft:
            notes["MTP"] = f"no MTP block: {family.display} has none"
        elif not has_mtp_block(row):
            notes["MTP"] = "no MTP block in this file"
    arch_row = archs.arch_row(flag_service.arch_for_row(row))
    if arch_row is not None and not arch_row.mtp_ready:
        notes["MTP"] = (
            f"the {arch_row.name} MTP drafter is not shippable yet; the lab keeps it off"
        )
    return notes


# --- right rows: the registry flags --------------------------------------
@dataclass(frozen=True)
class FlagRow:
    """One flag row: its heading group, value and availability."""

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


def flag_group(name: str, ok: bool = True) -> str:
    """The group one flag belongs to; the contract is fixed by family."""
    return FLAG_GROUP.get(name, "EXPERIMENTAL")


def _flag_order() -> dict[str, int]:
    order: dict[str, int] = {}
    index = 0
    for group in LIST_GROUP_ORDER:
        for token in GROUP_ITEMS[group]:
            if not token.startswith("--"):
                continue
            if token not in order:
                order[token] = index
            index += 1
    return order


FLAG_ORDER: dict[str, int] = _flag_order()


def _flag_changes_nothing(row: dict[str, Any], flag_row: flag_service.Flag) -> bool:
    """A flag the file's own drafter already owns changes nothing.

    ``--draft-model`` is the separate-file path.  When a Qwen file carries
    its own MTP block and that block is on, the file is the drafter and the
    flag is dead.  Flint and Inkling keep the row, with the registry reason.
    """
    if flag_row.name != "--draft-model":
        return False
    family = service.family_of_row(row)
    if family is None or "file" not in family.draft:
        return False
    return has_mtp_block(row) and service.is_on(row, "draft")


def cpu_pin(lab: Any, row: dict[str, Any] | None = None) -> tuple[str, str]:
    """The CPU pin this launcher runs with, and its provenance.

    The pin is a global choice in Settings, not a launcher field.  A launcher
    on ``auto`` sends no flag, and a custom launcher resolves Settings' mask at
    write time; the row is passed through so the editor shows the same answer
    the run config will.  The editor shows it read only, so the flag is visible
    and the place that owns it is named.
    """
    try:
        from hyperlab.services import runconfig

        pin, threads_mode = runconfig._pin(lab, row)
    except Exception:  # noqa: BLE001 - a missing lab keeps the row honest
        return "off (auto)", "set in Settings on the CPU row; it applies to every launcher"
    if not pin:
        return (
            "off (auto)",
            "no CPU pin is set; change it in Settings on the CPU row",
        )
    flag = "--cpu-threads" if threads_mode else "--cpu-cores"
    spec = ",".join(str(item) for item in pin)
    return (
        spec,
        f"set in Settings on the CPU row; every run writes {flag} {spec}",
    )


def right_rows(row: dict[str, Any], lab: Any = None) -> list[FlagRow]:
    """Every registry flag for this arch, in reading order.

    A flag whose field control is also drawn stays here; the list merges the
    two sources and draws the field once.  A flag the engine refuses moves to
    ADVANCED with the registry's own reason, so it is never silently hidden.
    A flag that cannot change anything is not drawn at all.
    """
    arch = flag_service.arch_for_row(row)
    visible = list(flag_service.visible_flags(arch))
    family_tokens = archs.family_flags(arch)
    entries: list[tuple[str, int, FlagRow]] = []
    for index, flag_row in enumerate(visible):
        if _flag_changes_nothing(row, flag_row):
            continue
        ok, reason = flag_service.availability(row, flag_row)
        if not ok:
            reason = _short_reason(reason)
        else:
            missing = "" if flag_row.env else engine_missing(lab, flag_row.name)
            if missing:
                ok, reason = False, missing
        if flag_row.name in family_tokens:
            group = "ARCH"
            order = family_tokens.index(flag_row.name)
        else:
            group = flag_group(flag_row.name, ok)
            order = FLAG_ORDER.get(flag_row.name, 1000 + index)
        entries.append(
            (
                group,
                order,
                FlagRow(
                    group="",
                    flag=flag_row,
                    value=flag_service.flag_value(row, flag_row),
                    ok=ok,
                    reason=reason,
                ),
            )
        )
    cores = flag_service.flag("--cpu-cores")
    if cores is not None and flag_service.test_flag_arch(cores, arch or ""):
        value, reason = cpu_pin(lab, row)
        entries.append(
            (
                flag_group(cores.name, False),
                FLAG_ORDER.get(cores.name, 1000 + len(visible)),
                FlagRow(group="", flag=cores, value=value, ok=False, reason=reason),
            )
        )
    entries.sort(key=lambda entry: (LIST_GROUP_ORDER.index(entry[0]), entry[1]))
    out: list[FlagRow] = []
    first_of_group = ""
    for group, _order, entry in entries:
        label = LIST_GROUP_TITLES[group] if group != first_of_group else ""
        first_of_group = group
        out.append(replace(entry, group=label))
    return out


def _short_reason(text: str) -> str:
    """Collapse an engine sentence to one line: first clause, one space."""
    sentence = " ".join(str(text or "").split())
    if "; " in sentence:
        sentence = sentence.split("; ", 1)[0]
    return sentence


def right_group_names() -> tuple[str, ...]:
    return tuple(LIST_GROUP_TITLES[name] for name in LIST_GROUP_ORDER)


__all__ = [
    "BASIC_GROUPS",
    "DIVIDER_AFTER",
    "FIELD_LABELS",
    "FLAG_GROUP",
    "FLAG_LABELS",
    "FLAG_ORDER",
    "FlagRow",
    "GROUP_ITEMS",
    "GROUP_PURPOSE",
    "LABEL_WIDTH_MAX",
    "LABEL_WIDTH_MIN",
    "LEFT_FIELD_GROUPS",
    "LEFT_FLAGS",
    "LIST_GROUP_ORDER",
    "LIST_GROUP_TITLES",
    "RIGHT_GROUP_ORDER",
    "RIGHT_GROUP_TITLES",
    "VALUE_WORDS",
    "VisionState",
    "cpu_pin",
    "draft_file_allowed",
    "engine_missing",
    "family_flag_tokens",
    "field_label",
    "flag_group",
    "flag_label",
    "group_title",
    "has_mtp_block",
    "label_width",
    "left_notes",
    "left_rows",
    "mtp_supported",
    "nextn_for",
    "right_group_names",
    "right_rows",
    "value_text",
    "value_width",
    "vision_note_for",
    "vision_state",
]
