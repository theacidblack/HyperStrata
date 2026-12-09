"""The family registry: one row per model family and the gates built on it.

Split out of :mod:`hyperlab.services.models`; the public names are re-exported
there so every page keeps importing ``models.FAMILIES`` and friends.  This
module holds no catalog, no file walk and no editor value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .gguf import GgufHeader

DRAFT_MAX_BYTES = 200 * 1024 * 1024
DRAFT_MAX_SHARE = 0.25

# The context presets this engine ships with.  131072 is the floor (owner
# order 2026-11-26): no screen may offer or write a lower value.
CONTEXT_PRESETS: tuple[tuple[int, str], ...] = (
    (131072, "128K"),
    (163840, "160K"),
    (196608, "192K"),
    (262144, "256K"),
)
CONTEXT_VALUES: tuple[int, ...] = tuple(value for value, _label in CONTEXT_PRESETS)


@dataclass(frozen=True)
class Family:
    key: str
    display: str
    archs: tuple[str, ...]
    scan_archs: tuple[str, ...]
    kv_formats: tuple[str, ...]
    vision: bool
    preserve_thinking: bool
    draft: tuple[str, ...]
    # True when the server refuses a start without the family's own chat
    # template: the bundled Qwen template never stands in for Flint or Inkling.
    native_template: bool = False
    refused: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    guess: tuple[tuple[str, str], ...] = ()


FAMILIES: tuple[Family, ...] = (
    Family(
        key="qwen36",
        display="Qwen3.6",
        archs=("qwen35moe", "clover_moe"),
        scan_archs=("qwen35moe", "clover_moe"),
        kv_formats=("q4_0", "q8_0", "fp16"),
        vision=True,
        preserve_thinking=True,
        draft=("mtp", "file"),
        defaults={
            "ctx": 131072,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 8,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": True,
            "mtp_guesses": "3",
            "ngram": True,
            "ngram_guesses": "7",
            "ngram_match": "2",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=(
            (r"(?i)tiel", "qwen36"),
            (r"(?i)qwen3\.6|qwen36|kat-coder|kat-agent", "qwen36"),
        ),
    ),
    Family(
        key="flint",
        display="Flint",
        archs=("flint",),
        scan_archs=("flint",),
        kv_formats=("q4_0", "q8_0", "fp16"),
        vision=False,
        preserve_thinking=False,
        draft=(),
        native_template=True,
        defaults={
            "ctx": 131072,
            "temp": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 1,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": False,
            "mtp_guesses": "3",
            "ngram": True,
            "ngram_guesses": "7",
            "ngram_match": "0",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)flint", "flint"),),
    ),
    Family(
        key="inkling2",
        display="Inkling 2",
        archs=("inkling2", "inkling2_loop"),
        scan_archs=("inkling2", "inkling2_loop"),
        # q4_0 only until the q8_0 and fp16 lanes land.
        kv_formats=("q4_0",),
        vision=True,
        preserve_thinking=False,
        draft=("file",),
        native_template=True,
        defaults={
            "ctx": 131072,
            "temp": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 1,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": False,
            "mtp_guesses": "3",
            "ngram": True,
            "ngram_guesses": "7",
            "ngram_match": "2",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)inkling", "inkling2"),),
    ),
    Family(
        key="qwen4",
        display="Qwen4",
        archs=("qwen4exp",),
        scan_archs=("qwen4exp",),
        kv_formats=("q4_0", "q8_0", "fp16"),
        vision=True,
        preserve_thinking=True,
        draft=("mtp",),
        native_template=False,
        defaults={
            "ctx": 131072,
            "temp": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 8,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": True,
            "mtp_guesses": "auto",
            "ngram": True,
            "ngram_guesses": "auto",
            "ngram_match": "2",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)qwen4", "qwen4"),),
    ),
)

_BY_ARCH = {arch: family for family in FAMILIES for arch in family.archs}
_BY_KEY = {family.key: family for family in FAMILIES}
NO_VISION_ARCHS = ("clover_moe",)
_SCAN_ARCHS = {arch for family in FAMILIES for arch in family.scan_archs}
_REFUSED = {arch: why for family in FAMILIES for arch, why in family.refused.items()}


def family_for_arch(arch: str) -> Family | None:
    return _BY_ARCH.get((arch or "").strip())


def family_for_key(key: str) -> Family | None:
    return _BY_KEY.get((key or "").strip())


def family_display(key: str) -> str:
    family = family_for_key(key) or family_for_arch(key)
    return family.display if family else (key or "")


def family_for_name(name: str) -> str:
    for family in FAMILIES:
        for pattern, key in family.guess:
            if re.search(pattern, name or ""):
                return key
    return ""


def serve_problem(header: GgufHeader, family: Family | None) -> str:
    """Why the lab cannot serve this file yet, in one sentence; '' when it can.

    A launcher that would fail on its first start is not a launcher: the
    tokenizer pack needs the file's own vocabulary, and Flint and Inkling 2
    need their own chat template.  The check reads the header only.
    """
    if family is None:
        return ""
    if (header.quant_name or "").upper().startswith("IQ"):
        return "this stack ships no IQ quants; add a Q4, Q5, Q6 or Q8 file"
    if header.vocab <= 0:
        return (
            "the file carries no tokenizer vocabulary, so the lab cannot build "
            "its tokenizer pack"
        )
    if family.native_template and not header.chat_template:
        return (
            f"the file has no chat template, and the {family.display} family "
            "needs its own; use a file that carries tokenizer.chat_template"
        )
    return ""


__all__ = [
    "CONTEXT_PRESETS",
    "CONTEXT_VALUES",
    "DRAFT_MAX_BYTES",
    "DRAFT_MAX_SHARE",
    "FAMILIES",
    "Family",
    "NO_VISION_ARCHS",
    "family_display",
    "family_for_arch",
    "family_for_key",
    "family_for_name",
    "serve_problem",
]
