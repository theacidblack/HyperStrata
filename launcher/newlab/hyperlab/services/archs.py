"""The model family table.  Pure data; no file is read here.

One row per family.  Every GGUF arch name, preset family name, display name,
KV format and per-arch policy the lab knows lives in :data:`ARCH_TABLE`, so a
fourth family is one row plus its presets.

Ported from the archived PowerShell lab (``legacy/lab/archs.ps1``).  Every
family offers the same three KV formats: q4_0 is the default, q8_0 and fp16
are opt-in per model (owner order 2026-11-26).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ARCH_KV_ACCEPTED: tuple[str, ...] = ("q4_0", "q8_0", "fp16")
"""The KV formats the engine accepts at all.  A row may offer a subset."""

SEQUENCE_CHOICES: tuple[int, ...] = (1, 2, 3, 4, 6, 8)
"""Answers written together a launcher may ask for.

One is the engine's own default and emits no flag.  A value above one becomes
``--batch (value - 1)``: the engine counts the extra sequences, not the total.
"""
SEQUENCE_DEFAULT: int = 1

KV_SLAB_CHOICES: tuple[int, ...] = (0, 128, 256, 512, 1024)
"""The VRAM KV slab one runner gets, in MiB.

256 is the engine's shipped default and writes no flag.  A larger slab holds
more KV rows in VRAM; a smaller one leaves room for the expert pool.
"""
KV_SLAB_DEFAULT: int = 0   # 0 = auto: the engine sizes the slab from free VRAM

RAM_MARGIN_CHOICES: tuple[int, ...] = (256, 512, 1024)
"""The buffer kept free beside the expert RAM pool, in MiB.

The engine sizes the pool itself (``--ram-experts-mib -2``, the lab's ``auto``)
and leaves this much RAM unused.  512 is the shipped default; 1024 is the
engine's own default and writes no flag.
"""
RAM_MARGIN_DEFAULT: int = 512
RAM_MARGIN_ENGINE_DEFAULT: int = 1024


@dataclass(frozen=True)
class ArchRow:
    """One family, in the shape the legacy table used."""

    family: str
    name: str
    archs: tuple[str, ...]
    scan_names: tuple[str, ...]
    preset_family: str
    preset_aliases: tuple[str, ...] = ()
    kv_formats: tuple[str, ...] = ARCH_KV_ACCEPTED
    cache_bias: bool = False
    mtp: bool = False
    batch: bool = True
    draft: tuple[str, ...] = ()
    vision: bool = False
    no_vision: tuple[str, ...] = ()
    preserve_thinking: bool = False
    gdn_mma: bool = False
    ram_experts: str = ""
    vram_reserve: str = ""
    tail_skip: str = "2"
    expert_policy: str = "classic"
    expert_stage_mib: int = 0
    expert_adapt_every: int = 0
    expert_hit_target: int = 0
    expert_admit: str = ""
    window: str = "1"
    draft_on: bool = True
    mtp_ready: bool = True
    ngram: bool = True
    mtp_guesses: str = "3"
    ngram_guesses: str = "7"
    ngram_match: str = "2"
    attn_requant: str = ""
    loop_bf16: str = ""
    refused: tuple[str, ...] = ()
    refused_note: str = ""
    guess: tuple[tuple[str, str], ...] = ()
    blurbs: dict[str, str] = field(default_factory=dict)
    match_words: tuple[str, ...] = ()
    flags: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: The family's own flag group, in reading order.  Only this family's
    #: launcher draws these rows; another family's launcher never sees them.
    arch_group: tuple[str, ...] = ()
    loop_from: int = 0
    loop_to: int = 0
    loop_runs: int = 0


ARCH_TABLE: tuple[ArchRow, ...] = (
    ArchRow(
        family="qwen36",
        name="Qwen3.6",
        archs=("qwen35moe", "clover_moe"),
        scan_names=("qwen35moe", "clover_moe"),
        preset_family="qwen36",
        preset_aliases=("tiel36",),
        kv_formats=("q4_0", "q8_0", "fp16"),
        cache_bias=True,
        mtp=True,
        batch=True,
        draft=("mtp", "file"),
        vision=True,
        no_vision=("clover_moe",),
        preserve_thinking=True,
        gdn_mma=True,
        ram_experts="",
        vram_reserve="",
        tail_skip="2",
        expert_policy="classic",
        expert_stage_mib=0,
        window="8",
        draft_on=False,
        ngram=True,
        mtp_guesses="3",
        ngram_guesses="7",
        ngram_match="2",
        attn_requant="",
        loop_bf16="",
        guess=(
            (r"(?i)tiel", "tiel36"),
            (r"(?i)qwen3\.6|qwen36|kat-coder|kat-agent", "qwen36"),
        ),
        blurbs={
            "qwen36": ": Qwen 3.6 35B A3B, native MTP draft, vision when an mmproj is paired",
            "tiel36": ": Cyber-Tiel coder distill of Qwen 3.6, native MTP draft",
        },
        match_words=("qwen", "tiel", "kat"),
        flags={
            "--cache-bias": ("qwen35moe",),
            "--layer-split": ("qwen35moe", "clover_moe"),
            "HYPER_SSM_A_SIGN": ("qwen35moe",),
        },
        arch_group=("--cache-bias", "HYPER_SSM_A_SIGN"),
    ),
    ArchRow(
        family="flint",
        name="Flint",
        archs=("flint",),
        scan_names=("flint",),
        preset_family="flint",
        kv_formats=("q4_0", "q8_0", "fp16"),
        cache_bias=False,
        mtp=False,
        batch=True,
        draft=(),
        vision=False,
        no_vision=(),
        preserve_thinking=False,
        gdn_mma=False,
        ram_experts="",
        vram_reserve="",
        tail_skip="2",
        expert_policy="classic",
        expert_stage_mib=0,
        window="1",
        draft_on=False,
        ngram=True,
        mtp_guesses="3",
        ngram_guesses="7",
        ngram_match="0",
        attn_requant="",
        loop_bf16="",
        guess=((r"(?i)flint", "flint"),),
        blurbs={
            "flint": ": Flint 40B A2.5B MoE, text only, no draft block, temp 0.6",
        },
        match_words=("flint",),
        flags={
            "--layer-split": ("flint",),
        },
        # Flint has no engine flag of its own: its group stays empty.
        arch_group=(),
    ),
    ArchRow(
        family="inkling2",
        name="Inkling 2",
        archs=("inkling2", "inkling2_loop"),
        scan_names=("inkling2", "inkling2_loop"),
        preset_family="inkling2",
        kv_formats=("q4_0", "q8_0", "fp16"),
        cache_bias=False,
        mtp=False,
        batch=False,
        draft=("file",),
        vision=True,
        no_vision=(),
        preserve_thinking=False,
        gdn_mma=False,
        ram_experts="",
        vram_reserve="1536",
        tail_skip="2",
        expert_policy="classic",
        expert_stage_mib=0,
        window="1",
        draft_on=False,
        ngram=True,
        mtp_guesses="3",
        ngram_guesses="7",
        ngram_match="2",
        attn_requant="q5_0",
        loop_bf16="on",
        loop_from=6,
        loop_to=18,
        loop_runs=3,
        guess=((r"(?i)inkling", "inkling2"),),
        blurbs={
            "inkling2": (
                ": Inkling 2 Mini, loop layout, KV q4_0, q8_0 or fp16 "
                "(q8_0 and fp16 are opt-in)"
            )
        },
        match_words=("inkling",),
        flags={
            "--attn-requant": ("inkling2",),
            "--loop-bf16": ("inkling2",),
        },
        # The loop layout is the file's own (24 layers in 48 slots), so the two
        # knobs it owns are the attention matrix format and the BF16 controllers.
        arch_group=("--attn-requant", "--loop-bf16"),
    ),
    ArchRow(
        family="qwen4",
        name="Qwen4",
        archs=("qwen4exp",),
        scan_names=("qwen4exp",),
        preset_family="qwen4",
        kv_formats=("q4_0", "q8_0", "fp16"),
        cache_bias=False,
        mtp=True,
        batch=True,
        draft=("mtp",),
        vision=True,
        preserve_thinking=True,
        gdn_mma=True,
        # The expert RAM pool is not capped: empty means auto, so the engine sizes it
        # from free RAM minus the ram_margin buffer (RAM_MARGIN_CHOICES).  Owner order
        # 2026-12-09 keeps the conductor, which only needs a pool above zero.
        ram_experts="",
        tail_skip="2",
        # Adaptive, per docs/ENGINE.md and RAW/plan/expert-cache-2026-12-03/PASS2.md.  The 2026-12-04 lab
        # commit that added this row silently reverted the whole table to classic; Qwen4 must not inherit that.
        expert_policy="adaptive",
        # The expected-value admission: v1 compares one CPU miss with one copy and freezes the set as soon as
        # the measured serve is cheaper than the copy.  v2 amortizes the copy over the expert's measured uses,
        # so the resident set keeps following the workflow.  Scale-free: a 3090 with every expert resident
        # asks for no swap at all, and a 6 GB card keeps the hottest set it can hold.
        expert_admit="v2",
        # 128 MiB of probation slots for experts the partner table predicts.  Measured 2026-12-05 at an
        # 11,430-token prompt: the hit rate rose from 46-48% to 52-60%, the CPU served about 1,000 fewer
        # experts a request, and thrash stayed at 0-1.5 with a 1.00 damper.  The budget is the hysteresis:
        # 512 MiB measured 99.8% prediction accuracy but churned 835 copies and thrashed 52 times.
        expert_stage_mib=128,
        # Re-rate four times as often as the shipped cadence (64 against 256) and steer toward the owner's
        # band.  Measured 2026-12-05: 70 settled near 55-60% on an 11,430-token prompt; the 2026-12-09 run
        # measured 57.9% and 44.5% on the two requests.  Owner order: above 80% is winning, 80-90 is the
        # standard, below 80 is failure, so the preset steers to the middle of the band.  The A/B control is
        # --expert-hit-target 70 on the same prompt.
        expert_adapt_every=64,
        expert_hit_target=85,
        # The step is row-independent (1 row 130 ms, 3 rows 113, 8 rows 108), so the window is the
        # decode lever: eight rows fed by the repeat lookup and two MTP guesses, the Qwen3.6 canon.
        # A wide window costs about what a narrow one costs and returns more tokens a pass.
        window="8",
        ngram=True,
        ngram_guesses="auto",
        ngram_match="2",
        draft_on=False,
        mtp_ready=True,
        mtp_guesses="auto",
        guess=((r"(?i)qwen4", "qwen4"),),
        blurbs={
            "qwen4": (
                ": Qwen4 35B A3B, hybrid GDN/attention; "
                "its own MTP block picks one to seven guesses a pass"
            ),
        },
        match_words=("qwen4",),
        flags={
            "HYPER_QWEN4_PLE": ("qwen4exp",),
            "HYPER_QWEN4_QSA": ("qwen4exp",),
            "--ple-cache-mb": ("qwen4exp",),
            "--qsa-top": ("qwen4exp",),
            "--idx-kv": ("qwen4exp",),
            "--mtp-min-p": ("qwen4exp",),
            "--mtp-top-p": ("qwen4exp",),
            "--mtp-temperature": ("qwen4exp",),
            "--mtp-max-depth": ("qwen4exp",),
            "HYPER_QWEN4_DOORBELL": ("qwen4exp",),
            "HYPER_QWEN4_SEL_ASYNC": ("qwen4exp",),
            "HYPER_QWEN4_CPU_POST": ("qwen4exp",),
            "HYPER_QWEN4_CACHE_DECAY": ("qwen4exp",),
            "HYPER_QWEN4_HEAD_SUBSET": ("qwen4exp",),
            "HYPER_QWEN4_PLE_SPLIT": ("qwen4exp",),
            "HYPER_QWEN4_PLE_LATENCY": ("qwen4exp",),
            "HYPER_PLE_RAM": ("qwen4exp",),
            "HYPER_QWEN4_KEEPWARM": ("qwen4exp",),
            "HYPER_QWEN4_CACHE_FLOOR": ("qwen4exp",),
            "HYPER_QWEN4_PHASE_WARM": ("qwen4exp",),
            "HYPER_QWEN4_KV_ASYNC": ("qwen4exp",),
            "HYPER_QWEN4_PREFILL_STAGE": ("qwen4exp",),
            "HYPER_QWEN4_PREFILL_ROOM": ("qwen4exp",),
            "HYPER_QWEN4_CPU_PIPE": ("qwen4exp",),
            "HYPER_QWEN4_RING_GUARD": ("qwen4exp",),
            "HYPER_QWEN4_MIXED_ROUTE": ("qwen4exp",),
            "HYPER_QWEN4_DEVICE_ROUTE": ("qwen4exp",),
            "HYPER_QWEN4_MISS_PROMOTE": ("qwen4exp",),
            "HYPER_QWEN4_STEP_DRAIN": ("qwen4exp",),
            "HYPER_QWEN4_ATTN_FAST": ("qwen4exp",),
            "HYPER_QWEN4_HOST_PATH": ("qwen4exp",),
            "HYPER_QWEN4_CPU_DOWN": ("qwen4exp",),
            "HYPER_QWEN4_ADAPT_WINDOW": ("qwen4exp",),
            "HYPER_QWEN4_DRAFT_MAX": ("qwen4exp",),
            "--expert-adapt-every": ("qwen4exp",),
            "--expert-hit-target": ("qwen4exp",),
            "--expert-half-min": ("qwen4exp",),
            "--expert-half-max": ("qwen4exp",),
            "--expert-half-step": ("qwen4exp",),
            "--expert-admit-margin": ("qwen4exp",),
            "--expert-margin": ("qwen4exp",),
            "--expert-stage-min-share": ("qwen4exp",),
        },
        arch_group=(
            "HYPER_QWEN4_PLE",
            "HYPER_QWEN4_QSA",
            "--ple-cache-mb",
            "--qsa-top",
            "--idx-kv",
            "--mtp-min-p",
            "--mtp-top-p",
            "--mtp-temperature",
            "--mtp-max-depth",
            "--expert-adapt-every",
            "--expert-hit-target",
            "--expert-half-min",
            "--expert-half-max",
            "--expert-half-step",
            "--expert-admit-margin",
            "--expert-margin",
            "--expert-stage-min-share",
            "HYPER_QWEN4_DOORBELL",
            "HYPER_QWEN4_SEL_ASYNC",
            "HYPER_QWEN4_CPU_POST",
            "HYPER_QWEN4_CACHE_DECAY",
            "HYPER_QWEN4_HEAD_SUBSET",
            "HYPER_QWEN4_PLE_SPLIT",
            "HYPER_QWEN4_PLE_LATENCY",
            "HYPER_PLE_RAM",
            "HYPER_QWEN4_KEEPWARM",
            "HYPER_QWEN4_CACHE_FLOOR",
            "HYPER_QWEN4_PHASE_WARM",
            "HYPER_QWEN4_KV_ASYNC",
            "HYPER_QWEN4_PREFILL_STAGE",
            "HYPER_QWEN4_PREFILL_ROOM",
            "HYPER_QWEN4_CPU_PIPE",
            "HYPER_QWEN4_RING_GUARD",
            "HYPER_QWEN4_MIXED_ROUTE",
            "HYPER_QWEN4_DEVICE_ROUTE",
            "HYPER_QWEN4_MISS_PROMOTE",
            "HYPER_QWEN4_STEP_DRAIN",
            "HYPER_QWEN4_ATTN_FAST",
            "HYPER_QWEN4_HOST_PATH",
            "HYPER_QWEN4_CPU_DOWN",
            "HYPER_QWEN4_ADAPT_WINDOW",
            "HYPER_QWEN4_DRAFT_MAX",
        ),
    ),
)

FAMILY_NAMES: tuple[str, ...] = tuple(row.family for row in ARCH_TABLE)

# A lane is PROVEN only where a run was recorded.  dev/AGENTS.md: the build and
# a run are proven on this rig for 86, on Windows x64 and Linux x64.  The page
# reads this set instead of hardcoding one lane, so a new proven lane is one row
# here and nowhere else.
PROVEN_LANES: tuple[str, ...] = ("86",)


def arch_table() -> tuple[ArchRow, ...]:
    """Every row, in table order."""
    return ARCH_TABLE


def arch_row(key: str) -> ArchRow | None:
    """One row for any name: family, GGUF arch, preset family or alias."""
    if not key:
        return None
    probe = str(key).strip()
    for row in ARCH_TABLE:
        if probe == row.family or probe == row.preset_family:
            return row
        if probe in row.archs or probe in row.preset_aliases:
            return row
    return None


def family_for_arch(arch: str) -> str:
    """The canonical family for a GGUF arch name, or "" when unknown."""
    if not arch:
        return ""
    for row in ARCH_TABLE:
        if arch in row.archs:
            return row.family
    return ""


def family_names() -> tuple[str, ...]:
    """Every preset family name and alias, in table order."""
    out: list[str] = []
    for row in ARCH_TABLE:
        out.append(row.preset_family)
        out.extend(row.preset_aliases)
    return tuple(out)


def display_name(key: str) -> str:
    """The display name for a family, arch, preset family or alias."""
    row = arch_row(key)
    return row.name if row else ""


def is_known_arch(arch: str) -> bool:
    return bool(arch) and any(arch in row.archs for row in ARCH_TABLE)


def scan_names() -> tuple[str, ...]:
    """Every arch string a model scan may create, in table order."""
    out: list[str] = []
    for row in ARCH_TABLE:
        out.extend(row.scan_names)
    return tuple(out)


def test_scan_arch(arch: str) -> bool:
    return bool(arch) and arch in scan_names()


def arch_flag_name(key: str) -> str:
    """The engine arch a flag row is matched against, or ""."""
    row = arch_row(key)
    return row.archs[0] if row else ""


def kv_formats(key: str) -> tuple[str, ...]:
    """The KV formats a family offers, q4_0 first; q4_0 when unknown."""
    row = arch_row(key)
    return row.kv_formats if row else ("q4_0",)


def test_vision(arch: str) -> bool:
    """True when this arch takes a picture projector."""
    row = arch_row(arch)
    if row is None:
        return False
    if arch in row.no_vision:
        return False
    return row.vision


def draft_kinds(arch: str) -> tuple[str, ...]:
    """The draft kinds a family runs: "mtp", "file", both, or none."""
    row = arch_row(arch)
    return row.draft if row else ()


def test_draft_file(arch: str) -> bool:
    return "file" in draft_kinds(arch)


def test_draft_mtp(arch: str) -> bool:
    return "mtp" in draft_kinds(arch)


def draft_why(arch: str) -> str:
    """The sentence a family without a separate drafter gets."""
    row = arch_row(arch)
    if row is None:
        return "this file's family is unknown, so no drafter is offered"
    if not row.draft:
        return (
            "this family has no draft: "
            + row.name
            + " has no MTP block and the engine runs no separate drafter for it"
        )
    if "file" not in row.draft:
        return "this family drafts only from its own MTP block; a separate file is not used"
    return ""


def is_refused(arch: str) -> bool:
    if not arch:
        return False
    if any(arch in row.refused for row in ARCH_TABLE):
        return True
    # A file whose architecture is no family row is not run by this engine; say so instead of
    # guessing.  A fine-tune of a supported architecture already resolves through its row.
    return not is_known_arch(arch)


def refused_note(arch: str) -> str:
    for row in ARCH_TABLE:
        if arch in row.refused:
            return row.refused_note
    if arch and not is_known_arch(arch):
        # The family list is the registry's, never a literal: a family added to
        # ARCH_TABLE is named here at once (Qwen4 was once left out).
        families = list_text([row.name for row in ARCH_TABLE])
        return (
            f"{arch} is not one of the supported families "
            f"({families}); this engine will not load it"
        )
    return ""


def guess_family(name: str) -> str:
    """The preset family a discovered file's name suggests, else ""."""
    if not name:
        return ""
    for row in ARCH_TABLE:
        for pattern, preset in row.guess:
            if re.search(pattern, name):
                return preset
    return ""


def flag_archs(arch: str, flag: str) -> tuple[str, ...]:
    """The arch strings that show one flag, else ()."""
    row = arch_row(arch)
    if row is None or not flag:
        return ()
    return row.flags.get(flag, ())


def family_flags(key: str) -> tuple[str, ...]:
    """The family's own flag group, in reading order; () when it has none."""
    row = arch_row(key)
    return row.arch_group if row else ()


def match_words() -> tuple[str, ...]:
    out: list[str] = []
    for row in ARCH_TABLE:
        out.extend(row.match_words)
    return tuple(out)


def blurb(key: str) -> str:
    row = arch_row(key)
    if row is None:
        return ""
    if key in row.blurbs:
        return row.blurbs[key]
    return row.blurbs.get(row.preset_family, "")


def list_text(names: tuple[str, ...] | list[str]) -> str:
    """'a, b or c' from a name list, as the legacy lab wrote it."""
    values = list(names)
    if not values:
        return ""
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + " or " + values[-1]


def scan_text() -> str:
    return list_text(list(scan_names()))


def family_text() -> str:
    return list_text(list(family_names()))


__all__ = [
    "ARCH_KV_ACCEPTED",
    "ARCH_TABLE",
    "ArchRow",
    "FAMILY_NAMES",
    "KV_SLAB_CHOICES",
    "KV_SLAB_DEFAULT",
    "PROVEN_LANES",
    "RAM_MARGIN_CHOICES",
    "RAM_MARGIN_DEFAULT",
    "RAM_MARGIN_ENGINE_DEFAULT",
    "SEQUENCE_CHOICES",
    "SEQUENCE_DEFAULT",
    "arch_flag_name",
    "arch_row",
    "arch_table",
    "blurb",
    "display_name",
    "draft_kinds",
    "draft_why",
    "family_flags",
    "family_for_arch",
    "family_names",
    "family_text",
    "flag_archs",
    "guess_family",
    "is_known_arch",
    "is_refused",
    "kv_formats",
    "list_text",
    "match_words",
    "refused_note",
    "scan_names",
    "scan_text",
    "test_draft_file",
    "test_draft_mtp",
    "test_scan_arch",
    "test_vision",
]
