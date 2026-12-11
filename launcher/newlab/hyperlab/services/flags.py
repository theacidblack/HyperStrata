"""The engine flag registry and the environment registry.

Ported from ``legacy/lab/flags.ps1``.  One row per option in ``hyper --help``,
in the engine's own words, shortened to one line.  This is the lab's only list
of engine flags: the editor's reference pane reads it, and every launcher's
``args`` map is written from it.

A row's ``kind`` is the engine's own word: ``switch``, ``number``, ``text`` or
``list``.  ``editor_kind`` maps that to the editor's controls: ``switch``,
``step`` (a number with a step), ``field`` (a number or text stored in a model
field) or ``text``.

Pure data plus small readers.  No file or process is touched here; the caps
lookups go through :mod:`hyperlab.services.discovery` lazily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import archs

PHASE_SWAP = "--phase-swap"
PHASE_SWAP_FIELDS: tuple[str, str] = ("phase_prefill", "phase_decode")
KV_WHOLE = "--kv-whole"
KV_ROTATE = "--kv-rotate"

SWITCH_TWINS: dict[str, str] = {
    KV_WHOLE: "kv_whole",
    KV_ROTATE: "kv_rotate",
    "--draft": "draft",
    "--mtp": "mtp",
    "--ngram": "ngram",
}
"""Switch flag -> the boolean row field that mirrors it."""

BOOLEAN_FLAGS: frozenset[str] = frozenset(
    {
        "--draft",
        "--mtp",
        "--ngram",
        KV_WHOLE,
        KV_ROTATE,
        "--lock-experts",
        "--no-gpu-experts",
        "--vram-pool",
        "--any-node",
        "--no-graphs",
        "--batch-mtp",
        "--dump-layers",
        "--follow",
        "--images",
    }
)


PUBLIC_TIERS = ("basic", "advanced", "arch")
"""The three groups every launcher row belongs to: shared basic, shared
advanced, and the selected family's own arch group."""

BASIC_FLAG_NAMES: frozenset[str] = frozenset(
    {"--max-context", "--kv", "--prompt-batch", "--threads"}
)
"""The shared basic set: context, KV, batch and threads.  The model path is a
field, not a flag, and is basic with them."""


def flag_tier(name: str) -> str:
    """The tier one flag belongs to: basic, advanced or arch."""
    if name in BASIC_FLAG_NAMES:
        return "basic"
    for row in archs.arch_table():
        if name in row.arch_group:
            return "arch"
    return "advanced"


@dataclass(frozen=True)
class Flag:
    """One option, or one environment variable when ``env`` is true."""

    name: str
    kind: str
    group: str
    arches: tuple[str, ...] = ()
    default: str = ""
    field: str = ""
    step: float = 0
    float_: bool = False
    src: str = ""
    src_mode: str = ""
    test: bool = False
    env: bool = False
    lab_set: str = ""
    arch_flags: bool = False
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    row_set: bool = False

    @property
    def editor_kind(self) -> str:
        if self.test:
            return "text"
        if self.env:
            if self.kind == "switch":
                return "switch"
            if self.kind == "number":
                return "step"
            return "text"
        if self.src:
            return "text"
        if self.kind == "switch":
            return "switch"
        if self.kind == "number":
            return "step" if not self.field else "field"
        return "text"

    @property
    def tier(self) -> str:
        """basic, advanced or arch; see :func:`flag_tier`."""
        return flag_tier(self.name)


def _f(name: str, kind: str, group: str, **kwargs: Any) -> Flag:
    return Flag(name=name, kind=kind, group=group, **kwargs)


FLAG_REGISTRY: tuple[Flag, ...] = (
    _f("--max-context", "number", "CONTEXT", default="8192", field="ctx", step=4096,
       help="tokens the attention caches hold"),
    _f("--kv", "text", "CONTEXT", default="q4_0", field="kv",
       help="the K and V cache format: q4_0, q8_0 or fp16"),
    _f(KV_WHOLE, "switch", "CONTEXT", default="off",
       help="give the attention caches the whole context at load"),
    _f(KV_ROTATE, "switch", "CONTEXT", default="off",
       help="turn each KV head by an orthonormal Hadamard so q4_0 keeps more of it"),

    _f("--threads", "number", "CPU", default="auto", field="threads", step=1,
       help="CPU threads for the experts that are not in VRAM"),
    _f("--cpu-cores", "text", "CPU", default="off", src="settings", src_mode="cores",
       help="keep the process on whole physical cores: 0-7 or 1,3-5"),
    _f("--cpu-threads", "text", "CPU", default="off", src="settings", src_mode="threads",
       help="keep the process on these logical processors: 0-11"),

    _f("--expert-swaps", "number", "EXPERTS", default="", field="swaps", step=8,
       help="experts on their way into VRAM while an answer is written (blank = engine default: every resident slot)"),
    _f("--ram-experts-mib", "number", "EXPERTS", default="auto", field="ram_experts", step=256,
       help="RAM held for the experts outside VRAM (auto = the most used)"),
    _f("--lock-experts", "switch", "EXPERTS", default="off",
       help="lock the experts outside VRAM in RAM so nothing drops them"),
    _f("--no-gpu-experts", "switch", "EXPERTS", default="off",
       help="keep every routed expert on the CPU"),
    _f("--expert-profile", "text", "EXPERTS", default="the pack", src="run",
       help="expert use counts: read to choose the cache, written on exit"),
    _f("--vram-reserve-mib", "number", "EXPERTS", default="auto", field="vram_reserve", step=64,
       help="VRAM left free beside the expert cache; auto follows the card, 128 at least"),
    _f("--vram-pool", "switch", "EXPERTS", default="off",
       help="claim the card's VRAM once at load and move it between caches"),
    _f("--layer-split", "text", "EXPERTS", arch_flags=True, default="first card",
       help="the model's layers across CUDA devices: auto, 20 or 20,30"),
    _f("--any-node", "switch", "EXPERTS", default="off",
       help="let the CPU threads run on any NUMA node"),

    _f("--prompt-batch", "number", "PROMPT", default="1024", field="batch", step=128,
       help="prompt tokens read at a time; about 1.4 MiB of VRAM each"),
    _f("--stage-mib", "number", "PROMPT", default="128 / 2048", step=128,
       help="VRAM the experts outside the cache pass through in a batch"),
    _f("--stage-ahead", "number", "PROMPT", default="1024", step=128,
       help="from N tokens, a batch copies those experts before it routes"),
    _f("--stage-read-mib", "number", "PROMPT", default="2048", step=128,
       help="a prompt read of several batches grows the staging buffer to N"),
    _f(PHASE_SWAP, "text", "PROMPT", default="off", field="phase_prefill",
       help="P,D: free VRAM the expert cache gives up for a prompt read (P) and fills back for the answer (D); the experts leave least used first and come back most used first"),
    _f("--cpu-share", "number", "PROMPT", default="auto", float_=True, step=0.05,
       help="share of those experts the CPU computes meanwhile (0 = none)"),

    _f("--window", "number", "DRAFT", default="8", field="window", step=1,
       help="the most tokens that go through the model at once"),
    _f("--draft", "switch", "DRAFT", default="off", field="draft",
       help="use a separate draft head file to guess tokens"),
    _f("--draft-model", "text", "DRAFT", default="in the model",
       help="a file of the same model to take that block from"),
    _f("--mtp", "switch", "MTP", default="on", field="mtp",
       help="use the model's own MTP block as a drafter"),
    _f("--mtp-guesses", "number", "MTP", default="auto", field="mtp_guesses", step=1,
       minimum=0, maximum=7,
       help="tokens the block guesses each round: auto picks 1 to 7 every pass from the measured "
            "keep rate (the gearbox); a number pins it; 0 is off"),
    _f("--draft-vocab", "number", "MTP", default="131072", step=4096,
       help="the block guesses among the vocabulary's first N (0 = all)"),
    _f("--ngram", "switch", "NGRAM", default="on", field="ngram",
       help="use the suffix or n-gram lookup drafter"),
    _f("--ngram-guesses", "number", "NGRAM", default="auto", field="ngram_guesses", step=1,
       minimum=0, maximum=7,
       help="tokens the n-gram drafter fills each round: auto picks 1 to 7 every pass; a number "
            "pins it; 0 is off"),
    _f("--ngram-match", "number", "NGRAM", default="3", field="ngram_match", step=1,
       help="shortest repeat the n-gram drafter trusts (0 = never)"),
    _f("--no-graphs", "switch", "DECODE", default="off",
       help="launch a token's kernels one by one instead of a CUDA graph"),
    _f("--batch", "number", "DECODE", default="0", step=1,
       help="N answers written together, each with its own state"),
    _f("--slots", "number", "DECODE", default="0", step=1,
       help="the same as --batch: N answers written together"),
    _f("--eos-ids", "list", "DECODE", default="the file's",
       help="tokens that end a reply"),

    _f("--prompt-cache", "number", "CACHE", default="6", step=1,
       help="checkpoints kept of a conversation, about 63 MiB each on Qwen3.6"),
    _f("--prompt-cache-every", "number", "CACHE", default="2048", step=256,
       help="a checkpoint every N prompt tokens (0 = none)"),
    _f("--conversation-cache-mib", "number", "CACHE", default="0", step=256,
       help="RAM for parked conversations, so several can take turns"),
    _f("--conversation-cache-slots", "number", "CACHE", default="4", step=1,
       help="parked conversations at most"),
    _f("--conversation-cache-min-tokens", "number", "CACHE", default="1024", step=256,
       help="a conversation shorter than this is not parked"),
    _f("--conversation-cache-min-free-mib", "number", "CACHE", default="2560", step=256,
       help="park only while this much physical RAM stays free"),
    _f("--pinned-session", "text", "CACHE", default="none",
       help="a session file whose conversation stays for the whole run"),

    _f("--tail-skip", "number", "TUNING", default="0", field="tail_skip", step=1,
       help="leave out experts a window ranks at place N+1 or later; this changes results"),
    _f("--skip-weight", "number", "TUNING", default="0", float_=True, step=0.05,
       help="leave out experts a window weighs under F of their weight; this changes results"),
    _f("--cache-bias", "number", "TUNING", arch_flags=True, default="0", float_=True, step=0.05,
       help="add F to a router score for each expert that is in VRAM"),
    _f("--expert-policy", "text", "TUNING", default="classic", field="expert_policy",
       help="classic keeps the fixed margin (the default); adaptive learns it from the session; "
            "placement only, the cache never changes a result"),
    _f("--expert-stage-mib", "number", "TUNING", default="0", field="expert_stage_mib", step=64,
       help="MiB of VRAM for experts the adaptive cache expects next (0 = off; adaptive only)"),
    _f("--expert-adapt-every", "number", "QWEN4", arch_flags=True, default="0", field="expert_adapt_every", step=8,
       help="written tokens between two cache re-rates (0 keeps 256; a low value follows a changing "
            "task sooner; adaptive only)"),
    _f("--expert-hit-target", "number", "QWEN4", arch_flags=True, default="0", field="expert_hit_target", step=5,
       help="the hit rate, in percent, the cache steers toward: under it the memory lengthens, well "
            "over it shortens (0 = off; adaptive only)"),
    _f("--expert-half-min", "number", "QWEN4", arch_flags=True, default="0", field="expert_half_min", step=64,
       help="the shortest half-life in written tokens (0 keeps 128; adaptive only)"),
    _f("--expert-half-max", "number", "QWEN4", arch_flags=True, default="0", field="expert_half_max", step=256,
       help="the longest half-life in written tokens (0 keeps 4096; adaptive only)"),
    _f("--expert-half-step", "number", "QWEN4", arch_flags=True, default="0", field="expert_half_step", float_=True, step=0.05,
       help="the most one step may move the half-life, a share of its value (0 keeps 0.25; adaptive only)"),
    _f("--expert-admit-margin", "number", "QWEN4", arch_flags=True, default="0", field="expert_admit_margin", float_=True,
       step=0.05,
       help="a fixed v2 admission margin, 1 or more (0 derives it from the hit rate; adaptive only)"),
    _f("--expert-margin", "number", "QWEN4", arch_flags=True, default="0", field="expert_margin", float_=True, step=0.05,
       help="the v1 eviction margin (0 keeps 1.25; adaptive only)"),
    _f("--expert-stage-min-share", "number", "QWEN4", arch_flags=True, default="0", field="expert_stage_min_share", step=5,
       help="the percent of the stage budget always usable whatever the prediction confidence "
            "(0 keeps 25; needs --expert-stage-mib)"),
    _f("--expert-admit", "text", "TUNING", default="", field="expert_admit",
       help="the adaptive cache's admission rule: v1 compares one CPU miss with one copy; v2 "
            "amortizes the copy over the expert's measured uses, so a hot expert keeps moving in "
            "(adaptive only; empty keeps v1; placement only, the cache never changes a result)"),
    _f("--batch-mtp", "switch", "ADVANCED", default="off",
       help="with --batch and a draft block: each answer checks its guess"),

    _f("--attn-requant", "text", "INKLING", arch_flags=True, default="the file's",
       help="requantize the attention matrices: q5_0, q4_0 or iq4_nl"),
    _f("--loop-bf16", "switch", "INKLING", arch_flags=True, default="off",
       help="the loop controllers' matrices in BF16, not F32"),

    _f("--ple-cache-mb", "number", "QWEN4", arch_flags=True, default="0", step=64,
       minimum=0,
       help="Qwen4: MiB kept in RAM for the per-layer embedding table's row cache; "
            "0 or more, 0 keeps the engine's default"),
    _f("--qsa-top", "number", "QWEN4", arch_flags=True, default="0", step=16,
       minimum=0, maximum=512,
       help="Qwen4: QSA blocks the indexer selects each layer; 0-512, 0 keeps the "
            "engine's default and 512 is the selection buffer's maximum"),
    _f("--idx-kv", "text", "QWEN4", arch_flags=True, default="q4_0", field="idx_kv",
       help="Qwen4: the QSA indexer cache storage: q4_0 (the default), q8_0 or f16; every "
            "format is accepted, q8_0 and f16 cost more VRAM"),

    # The draft pick's own knobs.  They shape a guess before the target sampler
    # sees it; the engine's compiled values are the references written here.
    _f("--mtp-min-p", "number", "MTP", arch_flags=True, default="0.05", field="mtp_min_p",
       float_=True, step=0.01, minimum=0, maximum=1,
       help="MTP: drop a guess whose share of the draft mass is under this"),
    _f("--mtp-top-p", "number", "MTP", arch_flags=True, default="0.95", field="mtp_top_p",
       float_=True, step=0.05, minimum=0, maximum=1,
       help="MTP: nucleus the draft confidence is taken over"),
    _f("--mtp-temperature", "number", "MTP", arch_flags=True, default="0.7", field="mtp_temperature",
       float_=True, step=0.05, minimum=0, maximum=4,
       help="MTP: sharpens a guess; the target sampler is untouched"),
    _f("--mtp-max-depth", "number", "MTP", arch_flags=True, default="3", field="mtp_max_depth",
       step=1, minimum=1, maximum=3,
       help="MTP ceiling: base 1-2, 3 only while acceptance and decode rate hold (2 s clock)"),

    _f("--temperature", "number", "SAMPLING", default="greedy", field="temp", float_=True, step=0.05,
       help="sampling temperature for --tokens"),
    _f("--top-k", "number", "SAMPLING", default="0", field="top_k", step=1,
       help="top-k cut for --tokens"),
    _f("--top-p", "number", "SAMPLING", default="1", field="top_p", float_=True, step=0.05,
       help="nucleus cut for --tokens"),
    _f("--min-p", "number", "SAMPLING", default="0", field="min_p", float_=True, step=0.01,
       help="minimum probability for --tokens"),

    _f("--images", "text", "TEST ONLY", default="none", test=True,
       help="with --tokens: the prompt's pictures"),
    _f("--image-pad", "number", "TEST ONLY", default="none", test=True, step=1,
       help="the token whose runs in --tokens are the pictures' places"),
    _f("--dump-layers", "switch", "TEST ONLY", default="off", test=True,
       help="print a checksum of every layer's stages to stderr"),
    _f("--top-probs", "number", "TEST ONLY", default="none", test=True, step=1,
       help="with --tokens: print the N most likely ids of every step"),
    _f("--follow", "list", "TEST ONLY", default="none", test=True,
       help="with --tokens: write these tokens in place of the ones picked"),
    _f("--check-batch", "number", "TEST ONLY", default="none", test=True, step=1,
       help="answer K prompts alone and then together, compared"),
    _f("--seed", "number", "TEST ONLY", default="greedy", test=True, step=1,
       help="sampling seed for --tokens"),
)


ENV_REGISTRY: tuple[Flag, ...] = (
    _f("HYPER_ROUTE_TAIL_SKIP", "text", "ENVIRONMENT", default="unset", env=True,
       help="in place of --tail-skip (0 turns it off)"),
    _f("HYPER_FREEZE_EXPERTS", "switch", "ENVIRONMENT", default="unset", env=True,
       help="hold the expert split still, so a repeat answer is bit for bit"),
    _f("HYPER_BATCH_MTP", "switch", "ENVIRONMENT", default="unset", env=True,
       help="the same as --batch-mtp"),
    _f("HYPER_GDN_MMA", "switch", "ENVIRONMENT", default="unset", env=True, lab_set="1",
       help="Qwen3.6: prefill through chunked GDN MMA; decode unchanged"),
    _f("HYPER_REQUEST_LINES", "switch", "ENVIRONMENT", default="unset", env=True,
       help="also print the machine-readable request line a tray or a script parses; the lab reads its own summary without it"),
    _f("HYPER_HOLD_EXPERTS", "text", "ENVIRONMENT", default="unset", env=True,
       help="0 turns off holding the experts outside VRAM in RAM after the load"),
    _f("HYPER_WARM", "text", "ENVIRONMENT", default="unset", env=True,
       help="the load's page warm: prefetch or twopass (unset reads and touches each window)"),
    _f("HYPER_POLICY_STATS", "switch", "ENVIRONMENT", default="unset", env=True,
       help="print one expert-policy line per request: hit rate, staging, cost, swaps"),
    _f("HYPER_CARD_ROUTING", "switch", "ENVIRONMENT", default="unset", env=True,
       help="also report card-routed experts to the policy; off, only when all experts are in VRAM"),
    _f("HYPER_EXPERT_CACHE", "text", "ENVIRONMENT", default="unset", env=True,
       row_set=True,
       help="v2 takes the second-generation cache (unset is the engine's v1 default); inside it "
            "HYPER_EXPERT_CACHE_LAYER, HYPER_EXPERT_CACHE_CONTEXT and HYPER_EXPERT_CACHE_PARTNER "
            "=0 each turn one predictor off"),
    _f("HYPER_HEATMAP_EVERY", "number", "ENVIRONMENT", default="0", env=True,
       arches=("qwen4exp",), row_set=True, step=1, minimum=0,
       help="Qwen4: written tokens between two heat-map writes during a run (0 or unset writes at unload only)"),
    _f("HYPER_EXPERT_ADMIT", "text", "ENVIRONMENT", default="unset", env=True,
       help="inside v2, admission is an expected-value decision in the engine's measured "
            "units (unset keeps the margin)"),
    _f("HYPER_EXPERT_PREFETCH", "switch", "ENVIRONMENT", default="unset", env=True,
       help="inside v2, predicted copies go through a fixed pool of pinned buffers, each with "
            "its own copy stream (default off)"),
    _f("HYPER_EXPERT_PREFETCH_SLOTS", "number", "ENVIRONMENT", default="unset", env=True, step=1,
       minimum=1, maximum=8,
       help="the prefetch pool's size (default 4, at most 8)"),
    _f("HYPER_SPEC_FIXED", "switch", "ENVIRONMENT", default="unset", env=True,
       help="make every speculative decision independent of measured time: every guess the "
            "window allows is taken, for a repeatable answer"),
    _f("HYPER_QWEN4_PLE", "switch", "ENVIRONMENT", default="on", env=True,
       arch_flags=True, row_set=True,
       help="Qwen4: the per-layer embedding table; off runs block 1 without it (an A/B rollback)"),
    _f("HYPER_QWEN4_QSA", "number", "ENVIRONMENT", default="1", env=True,
       arch_flags=True, row_set=True, step=1, minimum=0, maximum=3,
       help="Qwen4: the QSA indexer: 0 off, 1 sparse above 2048 tokens, 2 mask at any length, 3 mask kernel with dense selection"),
    # The tuning arms.  Each is automatic and on where it has won; setting =0 runs its
    # control.  TUNING.md is the list: no flag makes the engine fast.
    _f("HYPER_QWEN4_TAIL_FUSE", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",),
       help="Qwen4: the layer tail's write-back and the next block's grouped norm in one launch"),
    _f("HYPER_QWEN4_HC_FUSED", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",),
       help="Qwen4: the fused hyper-connection read; 0 restores the five separate calls"),
    _f("HYPER_QWEN4_SELECT_CAPTURE", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",),
       help="Qwen4: one-CTA-per-row selector inside a captured graph"),
    _f("HYPER_QWEN4_HEAD_TILE", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",),
       help="Qwen4: one output row a block for the layer head"),
    _f("HYPER_QWEN4_ADAPT_WINDOW", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="live draft gear; 0 restores the fixed window"),
    # The speed arms added 2026-12-09.  Each is on in the engine's compiled
    # default, so the row's default is on and a run writes 1 or 0, never unset.
    _f("HYPER_QWEN4_DOORBELL", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="router doorbell: removes 40 host waits a token; 0 restores the old sync"),
    _f("HYPER_QWEN4_SEL_ASYNC", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="selection doorbell: removes the 11 QSA host waits; a miss falls back"),
    _f("HYPER_QWEN4_CPU_POST", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="post CPU experts at the router, join at moe_add"),
    _f("HYPER_QWEN4_CACHE_DECAY", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="learn expert placement during generation (32-token half-life)"),
    _f("HYPER_QWEN4_HEAD_SUBSET", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="draft head scores only the candidate rows (cap 64)"),
    _f("HYPER_QWEN4_PLE_SPLIT", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="PLE issue/collect split; gather stays the control arm"),
    _f("HYPER_QWEN4_PLE_LATENCY", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="warm PLE rows on the prefault pool; first chunk keeps gather"),
    _f("HYPER_PLE_RAM", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: warm the mapped PLE table into OS RAM at open; evictable file cache, no private/VRAM copy"),
    _f("HYPER_QWEN4_KEEPWARM", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="keep VRAM resident while idle so a later request does not re-upload"),
    _f("HYPER_QWEN4_CACHE_FLOOR", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="never shrink the expert cache below the decode-safe floor (1536 slots)"),
    _f("HYPER_QWEN4_PHASE_WARM", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="keep the expert cache on a small incremental prompt instead of swapping it out "
            "(0 restores the per-read swap)"),
    _f("HYPER_QWEN4_KV_ASYNC", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="append host KV one call later through the ring instead of blocking the token "
            "(0 takes the blocking append)"),
    _f("HYPER_QWEN4_PREFILL_STAGE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="build the prompt chunk's whole-chunk expert plan once, before its first copy "
            "(0 restores the per-layer ask)"),
    _f("HYPER_QWEN4_PREFILL_ROOM", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="a prefill phase swap and the read's staging lend may take the room they ask for "
            "instead of being capped at the 1536-slot cache floor; the floor is re-applied when "
            "the read ends (0 caps it at the floor)"),
    _f("HYPER_QWEN4_CPU_PIPE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="the CPU expert sum uses two host buffers, so a GPU copy of one layer's sum and the "
            "next layer's worker writes never touch the same bytes (0 keeps one buffer)"),
    _f("HYPER_QWEN4_RING_GUARD", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="a deferred KV ring row is appended only if it is a kept position of the live window "
            "generation; a stale or unkept row is dropped (0 restores the unchecked append)"),
    _f("HYPER_QWEN4_MIXED_ROUTE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="a layer with any resident expert routes on the card and only its misses reach the "
            "host, so the router fence leaves the step (0 restores the host route and its fence)"),
    _f("HYPER_QWEN4_DEVICE_ROUTE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="a wholly resident layer keeps its picks and weights on the card and sums there "
            "(0 restores the host route for that layer)"),
    _f("HYPER_QWEN4_MISS_PROMOTE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="ask to promote a missed expert at the miss itself, not at the next eval's follow "
            "(0 restores the next-eval ask)"),
    _f("HYPER_QWEN4_STEP_DRAIN", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="one drain a step through events and per-step buffers instead of three full stream "
            "drains (0 restores the three drains)"),
    _f("HYPER_QWEN4_ATTN_FAST", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="the split attention's merge plans one CTA a head row instead of two for 2,048 outputs "
            "(0 keeps the old plan and the scratch round trip)"),
    _f("HYPER_QWEN4_HOST_PATH", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="the sampler keeps the k best in one traversal with no heap (0 restores the heap)"),
    _f("HYPER_QWEN4_CPU_DOWN", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="a host-served expert's down projection runs the native kernel instead of ggml-cpu's "
            "vec_dot; moves the last bits, so it is off (1 turns it on)"),
    _f("HYPER_QWEN4_DRAFT_MAX", "number", "ENVIRONMENT", default="3", env=True,
       arches=("qwen4exp",), row_set=True, step=1, minimum=1, maximum=3,
       help="hard ceiling on draft rows; 4+ is never proposed"),
    _f("HYPER_QWEN4_GRAPH_PRUNE", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",),
       help="Qwen4: drop a captured graph exec the row band stops reaching"),
    _f("HYPER_QWEN4_GRAPH_LOG", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",),
       help="Qwen4: print one line a captured graph exec (new, replay, prune)"),
    _f("HYPER_QWEN4_IDX_TC", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",),
       help="Qwen4: score the indexer through tensor cores; 0 is the plain-dot control"),
    _f("HYPER_QWEN4_ACTIVATION", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",),
       help="Qwen4: build the activation signature the brain reads; 0 is the control"),
    _f("HYPER_QWEN4_MTP_QSA", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",),
       help="Qwen4: the MTP drafter's row selects through QSA; 0 keeps it dense"),
    _f("HYPER_QWEN4_IDX_ROTATE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",),
       help="Qwen4: rotate the indexer keys by Hadamard for q4_0; 0 is the control"),
    _f("HYPER_QWEN4_IDX_TIER", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",),
       help="Qwen4: raw indexer keys in the host tier; 0 keeps them in VRAM"),
    _f("HYPER_AUTOTUNE_EXPERTS", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: size the expert cache from the probe; 0 is the pre-autotune sizing, which keeps the KV in VRAM"),
    _f("HYPER_PLE_WARM_ROWS", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",),
       help="Qwen4: PLE rows filled only by the compute gather"),
    _f("HYPER_EXPERT_OVERLAP", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",),
       help="Qwen4: overlap an expert's copy with the CPU serve of another"),
    _f("HYPER_EXPERT_LAYER_COMPLETE", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",),
       help="Qwen4: admit a whole layer or none of it, so no shrink takes a piece"),
    _f("HYPER_KV_HOST", "switch", "ENVIRONMENT", default="auto", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: let the solver keep the KV in the host tier; 0 forces the VRAM-only KV"),
    _f("HYPER_BRAIN", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: the conductor drives the expert predictor; it needs --ram-experts-mib above 0 (on by default; off disarms)"),
    _f("HYPER_SCHEDULE", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: the transfer scheduler times each layer's moves and reorders them"),
    # The arms the 2026-12-10 audit found absent from this registry.  Each is
    # the engine's own --help wording, shortened to one line; the default is the
    # binary's compiled default, printed by --defaults.  None changes a result:
    # they move placement, launch shape or instrumentation only.
    _f("HYPER_QWEN4_GR_FAST", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: the MoE routed sum and the hyper-connection tail write a float4 a channel "
            "(GR_FAST); 0 keeps the scalar kernels"),
    _f("HYPER_QWEN4_PICK_SPLIT", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: split a fused pick row's max and tie scan across its blocks and merge the "
            "partials in id order; 0 keeps the one-block pick"),
    _f("HYPER_QWEN4_SPEC_COST", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: price a verify width by its own measured round time and keep drafting only "
            "while a wider window could pay; 0/off/no keeps the acceptance-only gear"),
    _f("HYPER_QWEN4_HC_MERGE_INJECT", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: write the hyper-connection branch with b = 2*sigmoid(raw/4) from the read's "
            "raw gate rows, one launch with the next norm; 0 keeps the stored b"),
    _f("HYPER_QWEN4_PLE_EARLY_ISSUE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: issue a call's PLE rows at the top of the forward, before the embed and "
            "layer 0; 0 issues them at layer 0's head"),
    _f("HYPER_QWEN4_PROMPT_EVENT_SYNC", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: wait the prompt's staging and rows streams on an event ordered against st_ "
            "instead of whole-stream drains; 0 keeps the drains"),
    _f("HYPER_QWEN4_GRAPH_SPLIT", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: ask for a pre-router graph and a post graph around the host's CPU experts; "
            "the cut is not cuttable yet, so today's single capture stays"),
    _f("HYPER_QWEN4_VERIFY_DEVICE_HITS", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: build a resident expert group's hit plan on the card; the grouped launches "
            "still read the host array, so the plan stays host-side"),
    _f("HYPER_QWEN4_QSA_MULTI", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: ask for the long-context decode select and its block score over several "
            "CTAs a query; an eager 1..8-row window of one sequence hands over its positions, "
            "else today's kernels stay"),
    _f("HYPER_QWEN4_BRAIN_STATS", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: print one line a request with the conductor's ticks, routed uses, hits, "
            "preloads, evicts and budget; it never plans"),
    _f("HYPER_QWEN4_BRAIN_READERS", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: price the conductor's copy budget at the pool's own reader count instead of "
            "one; unset keeps the one-reader budget"),
    _f("HYPER_QWEN4_BRAIN_EVICT_ROOM", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: reserve the evict block's room inside the tick's cap so a full view still "
            "emits evictions; unset asks the planner for all of it"),
    _f("HYPER_QWEN4_EXPERT_FETCH", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: admit CPU-served experts to VRAM on the ordinary rules ("
            "ADAPT_FETCH); 0 refuses experts cheaper to serve than copy"),
    _f("HYPER_QWEN4_MOE_PERSISTENT", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: run a decode expert group in one persistent launch over a device queue; "
            "0 keeps the slots sequence launch"),
    _f("HYPER_QWEN4_DFLASH2", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: ask the session draft seam for DFlash2 drafting; slice 1 carries "
            "the arm only, so today's block-40 MTP draft still runs"),
    _f("HYPER_QWEN4_DMTP", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: ask the same draft seam for the DMTP block drafter; slice 1 carries the "
            "arm only, so block 40 still drafts"),
    _f("HYPER_QWEN4_MULTI_SEG_BATCH", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: ask for one capture and launch over every active --batch slot's window, "
            "each slot its own segment; the kernel is not ported, so today's per-row launches run"),
    _f("HYPER_QWEN4_PLE_CACHE_ROWS", "number", "ENVIRONMENT", default="0", env=True,
       arches=("qwen4exp",), row_set=True, step=1, minimum=0,
       help="Qwen4: N rows for the PLE row cache, converted at the table's stride and clamped "
            "to the 608 MiB default budget; 0 or unset keeps --ple-cache-mb"),
    _f("HYPER_QWEN4_AUTO_EXPERT_PROFILE", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: auto-load the bundled profiles/qwen4exp-40x256.prof when no "
            "--expert-profile is given, at 40 or 41 layers and 256 experts; exactly 0 keeps the cold start"),
    _f("HYPER_QWEN4_KV_SNAPSHOT_PACK", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: save conversation rows without the pooled indexer padding (7,326 against "
            "7,920 B/tok), expanded back on load; 0 keeps today's snapshot byte for byte"),
    _f("HYPER_QWEN4_GDN_AB_UNROLL", "switch", "ENVIRONMENT", default="on", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: run the GDN a/b loop's unrolled n==2048 body, arithmetic unchanged; "
            "0 keeps today's runtime loop"),
    _f("HYPER_QWEN4_LIN_PATH", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: print one line a dense projection decision (type, shape, tokens, path) for "
            "the first 64 of a process; it changes no arithmetic or launch"),
    _f("HYPER_QWEN4_BASINKV_GATHER", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: one fused gather a chunk over the host KV tier's claims, then ring fixups; "
            "needs a page-locked arena, else today's copies stay"),
    _f("HYPER_QWEN4_PREFILL_CPU_SHARE", "number", "ENVIRONMENT", default="32", env=True,
       arches=("qwen4exp",), row_set=True, step=1, minimum=0,
       help="Qwen4: the CPU workers a prompt may use, clamped to the machine and the one "
            "pool; 0 keeps today's auto count"),
    _f("HYPER_QWEN4_PREFILL_CPU_SHARE_NT", "number", "ENVIRONMENT", default="0", env=True,
       arches=("qwen4exp",), row_set=True, step=1, minimum=0,
       help="Qwen4: the CPU share takes only the experts at most N of a chunk's tokens routed "
            "to, cheapest first, chunks to 6144; 0 or unset keeps the unbounded share"),
    _f("HYPER_QWEN4_ROWS_PATH", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: =1 prints one line an expert down dispatch of a prompt's routed rows - the "
            "site, the launch's matrices, the rows its activation covers, its widest expert and "
            "the path taken (mmq today) - for the first 64 dispatches of a process, then one "
            "suppress line; no arithmetic, allocation or launch moves (instrument only)"),
    _f("HYPER_QWEN4_GPU_GROUP", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: =1 runs the F3 S1 GPU histogram shadow - the card counts the routed picks "
            "beside the host's and the two are compared (a mismatch counter and one stderr line); "
            "observe only, the host counts still group and no launch moves"),
    _f("HYPER_QWEN4_PREFILL_CHUNK", "number", "ENVIRONMENT", default="1024", env=True,
       arches=("qwen4exp",), row_set=True, step=1, minimum=0,
       help="Qwen4: =N reads a prompt in N-token calls, 1024 to 4096; over 1024 it wins over "
            "--prompt-batch and chunk-auto; 0 or unset keeps today's 1024, outside 1024..4096 "
            "is refused by name"),
    _f("HYPER_QWEN4_ROWS_DOWN", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: the down GEMM over a prompt class's grouped rows, one expert a slice, each "
            "expert's exact row count instead of the class's padded tile width; exact 1 arms it, "
            "unset, empty and every other word leave it off; dead until the rows.cpp switch, and "
            "a run wider than the 256-row baked cap is refused by name"),
    _f("HYPER_QWEN4_Q81_EPILOGUE", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: the routed MoE act and Q8_1 image in one launch - the fused kernel writes "
            "the Q8_1 image directly and h_ is not written; exact 1 arms it, unset, empty and "
            "every other word keep today's act + quantize pair; a GELU layer and a width that "
            "is not a multiple of 32 also keep the pair byte for byte"),
    _f("HYPER_QWEN4_CAPTURE_PROBE", "switch", "ENVIRONMENT", default="off", env=True,
       arches=("qwen4exp",), row_set=True,
       help="Qwen4: =1 arms the C-1 capture legality probe - the seam records a probe event "
            "after the whole pre launch on the same stream and outside any capture, so a set "
            "landed event with an unset probe is the stale pick the replay would read; exact 1 "
            "arms it, unset, empty and every other word leave it off"),
    _f("HYPER_SSM_A_SIGN", "text", "ENVIRONMENT", default="unset", env=True,
       arch_flags=True, row_set=True,
       help="Qwen3.6: normal or flipped, when the file's Mamba A sign disagrees with the arch's convention"),
)


FIELD_FLAG_MAP: dict[str, str] = {
    "ctx": "--max-context",
    "threads": "--threads",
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
    "swaps": "--expert-swaps",
    "kv": "--kv",
    "kv_whole": KV_WHOLE,
    "kv_rotate": KV_ROTATE,
    "temp": "--temperature",
    "top_k": "--top-k",
    "top_p": "--top-p",
    "min_p": "--min-p",
    "draft": "--draft",
    "mtp": "--mtp",
    "ngram": "--ngram",
    "mtp_guesses": "--mtp-guesses",
    "ngram_guesses": "--ngram-guesses",
    "ngram_match": "--ngram-match",
    "draft_vocab": "--draft-vocab",
    "draft_model": "--draft-model",
    "batch_mtp": "--batch-mtp",
    "ram_experts": "--ram-experts-mib",
    "vram_reserve": "--vram-reserve-mib",
    "stage_read_mib": "--stage-read-mib",
    "stage_mib": "--stage-mib",
    "phase_prefill": PHASE_SWAP,
    "phase_decode": PHASE_SWAP,
}


def _reverse_field_map() -> dict[str, str]:
    """One flag -> the field that edits it, first field wins.

    Two fields can drive one flag (the phase-swap pair); the first one in
    ``FIELD_FLAG_MAP`` is the canonical editor row for it.
    """
    out: dict[str, str] = {}
    for field_name, flag_name in FIELD_FLAG_MAP.items():
        out.setdefault(flag_name, field_name)
    return out


#: The only reverse map.  The editor panels read this; none keeps its own.
FLAG_FIELD_MAP: dict[str, str] = _reverse_field_map()

MTP_ONLY: tuple[str, ...] = ("--mtp", "--draft-vocab", "--draft-model", "--batch-mtp")


def flag_registry() -> tuple[Flag, ...]:
    return FLAG_REGISTRY


def env_registry() -> tuple[Flag, ...]:
    return ENV_REGISTRY


def all_rows() -> tuple[Flag, ...]:
    """Every row the pane can draw, flags first, the environment table last."""
    return FLAG_REGISTRY + ENV_REGISTRY


def flag(name: str) -> Flag | None:
    for row in all_rows():
        if row.name == name:
            return row
    return None


def flag_for_field(key: str) -> Flag | None:
    name = FIELD_FLAG_MAP.get((key or "").strip())
    return flag(name) if name else None


def arch_for_row(row: dict[str, Any] | None) -> str:
    """The engine arch a flag row is matched against."""
    if not row:
        return ""
    arch = str(row.get("arch") or "")
    if arch:
        return arch
    return archs.arch_flag_name(str(row.get("family") or ""))


def test_flag_arch(flag_row: Flag, arch: str) -> bool:
    """Whether the reference pane shows one flag for this engine arch."""
    if flag_row.arch_flags:
        return arch in archs.flag_archs(arch, flag_row.name)
    if not flag_row.arches:
        return True
    return arch in flag_row.arches


def flag_values(arch: str, flag_row: Flag) -> tuple[str, ...]:
    """The values a row accepts when the set is closed, else ()."""
    if flag_row.name == "--kv":
        return archs.kv_formats(arch)
    if flag_row.name == "--expert-policy":
        return ("classic", "adaptive")
    if flag_row.name == "--expert-admit":
        return ("v1", "v2")
    if flag_row.name == "HYPER_QWEN4_QSA":
        return ("0", "1", "2", "3")
    if flag_row.name == "HYPER_SSM_A_SIGN":
        return ("normal", "flipped")
    return ()


def extra_flag(extra: str, name: str, kind: str) -> tuple[bool, str]:
    """Read one canonical ``--name value`` pair out of a row's free text."""
    tokens = (extra or "").split()
    for index, token in enumerate(tokens):
        if token == name:
            if kind != "switch" and index + 1 < len(tokens):
                value = tokens[index + 1]
                if not value.startswith("--"):
                    return True, value
            return True, ""
        if token.startswith(name + "="):
            return True, token[len(name) + 1:]
    return False, ""


def set_extra_flag(extra: str, name: str, value: str, remove: bool) -> str:
    """Add, change or remove one flag in free text; a flag appears once."""
    tokens = (extra or "").split()
    out: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == name:
            index += 1
            if index < len(tokens) and not tokens[index].startswith("--"):
                index += 1
            continue
        if token.startswith(name + "="):
            index += 1
            continue
        out.append(token)
        index += 1
    if not remove:
        out.append(name)
        if value and value.strip():
            out.append(value)
    return " ".join(out)


def flag_value(row: dict[str, Any] | None, flag_row: Flag) -> str:
    """The value the editor shows for one flag, or "-" when unset."""
    from . import args as args_service

    if flag_row is None:
        return "-"
    if flag_row.env:
        if flag_row.row_set and row is not None:
            mapping = args_service.convert_args_to_map(row) or {}
            value = str(mapping.get(flag_row.name, "") or "")
            if value:
                return value
            return flag_row.default if flag_row.default not in ("", "unset") else "-"
        return f"{flag_row.lab_set} (lab)" if flag_row.lab_set else "-"
    if flag_row.test or flag_row.src:
        return "-"
    if row is None:
        return "-"
    if args_service.test_model_arg(row, flag_row.name):
        value = args_service.get_model_arg_value(row, flag_row.name)
        if flag_row.name == "--kv" and not value:
            return "q4_0"
        if flag_row.kind == "switch":
            if value in ("on", "off"):
                return value
            return "-" if not value else "on"
        return value or "-"
    if flag_row.field:
        if flag_row.field == "kv":
            return str(row.get("kv") or "q4_0")
        value = row.get(flag_row.field)
        return "-" if value in (None, "") else str(value)
    present, text = extra_flag(str(row.get("extra") or ""), flag_row.name, flag_row.kind)
    if not present:
        return "-"
    if flag_row.kind == "switch":
        return "on"
    return text or "-"


def availability(row: dict[str, Any], flag_row: Flag) -> tuple[bool, str]:
    """Whether a flag can change for this model, else the reason."""
    from . import discovery

    caps = discovery.model_caps(row)
    name = flag_row.name
    family = archs.arch_row(caps.arch or str(row.get("family") or ""))
    if name in MTP_ONLY and family is not None and not family.mtp_ready:
        # The family's MTP drafter has not landed, so the lab writes --mtp off
        # (args.apply_caps).  Say why at the control instead of drawing it usable.
        return (
            False,
            f"the {family.name} MTP drafter is not shippable yet, "
            "so the lab keeps it off",
        )
    if name == "--draft" and not str(row.get("draft_model") or ""):
        if flag_value(row, flag_row) != "on":
            return False, "choose a draft file first; --draft needs one"
    if name == "--draft-vocab" and caps.known and not caps.mtp:
        return False, f"{caps.mtp_why}; there is no draft vocabulary to set"
    if name == "--batch-mtp" and caps.known and not caps.mtp:
        return False, f"{caps.mtp_why}; batch MTP needs the block"
    if name == "--draft-model":
        if not caps.draft_file:
            return False, caps.draft_why
        if not str(row.get("draft_model") or ""):
            return False, "no draft file is set; pick one in the editor's draft file row"
    if name in ("--batch", "--slots"):
        family = archs.arch_row(caps.arch or str(row.get("family") or ""))
        if family is not None and not family.batch:
            return (
                False,
                f"the {family.name} engine refuses --batch and --slots: "
                "it writes one answer at a time",
            )
    return True, ""


def set_flag_value(row: dict[str, Any], flag_row: Flag, value: str) -> tuple[bool, str]:
    """Write one flag into the row's args map; never writes env/test/src rows."""
    from . import args as args_service

    if flag_row is None or row is None:
        return False, "no flag"
    if flag_row.test or flag_row.src:
        return False, "this row belongs to Settings or to a test"
    if flag_row.env and not flag_row.row_set:
        return False, "this row belongs to Settings or to a test"
    ok, why = availability(row, flag_row)
    if not ok:
        return False, why
    args_service.initialize(row)
    if flag_row.env and not str(value or "").strip():
        # An empty value on a per-launcher environment row returns it to the
        # engine default: the key is removed, so the run config writes nothing.
        mapping = args_service.convert_args_to_map(row) or {}
        if flag_row.name in mapping:
            del mapping[flag_row.name]
            args_service.set_model_args(row, mapping)
        return True, ""
    if flag_row.kind == "switch" and value not in ("on", "off"):
        value = "on"
    if flag_row.env:
        allowed = flag_values(arch_for_row(row), flag_row)
        if allowed and flag_row.kind != "switch" and value not in allowed:
            return False, "must be one of: " + ", ".join(allowed)
        if flag_row.kind == "number":
            # An environment row with a range (the draft ceiling) uses the same
            # cap fields as a CLI number, so the engine's refusal is caught here.
            try:
                number = float(value)
            except (TypeError, ValueError):
                return False, "enter a number"
            if not flag_row.float_:
                if number != int(number):
                    return False, "enter a whole number"
                number = int(number)
            if flag_row.minimum is not None and number < flag_row.minimum:
                return False, f"the engine refuses below {flag_row.minimum:g}"
            if flag_row.maximum is not None and number > flag_row.maximum:
                return False, f"the engine refuses above {flag_row.maximum:g}"
            args_service.set_model_arg_value(row, flag_row.name, f"{number:g}")
            return True, ""
        args_service.set_model_arg_value(row, flag_row.name, value)
        return True, ""
    if not value and flag_row.kind != "switch":
        args_service.set_model_arg_value(row, flag_row.name, "")
        return True, ""
    if flag_row.field == "kv":
        allowed = flag_values(arch_for_row(row), flag_row)
        pick = value.lower()
        if pick not in allowed:
            return False, "KV must be one of: " + ", ".join(allowed)
        args_service.set_model_arg_value(row, flag_row.name, pick)
        return True, ""
    if flag_row.name == "--expert-policy":
        allowed = flag_values(arch_for_row(row), flag_row)
        pick = value.lower()
        if pick not in allowed:
            return False, "expert policy must be one of: " + ", ".join(allowed)
        args_service.set_model_arg_value(row, flag_row.name, pick)
        return True, ""
    if flag_row.name == "--expert-admit":
        allowed = flag_values(arch_for_row(row), flag_row)
        pick = value.lower()
        if pick not in allowed:
            return False, "expert admit must be one of: " + ", ".join(allowed)
        args_service.set_model_arg_value(row, flag_row.name, pick)
        return True, ""
    if flag_row.kind == "number":
        # A depth switch the engine also picks for itself: "auto" is a value, not a number.
        if flag_row.name in ("--threads", "--mtp-guesses", "--ngram-guesses") and str(value).strip().lower() == "auto":
            args_service.set_model_arg_value(row, flag_row.name, "auto")
            return True, ""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False, "enter a number"
        if not flag_row.float_:
            if number != int(number):
                return False, "enter a whole number"
            number = int(number)
        if flag_row.minimum is not None and number < flag_row.minimum:
            return False, f"the engine refuses below {flag_row.minimum:g}"
        if flag_row.maximum is not None and number > flag_row.maximum:
            return False, f"the engine refuses above {flag_row.maximum:g}"
        if flag_row.name == "--expert-stage-mib" and number < 0:
            return False, "the stage budget cannot be below 0"
        args_service.set_model_arg_value(row, flag_row.name, f"{number:g}")
        return True, ""
    args_service.set_model_arg_value(row, flag_row.name, value)
    return True, ""


def step_flag(row: dict[str, Any], flag_row: Flag, delta: int) -> bool:
    """Step one flag by delta: closed set, switch or number."""
    from . import args as args_service

    if (
        row is None
        or flag_row is None
        or flag_row.test
        or flag_row.src
        or (flag_row.env and not flag_row.row_set)
    ):
        return False
    ok, _why = availability(row, flag_row)
    if not ok:
        return False
    values = flag_values(arch_for_row(row), flag_row)
    if values:
        current = flag_value(row, flag_row)
        try:
            at = values.index(current)
        except ValueError:
            at = 0
        nxt = values[(at + delta) % len(values)]
        return set_flag_value(row, flag_row, nxt)[0]
    if flag_row.kind == "switch":
        current = flag_value(row, flag_row)
        return set_flag_value(row, flag_row, "off" if current == "on" else "on")[0]
    if flag_row.kind != "number":
        return False
    step = flag_row.step or 1
    current = flag_value(row, flag_row)
    try:
        number = float(current) if current != "-" else 0.0
    except ValueError:
        number = 0.0
    if flag_row.float_:
        result: float | int = round(max(0.0, number + step * delta), 2)
    else:
        result = max(0, int(number + int(step) * delta))
    return set_flag_value(row, flag_row, f"{result:g}")[0]


def mtp_summary(row: dict[str, Any] | None) -> str:
    """One short line about the draft block for the editor."""
    from . import discovery

    if not row:
        return ""
    caps = discovery.model_caps(row)
    if not caps.known:
        return "MTP: the model file is offline, so nothing is changed"
    if not caps.mtp:
        return "no MTP block in this file; the n-gram drafter is separate"
    known = {}
    for name in ("--draft", "--mtp", "--ngram", "--window", "--mtp-guesses", "--ngram-guesses"):
        flag_row = flag(name)
        value = flag_value(row, flag_row) if flag_row else "-"
        if value in ("", "-") and flag_row is not None:
            value = flag_row.default
        known[name] = value or "-"
    return (
        f"MTP block ({caps.nextn} nextn): draft {known['--draft']}, "
        f"MTP {known['--mtp']}, n-gram {known['--ngram']}; "
        f"window {known['--window']}, guesses "
        f"{known['--mtp-guesses']}/{known['--ngram-guesses']}"
    )


def visible_flags(arch: str) -> tuple[Flag, ...]:
    """Every launcher row this arch shows, in registry order."""
    out: list[Flag] = []
    for row in all_rows():
        if row.test or row.src:
            continue
        if row.env and not row.row_set:
            continue
        if not test_flag_arch(row, arch if arch else ""):
            continue
        out.append(row)
    return tuple(out)


def help_line(flag_row: Flag | None) -> str:
    """One line: kind, default, where it is stored, then the meaning."""
    if flag_row is None:
        return ""
    if flag_row.env:
        where = "the environment"
        kind = "env, not a flag"
    else:
        kind = flag_row.kind
        if flag_row.field:
            where = f"field {flag_row.field}"
        elif flag_row.src == "settings":
            where = "Settings"
        elif flag_row.src == "run":
            where = "the run config"
        elif flag_row.test:
            where = "test only, not written"
        else:
            where = "the launcher's flags"
    return f"{kind}, default {flag_row.default or '-'}, {where}: {flag_row.help}"


__all__ = [
    "BASIC_FLAG_NAMES",
    "BOOLEAN_FLAGS",
    "ENV_REGISTRY",
    "FIELD_FLAG_MAP",
    "FLAG_FIELD_MAP",
    "FLAG_REGISTRY",
    "Flag",
    "KV_ROTATE",
    "KV_WHOLE",
    "MTP_ONLY",
    "PHASE_SWAP",
    "PHASE_SWAP_FIELDS",
    "PUBLIC_TIERS",
    "SWITCH_TWINS",
    "all_rows",
    "arch_for_row",
    "availability",
    "env_registry",
    "extra_flag",
    "flag",
    "flag_for_field",
    "flag_registry",
    "flag_tier",
    "flag_value",
    "flag_values",
    "help_line",
    "mtp_summary",
    "set_extra_flag",
    "set_flag_value",
    "step_flag",
    "test_flag_arch",
    "visible_flags",
]
