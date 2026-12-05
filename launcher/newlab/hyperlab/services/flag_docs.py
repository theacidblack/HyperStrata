"""One plain sentence per flag and editor field, in ASD-STE100 style.

The engine's ``--help`` text is written for the command line and is often too
long for a table cell.  This module is the editor's own wording: one idea per
sentence, active voice, present tense.  Every sentence is short enough for the
WHAT IT DOES cell at 80 columns, so a row never ends in a cut-off word.  It
covers every flag :mod:`hyperlab.services.flags` can offer an arch, plus the
editor field keys that stand in front of a flag.  A missing entry falls back to
one safe sentence so a row is never blank.
"""

from __future__ import annotations

#: The most characters a sentence may take.  The WHAT IT DOES cell is 38
#: columns at the smallest supported terminal (80 wide), so a longer sentence
#: would be cut and its end would never be read.
MAX_DOC_CHARS = 36

#: Field key or flag name -> one sentence.  The order of the two tables below
#: follows the editor's reading order so a reviewer can check it quickly.
FIELD_DOCS: dict[str, str] = {
    "name": "Launcher name in the model list.",
    "gguf": "The model file this launcher runs.",
    "family": "Sets the preset and KV formats.",
    "vision": "Picture encoder on or off.",
    "mmproj": "Picture projector file for vision.",
    "ctx": "Tokens the model can hold.",
    "kv": "KV cache format; q4_0 is default.",
    "kv_whole": "Loads the whole KV cache at start.",
    "kv_rotate": "Improves q4_0 by turning KV heads.",
    "draft": "Separate draft head file on or off.",
    "window": "Tokens one round can check.",
    "draft_vocab": "Draft picks among the first N ids.",
    "draft_model": "Separate file that proposes tokens.",
    "batch_mtp": "Each answer checks its own draft.",
    "tail_skip": "Leaves out experts; results change.",
    "expert_policy": "Fixed margin, not an adaptive cache.",
    "expert_stage_mib": "Adaptive only; 0 is off.",
    "expert_admit": "v2 amortizes a copy over uses.",
    "expert_adapt_every": "Tokens between two cache re-rates.",
    "expert_hit_target": "Hit rate the cache steers toward.",
    "expert_half_min": "Shortest memory, in written tokens.",
    "expert_half_max": "Longest memory, in written tokens.",
    "expert_half_step": "Largest step one re-rate may take.",
    "expert_admit_margin": "Fixed admission margin; 0 measured.",
    "expert_margin": "Margin a newcomer must beat in v1.",
    "expert_stage_min_share": "Stage budget used even when unsure.",
    "temp": "Higher temperature gives variety.",
    "top_p": "Nucleus cut: keeps likely tokens.",
    "top_k": "Keeps the N most likely tokens.",
    "min_p": "Minimum probability to keep a token.",
    "batch": "Prompt tokens read in one batch.",
    "threads": "CPU threads for experts in RAM.",
    "swaps": "Experts copied to VRAM per reply.",
    "ram_experts": "RAM kept for experts outside VRAM.",
    "port": "The server port this launcher uses.",
    "vram_reserve": "VRAM left free for the desktop.",
    "stage_mib": "VRAM the staging buffer holds.",
    "stage_read_mib": "Staging limit during a prompt read.",
    "preserve_thinking": "Keeps earlier thinking in a prompt.",
    "presence": "Penalty for a token already sent.",
}

FLAG_DOCS: dict[str, str] = {
    "--max-context": FIELD_DOCS["ctx"],
    "--kv": FIELD_DOCS["kv"],
    "--kv-whole": FIELD_DOCS["kv_whole"],
    "--kv-rotate": FIELD_DOCS["kv_rotate"],
    "--threads": FIELD_DOCS["threads"],
    "--cpu-cores": "Keeps work on whole CPU cores.",
    "--cpu-threads": "Work stays on the named CPUs.",
    "--expert-swaps": FIELD_DOCS["swaps"],
    "--ram-experts-mib": FIELD_DOCS["ram_experts"],
    "--lock-experts": "Locks out-of-VRAM experts in RAM.",
    "--no-gpu-experts": "Keeps every expert on the CPU.",
    "--expert-profile": "Counts expert use to pick the cache.",
    "--vram-reserve-mib": FIELD_DOCS["vram_reserve"],
    "--vram-pool": "Claims VRAM once and pools it.",
    "--layer-split": "Splits layers across CUDA cards.",
    "--any-node": "Lets CPU threads use any NUMA node.",
    "--prompt-batch": FIELD_DOCS["batch"],
    "--stage-mib": FIELD_DOCS["stage_mib"],
    "--stage-ahead": "Copies experts before routing.",
    "--stage-read-mib": FIELD_DOCS["stage_read_mib"],
    "--phase-swap": "VRAM the cache frees for a read.",
    "--cpu-share": "Experts the CPU computes at once.",
    "--window": FIELD_DOCS["window"],
    "--draft": "Uses a separate draft head file.",
    "--mtp": "Uses the model's own nextn block.",
    "--mtp-guesses": "Tokens the active block guesses.",
    "--ngram": "Uses the suffix lookup drafter.",
    "--ngram-guesses": "Tokens the n-gram drafter guesses.",
    "--ngram-match": "Shortest repeat the lookup trusts.",
    "--draft-model": FIELD_DOCS["draft_model"],
    "--draft-vocab": FIELD_DOCS["draft_vocab"],
    "--no-graphs": "Runs kernels one by one, no graph.",
    "--batch": "Writes N answers at once.",
    "--slots": "Another name for --batch.",
    "--batch-mtp": FIELD_DOCS["batch_mtp"],
    "--eos-ids": "Token ids that end a reply.",
    "--prompt-cache": "Checkpoints kept, 63 MiB each.",
    "--prompt-cache-every": "Saves a checkpoint every N tokens.",
    "--conversation-cache-mib": "RAM held for parked conversations.",
    "--conversation-cache-slots": "Most parked conversations at once.",
    "--conversation-cache-min-tokens": "Shorter chats are not parked.",
    "--conversation-cache-min-free-mib": "Parks only while this RAM is free.",
    "--pinned-session": "A session kept for the whole run.",
    "--tail-skip": FIELD_DOCS["tail_skip"],
    "--skip-weight": "Skips experts a window weighs low.",
    "--cache-bias": "Biases routing toward VRAM experts.",
    "--expert-policy": FIELD_DOCS["expert_policy"],
    "--expert-stage-mib": FIELD_DOCS["expert_stage_mib"],
    "--expert-admit": FIELD_DOCS["expert_admit"],
    "--expert-adapt-every": FIELD_DOCS["expert_adapt_every"],
    "--expert-hit-target": FIELD_DOCS["expert_hit_target"],
    "--expert-half-min": FIELD_DOCS["expert_half_min"],
    "--expert-half-max": FIELD_DOCS["expert_half_max"],
    "--expert-half-step": FIELD_DOCS["expert_half_step"],
    "--expert-admit-margin": FIELD_DOCS["expert_admit_margin"],
    "--expert-margin": FIELD_DOCS["expert_margin"],
    "--expert-stage-min-share": FIELD_DOCS["expert_stage_min_share"],
    "STRATA_POLICY_STATS": "One policy line per request.",
    "STRATA_CARD_ROUTING": "Reports card-routed experts; off.",
    "STRATA_QWEN4_PLE": "Qwen4 per-layer embedding; off A/B.",
    "STRATA_QWEN4_QSA": "Qwen4 indexer: 0 off, 1 sparse.",
    "--ple-cache-mb": "Qwen4 PLE row cache in RAM, MiB.",
    "--qsa-top": "Qwen4 QSA blocks picked per layer.",
    "STRATA_SSM_A_SIGN": "Mamba A sign: normal/flipped.",
    "--attn-requant": "Experimental: requant attention.",
    "--loop-bf16": "Experimental: loop in BF16.",
    "--temperature": FIELD_DOCS["temp"],
    "--top-k": FIELD_DOCS["top_k"],
    "--top-p": FIELD_DOCS["top_p"],
    "--min-p": FIELD_DOCS["min_p"],
}

DOCS: dict[str, str] = {**FIELD_DOCS, **FLAG_DOCS}


def _lookup(name: str, key: str) -> str:
    """The documented sentence for a field key first, then a flag name."""
    for candidate in (key, name):
        text = DOCS.get(str(candidate or "")) if candidate else ""
        if text:
            return text
    return ""


def describe(name: str, key: str = "") -> str:
    """One sentence for a flag or field, never an empty string."""
    text = _lookup(name, key)
    if text:
        return text
    label = str(name or key or "this setting").strip()
    return f"{label} changes how the model runs and uses the engine default."


def is_documented(name: str, key: str = "") -> bool:
    """Whether ``describe`` returns a specific sentence, not the fallback."""
    return bool(_lookup(name, key))


__all__ = [
    "DOCS",
    "MAX_DOC_CHARS",
    "FIELD_DOCS",
    "FLAG_DOCS",
    "describe",
    "is_documented",
]
