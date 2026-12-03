"""One plain sentence per flag and editor field, in ASD-STE100 style.

The engine's ``--help`` text is written for the command line and is often too
long for a table cell.  This module is the editor's own wording: one idea per
sentence, active voice, present tense, 20 words or fewer.  It covers every flag
:mod:`hyperlab.services.flags` can offer an arch, plus the editor field keys that
stand in front of a flag.  A missing entry falls back to one safe sentence so a
row is never blank.
"""

from __future__ import annotations

#: Field key or flag name -> one sentence.  The order of the two tables below
#: follows the editor's reading order so a reviewer can check it quickly.
FIELD_DOCS: dict[str, str] = {
    "name": "The launcher name in the model list and the run list.",
    "gguf": "The model file this launcher starts; the file stays shared.",
    "family": "The model family that sets the preset and the KV formats.",
    "vision": "Turns the picture encoder on or off for this launcher.",
    "mmproj": "The picture projector file that vision uses with this model.",
    "ctx": "The tokens the model can hold; a longer context uses more KV memory.",
    "kv": "The KV cache format; q8_0 and fp16 use more VRAM than q4_0.",
    "kv_whole": "Gives the attention caches the whole context at load time.",
    "kv_rotate": "Turns KV heads so q4_0 keeps more of the cache data.",
    "draft": "Runs the model's own draft block to guess the next tokens.",
    "window": "The most tokens one round can check; a longer window costs more time.",
    "lookup": "Guesses the next tokens after a repeat of the last N tokens.",
    "draft_vocab": "The draft block guesses among the first N vocabulary ids.",
    "draft_model": "A separate draft file that proposes tokens for this model.",
    "batch_mtp": "With batch, each answer checks its own draft guess.",
    "tail_skip": "Leaves out experts that a window ranks past place N.",
    "temp": "The sampling temperature; a higher value gives more varied answers.",
    "top_p": "The nucleus cut that keeps the most likely tokens.",
    "top_k": "The top-k cut that keeps only the N most likely tokens.",
    "min_p": "The minimum probability a token needs to stay in the pool.",
    "batch": "The prompt tokens read in one batch; a larger batch uses more VRAM.",
    "threads": "The CPU threads that compute the experts left out of VRAM.",
    "swaps": "Experts copied into VRAM while an answer runs.",
    "ram_experts": "The RAM held for experts outside VRAM; -1 holds all of them.",
    "port": "The server port this launcher listens on.",
    "vram_reserve": "The VRAM left free beside the expert cache for the desktop.",
    "stage_mib": "The VRAM the staging buffer holds while an answer is written.",
    "stage_read_mib": "The VRAM limit for the staging buffer during a prompt read.",
    "preserve_thinking": "Keeps an earlier turn's thinking text in the prompt.",
    "presence": "The penalty for a token that already appears in the answer.",
}

FLAG_DOCS: dict[str, str] = {
    "--max-context": FIELD_DOCS["ctx"],
    "--kv": FIELD_DOCS["kv"],
    "--kv-whole": FIELD_DOCS["kv_whole"],
    "--kv-rotate": FIELD_DOCS["kv_rotate"],
    "--threads": FIELD_DOCS["threads"],
    "--cpu-cores": "Keeps the process on whole physical CPU cores.",
    "--cpu-threads": "Keeps the process on the logical processors you name.",
    "--expert-swaps": FIELD_DOCS["swaps"],
    "--ram-experts-mib": FIELD_DOCS["ram_experts"],
    "--lock-experts": "Locks the experts outside VRAM in RAM so nothing moves them.",
    "--no-gpu-experts": "Keeps every routed expert on the CPU instead of the card.",
    "--expert-profile": "Reads expert use counts to choose the cache and writes them on exit.",
    "--vram-reserve-mib": FIELD_DOCS["vram_reserve"],
    "--vram-pool": "Claims the card's VRAM once at load and moves it between caches.",
    "--layer-split": "Places the model layers across CUDA cards, such as 20 or 20,30.",
    "--any-node": "Lets the CPU threads run on any NUMA node.",
    "--prompt-batch": FIELD_DOCS["batch"],
    "--stage-mib": FIELD_DOCS["stage_mib"],
    "--stage-ahead": "Copies experts before routing starts from N tokens, so a long prompt reads faster.",
    "--stage-read-mib": FIELD_DOCS["stage_read_mib"],
    "--phase-swap": "The VRAM the expert cache frees for a read and fills back for the answer.",
    "--cpu-share": "The share of the out-of-VRAM experts that the CPU computes at the same time.",
    "--window": FIELD_DOCS["window"],
    "--lookup": FIELD_DOCS["lookup"],
    "--no-draft": "Stops the draft block from guessing tokens ahead.",
    "--draft-model": FIELD_DOCS["draft_model"],
    "--draft-vocab": FIELD_DOCS["draft_vocab"],
    "--no-graphs": "Launches each token's kernels one by one instead of a CUDA graph.",
    "--batch": "Writes N answers together, each with its own state, and --slots is another name; when both are set --slots wins.",
    "--slots": "Another name for --batch that writes N answers together; when both are set, --slots wins.",
    "--batch-mtp": FIELD_DOCS["batch_mtp"],
    "--eos-ids": "The token ids that end a reply.",
    "--prompt-cache": "The conversation checkpoints kept, about 63 MiB each on the Qwen model.",
    "--prompt-cache-every": "Saves a conversation checkpoint every N prompt tokens.",
    "--conversation-cache-mib": "The RAM held for parked conversations so several can take turns.",
    "--conversation-cache-slots": "The most parked conversations kept at one time.",
    "--conversation-cache-min-tokens": "A conversation shorter than this many tokens is not parked.",
    "--conversation-cache-min-free-mib": "Parks a conversation only while this much RAM stays free.",
    "--pinned-session": "A session file whose conversation stays for the whole run.",
    "--tail-skip": FIELD_DOCS["tail_skip"],
    "--skip-weight": "Leaves out experts that a window weighs under a share of their weight.",
    "--cache-bias": "Adds a bias to router scores for experts already in VRAM.",
    "--attn-requant": "An experimental attention matrix format for Inkling 2, such as q5_0 or q4_0.",
    "--loop-bf16": "An experimental switch that keeps the loop controller matrices in BF16, not F32.",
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
    "FIELD_DOCS",
    "FLAG_DOCS",
    "describe",
    "is_documented",
]
