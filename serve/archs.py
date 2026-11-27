"""serve/archs.py - the model architectures this server knows, and what each family's card recommends.

A run config's "arch" is the GGUF architecture.  Several GGUF names map to one canonical family, so the rest of the
server resolves every architecture through `resolve()` before it looks anything up.
"""
from __future__ import annotations

FAMILIES = ("qwen36", "flint", "inkling2")

ALIASES = {
    "qwen35moe": "qwen36",
    "clover_moe": "qwen36",
    "tiel36": "qwen36",
    "flint": "flint",
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2",
}


def resolve(arch):
    """The canonical family for a GGUF architecture, or None when it is not one of ours."""
    return ALIASES.get(arch)


def family(arch):
    """The canonical family for a GGUF architecture or one of the family names itself (None when unknown)."""
    return arch if arch in FAMILIES else resolve(arch)


def allowed_archs():
    return tuple(ALIASES)


def default_arch():
    return "qwen35moe"


# The picture projector each family has.  A family with no projector reads text only: no mmproj file
# exists for its architecture, and a request that carries a picture is refused with the reason here.
VISION = {
    # Qwen3.6 and its distills (Cyber-Tiel): the Qwen3VL projector in the model's mmproj-Q8_0 file
    "qwen36": {"projector": "qwen3vl", "file": "mmproj-Q8_0.gguf", "reason": None},
    # Flint: no projector exists for the architecture (llama.cpp's mtmd has no Flint type); text only
    "flint": {"projector": None, "file": None,
              "reason": "this model has no picture projector; Flint reads text only"},
    # Inkling 2: the inkling2v projector (tools/vision/patch-inkling2v), in its mmproj-BF16 file
    "inkling2": {"projector": "inkling2v", "file": "mmproj-BF16.gguf", "reason": None},
}


def vision_support(arch):
    """(the family's picture projector, None) or (None, the reason it has none) for a GGUF architecture.

    ("qwen3vl (mmproj-Q8_0.gguf)", None) for Qwen3.6 and its distills, ("inkling2v (mmproj-BF16.gguf)",
    None) for Inkling 2, and (None, reason) for Flint, which reads text only.  An unknown architecture
    gets (None, reason) too: nothing promises it a picture path.
    """
    fam = family(arch)
    if fam is None:
        return None, f"this model's architecture has no picture projector ({arch})"
    projector, file, reason = VISION[fam]["projector"], VISION[fam]["file"], VISION[fam]["reason"]
    return (f"{projector} ({file})", None) if projector else (None, reason)


# how each family writes a tool call (serve/frontend.py's OutputParser)
CALL_FORMATS = {"qwen36": "function", "flint": "glm_style", "inkling2": "inkling"}


def call_format(arch):
    """The tool-call format for a GGUF architecture; the plain <function=...> form for an unknown one."""
    return CALL_FORMATS.get(resolve(arch), "function")


# the API's model name per family when the config names none
FAMILY_MODEL_NAMES = {
    "qwen36": "qwen3.6-35b-a3b",
    "flint": "flint-40b-a2.5b",
    "inkling2": "inkling-2-mini",
}


# The sampling each model card recommends ("Best Practices"), used when neither the request, the Chat settings nor the
# run config's `sampling` block says otherwise.  Greedy is only for a request or config that asks for temperature 0.
# min_p 0, repetition_penalty 1 and presence_penalty 0 are the engine's own "off", so they are not listed.
MODEL_CARD_SAMPLING = {
    # Qwen3.6-35B-A3B: the general-task sets (the card's precise-coding set is temperature 0.6, presence_penalty 0)
    "qwen36": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
               "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # no model-card values are recorded for these families yet, so the request/config value wins
    "flint": {},
    "inkling2": {},
}


def model_card_sampling(arch, thinking) -> dict:
    """The model card's sampling for the family `arch` and the thinking state ({} for an unknown or unset family)."""
    sets = MODEL_CARD_SAMPLING.get(resolve(arch)) if arch else None
    return dict(sets["thinking" if thinking else "instruct"]) if sets else {}


def default_model_name(cfg: dict) -> str:
    """The config's "model_name", else its family's name, else qwen36's."""
    fam = resolve(cfg.get("arch"))
    return cfg.get("model_name") or (FAMILY_MODEL_NAMES.get(fam) if fam else None) or FAMILY_MODEL_NAMES["qwen36"]
