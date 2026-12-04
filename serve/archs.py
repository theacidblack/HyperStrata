"""serve/archs.py - the model architectures this server knows, and what each family's card recommends.

A run config's "arch" is the GGUF architecture.  Several GGUF names map to one canonical family, so the rest of the
server resolves every architecture through `resolve()` before it looks anything up.
"""
from __future__ import annotations

FAMILIES = ("qwen36", "flint", "inkling2", "qwen4")

ALIASES = {
    "qwen35moe": "qwen36",
    "clover_moe": "qwen36",
    "tiel36": "qwen36",
    "flint": "flint",
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2",
    "qwen4exp": "qwen4",
}


def resolve(arch):
    """The canonical family for a GGUF architecture or a family name, or None when it is not one of ours."""
    if arch in FAMILIES:
        return arch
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
    # Qwen4-35B-A3B: this port is text only; no projector is wired for its architecture yet
    "qwen4": {"projector": None, "file": None,
              "reason": "this model has no picture path; qwen4exp reads text only"},
}

# A GGUF arch inside a family that reads no pictures of its own: the engine's `sees()` is false for it.
NO_VISION_ARCHS = {
    "clover_moe": "this model has no picture path; clover_moe reads text only",
    "qwen4exp": "this model has no picture path; qwen4exp reads text only",
}


def vision_support(arch):
    """(the family's picture projector, None) or (None, the reason it has none) for a GGUF architecture.

    ("qwen3vl (mmproj-Q8_0.gguf)", None) for Qwen3.6 and its distills, ("inkling2v (mmproj-BF16.gguf)",
    None) for Inkling 2, (None, reason) for Flint and Clover, which read text only.  An unknown architecture
    gets (None, reason) too: nothing promises it a picture path.
    """
    fam = family(arch)
    if fam is None:
        return None, f"this model's architecture has no picture projector ({arch})"
    if arch in NO_VISION_ARCHS:
        return None, NO_VISION_ARCHS[arch]
    projector, file, reason = VISION[fam]["projector"], VISION[fam]["file"], VISION[fam]["reason"]
    return (f"{projector} ({file})", None) if projector else (None, reason)


# how each family writes a tool call (serve/frontend.py's OutputParser)
CALL_FORMATS = {"qwen36": "function", "flint": "glm_style", "inkling2": "inkling", "qwen4": "function"}


def call_format(arch):
    """The tool-call format for a GGUF architecture; the plain <function=...> form for an unknown one."""
    return CALL_FORMATS.get(resolve(arch), "function")


# Whether a family has no fallback chat template of its own.  The bundled serve/chat_template.jinja is Qwen's,
# so it may stand in for a Qwen model only.  A family marked True here has no Qwen-style fallback: when neither
# its GGUF nor its tokenizer pack carries a native template, the start is refused instead of silently rendering
# the request with another model's turns.
NATIVE_TEMPLATE = {"qwen36": False, "flint": True, "inkling2": True, "qwen4": False}


def needs_native_template(arch) -> bool:
    """Whether the family has no Qwen-style fallback template, so a missing native template is an error.

    True for Flint and Inkling 2: their missing template is refused, never replaced with
    serve/chat_template.jinja.  False for Qwen3.6 and its distills (the bundled template stands in), and
    False for an unknown architecture, which keeps the old fallback for it.
    """
    return NATIVE_TEMPLATE.get(family(arch), False)


# the API's model name per family when the config names none
FAMILY_MODEL_NAMES = {
    "qwen36": "qwen3.6-35b-a3b",
    "flint": "flint-40b-a2.5b",
    "inkling2": "inkling-2-mini",
    "qwen4": "qwen4-35b-a3b",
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
    "qwen4": {},
}


def model_card_sampling(arch, thinking) -> dict:
    """The model card's sampling for the family `arch` and the thinking state ({} for an unknown or unset family)."""
    sets = MODEL_CARD_SAMPLING.get(resolve(arch)) if arch else None
    return dict(sets["thinking" if thinking else "instruct"]) if sets else {}


def default_model_name(cfg: dict) -> str:
    """The config's "model_name", else its family's name, else qwen36's."""
    fam = resolve(cfg.get("arch"))
    return cfg.get("model_name") or (FAMILY_MODEL_NAMES.get(fam) if fam else None) or FAMILY_MODEL_NAMES["qwen36"]
