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
    # Inkling 2: the inkling2v projector (third_party/records/llama.cpp/patches/inkling2v), in its mmproj-BF16 file
    "inkling2": {"projector": "inkling2v", "file": "mmproj-BF16.gguf", "reason": None},
    # Qwen4-35B-A3B: the Qwen3VL merger, in its mmproj-BF16 file (checked from the GGUF header)
    "qwen4": {"projector": "qwen3vl", "file": "mmproj-BF16.gguf", "reason": None},
}

# A GGUF arch inside a family that reads no pictures of its own: the engine's `sees()` is false for it.
NO_VISION_ARCHS = {
    "clover_moe": "this model has no picture path; clover_moe reads text only",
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


# The token ids each family ends a reply on beyond what its tokenizer names (a generation config's stop ids).
# Qwen4's generation config stops on both <|endoftext|> 248044 and <|im_end|> 248046.  Every other family has no
# row: its stop set stays whatever its own tokenizer says, unchanged by this table.
FAMILY_STOP_IDS = {
    "qwen4": (248044, 248046),
}


def family_stop_ids(arch, special_ids=None) -> tuple:
    """The stop token ids the family itself adds: its row, plus the ids its GGUF names.

    Empty for every family without a row (their stop set is their tokenizer's).  The GGUF's own
    `tokenizer.ggml.eos_token_id` and the generation-config ids it carries are read as well, so a file that
    names its stops keeps them; the row still carries the family's two, so neither is ever lost.
    """
    row = FAMILY_STOP_IDS.get(family(arch))
    if not row:
        return ()
    found = set(row)
    md = special_ids or {}
    for key in ("tokenizer.ggml.eos_token_id", "generation_config.eos_token_id",
                "qwen4exp.generation_config.eos_token_id"):
        value = md.get(key)
        if isinstance(value, int):
            found.add(value)
    return tuple(sorted(found))


def _same(values, text) -> dict:
    """The `off` map for a switch whose listed values all select the same mechanism text."""
    return {value: text for value in values}


# The environment switches that change a family's mechanism away from its default.  A request answered while one
# is set is logged once, naming it and its value, so an answer is never silently produced by a different
# mechanism.  `off` maps each value that changes the mechanism to what it selects; a value that does not (the
# engine's own fallback) leaves no line.
MECHANISM_SWITCHES = {
    "qwen4": (
        {"name": "HYPER_QWEN4_PLE", "default": "on",
         "off": {"0": "per-layer embedding off", "off": "per-layer embedding off"}},
        {"name": "HYPER_QWEN4_QSA", "default": "1",
         "off": {"0": "sparse indexer off, dense", "2": "mask at any length (A/B)",
                 "3": "mask kernel, dense selection (A/B)"}},
        # The wave arms below the two mechanism switches.  GR_FAST, PICK_SPLIT, SPEC_COST and MOE_PERSISTENT
        # default on, so their row names the path a disarmed value selects; BASINKV_GATHER and KV_SNAPSHOT_PACK
        # default off, so their row names the path the arming value selects.  The last four rows are a seam or a
        # skeleton in this build, and their text says so: arming one names its blocker and keeps today's path, so
        # a note here never claims a mechanism that does not run.
        {"name": "HYPER_QWEN4_GR_FAST", "default": "on",
         "off": _same(("0",), "scalar kernels, no float4 MoE sum or hc tail write")},
        {"name": "HYPER_QWEN4_PICK_SPLIT", "default": "on",
         "off": _same(("0",), "one-block argmax pick, no multi-block split")},
        {"name": "HYPER_QWEN4_SPEC_COST", "default": "on",
         "off": _same(("0", "off", "no"), "acceptance-only gear, no cost window")},
        {"name": "HYPER_QWEN4_MOE_PERSISTENT", "default": "on",
         "off": _same(("0", "off", "no", "false"),
                      "slots sequence, no persistent (k_fused) launch")},
        {"name": "HYPER_QWEN4_BASINKV_GATHER", "default": "off",
         "off": _same(("1",), "one fused host-to-slab gather a chunk (landed, A/B pending)")},
        {"name": "HYPER_QWEN4_KV_SNAPSHOT_PACK", "default": "off",
         "off": _same(("1",),
                      "rows saved without the pooled indexer padding, load expands it back bit for bit")},
        {"name": "HYPER_QWEN4_DFLASH2", "default": "off",
         "off": _same(("1",), "seam only: DFlash2 is asked at the draft seam, no loader or forward yet")},
        {"name": "HYPER_QWEN4_DMTP", "default": "off",
         "off": _same(("1",), "seam only: DMTP is asked at the draft seam, no loader or forward yet")},
        {"name": "HYPER_QWEN4_MULTI_SEG_BATCH", "default": "off",
         "off": _same(("1", "on", "yes", "true"),
                      "skeleton: no segment-aware kernel, today's per-row launches run")},
        {"name": "HYPER_QWEN4_GRAPH_SPLIT", "default": "off",
         "off": _same(("1", "on", "yes", "true"),
                      "skeleton: the router cut is not cuttable, today's single capture runs")},
        {"name": "HYPER_QWEN4_VERIFY_DEVICE_HITS", "default": "off",
         "off": _same(("1", "on", "yes", "true"),
                      "skeleton: the hit plan stays on the host, no device plan launch")},
        {"name": "HYPER_QWEN4_QSA_MULTI", "default": "off",
         "off": _same(("1",),
                      "skeleton: the long decode pair is not carried, refused by name, today's kernels run")},
    ),
}


def mechanism_note(arch, env) -> str | None:
    """One line naming the family's mechanism switches set away from their default, or None.

    None for a family with no switch rows, and for a family whose switches are all at their default.  The
    line's text is the switches and their values, in the row's order.
    """
    fam = family(arch)
    changed = []
    for sw in MECHANISM_SWITCHES.get(fam, ()):
        value = str((env or {}).get(sw["name"]) or "").strip()
        meaning = sw["off"].get(value)
        if value and value != sw["default"] and meaning:
            changed.append(f"{sw['name']}={value} ({meaning})")
    return f"{fam} mechanism: " + ", ".join(changed) if changed else None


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
    # Unsloth's recommended: temp 0.6 for coding, top_p 0.95, top_k 20; presence_penalty 0 means no penalize
    # for either existing tokens in the prompt. Thinking uses temp 1.0 (card default for reasoning mode).
    "qwen36": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
               "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}},
    "qwen36-cyber-tiel": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
              "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}},
    "qwen36-tiel36": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
               "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}},
    # Flint always reasons and has no thinking switch; Unsloth and Recursive give one set: 1.0 / 0.95 / 20.
    # The thinking set carries the 1.5 presence penalty (anti-repetition while reasoning); the instruct set is unchanged.
    "flint": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
              "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # Inkling 2 Mini: Unsloth's settings are temperature 1.0, top_p 1.0, top_k 0 (off) and min_p 0.
    # The thinking set carries the 1.5 presence penalty (anti-repetition while reasoning); the instruct set is unchanged.
    "inkling2": {"thinking": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 1.5},
                 "instruct": {"temperature": 1.0, "top_p": 1.0, "top_k": 0}},
    # Qwen4-35B-A3B: the card's thinking set, and its non-thinking set, both with the card's presence penalty.
    "qwen4": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
              "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
}


def model_card_sampling(arch, thinking) -> dict:
    """The model card's sampling for the family `arch` and the thinking state ({} for an unknown or unset family)."""
    sets = MODEL_CARD_SAMPLING.get(resolve(arch)) if arch else None
    return dict(sets["thinking" if thinking else "instruct"]) if sets else {}


def default_model_name(cfg: dict) -> str:
    """The config's "model_name", else its family's name, else qwen36's."""
    fam = resolve(cfg.get("arch"))
    return cfg.get("model_name") or (FAMILY_MODEL_NAMES.get(fam) if fam else None) or FAMILY_MODEL_NAMES["qwen36"]
