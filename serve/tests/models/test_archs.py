"""serve/test_archs.py - the server knows exactly three model families, and every alias resolves to one."""
from __future__ import annotations

from pathlib import Path

from serve.archs import (
    ALIASES, CALL_FORMATS, FAMILIES, FAMILY_MODEL_NAMES, MODEL_CARD_SAMPLING, allowed_archs, call_format,
    default_arch, default_model_name, model_card_sampling, resolve,
)

SERVER = Path(__file__).resolve().parents[2] / "server.py"


def test_canonical_set():
    assert set(FAMILIES) == {"qwen36", "flint", "inkling2", "qwen4"}


def test_every_alias_resolves_to_a_family():
    assert set(ALIASES) == set(allowed_archs())
    for alias in allowed_archs():
        assert resolve(alias) in FAMILIES


def test_unknown_arch_resolves_to_none():
    assert resolve("llama") is None


def test_default_arch():
    assert default_arch() == "qwen35moe"
    assert resolve(default_arch()) == "qwen36"


def test_call_formats_per_family():
    assert CALL_FORMATS == {"qwen36": "function", "flint": "glm_style", "inkling2": "inkling",
                            "qwen4": "function"}
    assert call_format("qwen35moe") == "function"
    assert call_format("clover_moe") == "function"
    assert call_format("flint") == "glm_style"
    assert resolve("inkling2_loop") == "inkling2"
    assert call_format("inkling2_loop") == "inkling"
    assert call_format("llama") == "function"


def test_family_names_are_the_three():
    assert set(FAMILY_MODEL_NAMES) == set(FAMILIES)


def test_qwen_card_sets_unchanged():
    assert MODEL_CARD_SAMPLING["qwen36"]["thinking"] == {
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    # Qwen3.6's instruct set is the card's general-task set (0.6 / 0.95 / 20), with no presence penalty:
    # 0.7 / 0.8 with a 1.5 penalty is Qwen4's instruct row, not this family's.
    assert MODEL_CARD_SAMPLING["qwen36"]["instruct"] == {
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}


def test_other_families_carry_their_card_values():
    assert model_card_sampling("inkling2", False) == {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
    assert model_card_sampling("inkling2", True) == {"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                                                    "presence_penalty": 1.5}
    assert model_card_sampling("flint", False) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert model_card_sampling("flint", True) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                                 "presence_penalty": 1.5}
    assert model_card_sampling("qwen4", True) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                                  "presence_penalty": 1.5}
    assert model_card_sampling(None, True) == {}
    assert model_card_sampling("llama", True) == {}


def test_default_model_name():
    assert default_model_name({"arch": "flint"}) == FAMILY_MODEL_NAMES["flint"]
    assert default_model_name({"arch": "flint"}) != "qwen3.8-flash-next"
    assert default_model_name({"arch": "qwen35moe"}) == "qwen3.6-35b-a3b"
    assert default_model_name({"model_name": "mine", "arch": "flint"}) == "mine"
    assert default_model_name({}) == FAMILY_MODEL_NAMES["qwen36"]


def test_server_has_no_old_arch():
    assert "qwen4exp" not in SERVER.read_text(encoding="utf-8")
