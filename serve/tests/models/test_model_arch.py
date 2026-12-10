"""serve/test_model_arch.py - the run config's "arch" survives apply_settings, so the family tables stay reachable.

The launcher writes "arch" into every run config, and main() sets Service.model_arch from it, but
model_settings() returned None for a hyper config and Service.apply_settings() then overwrote the arch.  Every
family lookup that reads Service.model_arch (the model card's sampling, the mechanism note, the vision reason)
therefore saw None on hyper.  No server and no model are started here.

    python -m pytest serve/test_model_arch.py -q
"""
from __future__ import annotations

from pathlib import Path

from serve import archs
from serve.config import model_settings
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[3]
HYPER = {"exe": "hyper.exe", "arch": "qwen4exp"}      # the launcher's shape: a hyper engine and its GGUF arch


def service() -> Service:
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


def test_hyper_config_arch_survives_apply_settings():
    svc = service()
    svc.model_arch = HYPER["arch"]                    # what main() sets before apply_settings
    svc.apply_settings(model_settings(HYPER))
    assert svc.model_arch == "qwen4exp"


def test_hyper_arch_reaches_the_family_tables():
    svc = service()
    svc.apply_settings(model_settings(HYPER))
    assert svc.model_arch == "qwen4exp"
    assert archs.model_card_sampling(svc.model_arch, True) == archs.MODEL_CARD_SAMPLING["qwen4"]["thinking"]
    assert (archs.mechanism_note(svc.model_arch, {"HYPER_QWEN4_QSA": "0"})
            .startswith("qwen4 mechanism: "))
    projector, reason = archs.vision_support(svc.model_arch)
    assert "qwen3vl" in projector and "mmproj-BF16" in projector       # archs.VISION["qwen4"]
    assert reason is None


def test_hyper_model_card_sampling_is_reachable():
    svc = service()
    svc.apply_settings(model_settings({"exe": "hyper.exe", "arch": "qwen35moe"}))
    assert svc.model_arch == "qwen35moe"
    assert archs.model_card_sampling(svc.model_arch, True) == {
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}


def test_hyper_without_arch_stays_unknown():
    assert model_settings({"exe": "hyper.exe"})["model_arch"] is None


def test_non_hyper_engines_keep_their_arch_or_default():
    assert model_settings({"exe": "hyper.exe", "arch": "flint"})["model_arch"] == "flint"
    assert model_settings({"exe": "hyper.exe"})["model_arch"] is None   # hyper without arch stays unknown (test_hyper_without_arch_stays_unknown)


def test_arch_is_the_only_key_that_differs_between_engines():
    hyper = model_settings({"exe": "hyper.exe", "arch": "qwen4exp"})
    other = model_settings({"exe": "hyper.exe", "arch": "qwen4exp"})
    assert hyper["model_arch"] == other["model_arch"] == "qwen4exp"
    assert {k: v for k, v in hyper.items() if k != "model_arch"} == \
        {k: v for k, v in other.items() if k != "model_arch"}
