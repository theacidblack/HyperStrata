"""serve/test_arch_families_penalty.py - every family's thinking set carries the anti-repetition presence penalty.

A thinking pass without it invites a repetition loop, so each of the four families must carry at least 1.5 while
thinking.  The instruct sets of Flint and Inkling 2 are unchanged by that fix, and this pins them too.
"""
from __future__ import annotations

import pytest

from serve.archs import model_card_sampling

FAMILIES = ("qwen36", "flint", "inkling2", "qwen4")


@pytest.mark.parametrize("arch", FAMILIES)
def test_thinking_set_carries_presence_penalty(arch):
    assert model_card_sampling(arch, True)["presence_penalty"] >= 1.5


def test_flint_instruct_set_unchanged():
    assert model_card_sampling("flint", False) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def test_inkling2_instruct_set_unchanged():
    assert model_card_sampling("inkling2", False) == {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
