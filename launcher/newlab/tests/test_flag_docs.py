"""Every flag the registry offers has one plain, short, specific sentence."""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import flag_docs, flags  # noqa: E402

BANNED = ("simply", "powerful", "seamless", "blazing", "amazing", "best-in-class")
ARCHES = ("qwen35moe", "flint", "inkling2")


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"[.!?]+", text) if part.strip()]


def test_every_visible_flag_has_a_specific_short_sentence() -> None:
    checked = 0
    for arch in ARCHES:
        for flag in flags.visible_flags(arch):
            assert flag_docs.is_documented(flag.name, flag.field), (
                f"{arch}: {flag.name} falls back to the generic sentence"
            )
            text = flag_docs.describe(flag.name, flag.field)
            parts = sentences(text)
            assert len(parts) == 1, f"{flag.name} is more than one sentence: {text}"
            assert len(text.split()) <= 20, f"{flag.name} is too long: {text}"
            assert len(text) <= flag_docs.MAX_DOC_CHARS, (
                f"{flag.name} runs past the WHAT IT DOES cell: {text}"
            )
            lowered = text.lower()
            for word in BANNED:
                assert word not in lowered, f"{flag.name} uses {word}: {text}"
            checked += 1
    assert checked > 0


def test_every_documented_field_key_has_a_sentence() -> None:
    for key in flag_docs.FIELD_DOCS:
        text = flag_docs.describe("", key)
        assert text == flag_docs.FIELD_DOCS[key]
        assert len(sentences(text)) == 1
        assert len(text.split()) <= 20
        assert len(text) <= flag_docs.MAX_DOC_CHARS, f"{key} is too wide: {text}"


def test_a_missing_entry_gets_the_one_safe_fallback() -> None:
    text = flag_docs.describe("--not-a-real-flag")
    assert text
    assert not flag_docs.is_documented("--not-a-real-flag")
    assert len(sentences(text)) == 1
