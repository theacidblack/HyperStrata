"""StatusChip: a state word paints, even when the word has a space.

``services/run_feed.py`` owns words such as ``no file`` and ``not ready``.
A CSS class cannot carry a space, so the chip maps the word to a safe class
and keeps the base state's class for the colour. These tests fail on the old
behaviour, where ``-no file`` raised ``BadIdentifier`` and the app never started.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.components.status_chip import StatusChip  # noqa: E402

# A CSS class name: an optional hyphen, then a letter or underscore, then
# letters, digits, _ or -. A space is never valid.
VALID_CLASS = re.compile(r"^-?[A-Za-z_][A-Za-z0-9_-]*$")


def test_a_spaced_word_constructs_and_renders() -> None:
    for word, base, expected in (
        ("no file", "warn", "-no-file"),
        ("not ready", "neutral", "-not-ready"),
    ):
        chip = StatusChip(word.upper(), word)
        # Constructing already proved the class name is valid.
        assert str(chip.render()) == word.upper()
        assert chip.word == word
        assert chip.state == base
        assert chip.has_class(expected)
        assert chip.has_class(f"-{base}")
        for name in chip.classes:
            assert " " not in name
            assert VALID_CLASS.match(name), name


def test_an_unknown_word_falls_back_to_neutral() -> None:
    chip = StatusChip("?", "what ever")
    assert chip.state == "neutral"
    assert chip.has_class("-neutral")


def test_a_normal_word_keeps_its_documented_class() -> None:
    chip = StatusChip("READY", "ready")
    assert chip.has_class("-ready")
    assert chip.has_class("-ok")
    assert not chip.has_class("-running")


def test_set_state_replaces_the_previous_class() -> None:
    chip = StatusChip("READY", "ready")
    chip.set_state("running")
    assert chip.has_class("-running")
    assert chip.has_class("-warn")
    assert not chip.has_class("-ready")
    assert not chip.has_class("-ok")
