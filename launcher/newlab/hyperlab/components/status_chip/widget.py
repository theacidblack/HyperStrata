"""A state word, colour second. Every state also says its word.

The base states are the design system's four (ok, warn, error, neutral).  The
vocabulary lives in ``services/run_feed.py``: this widget owns no second table.
It maps a word to its base state and paints that state's token, so a status
never invents a colour of its own.
"""

from __future__ import annotations

import re

from textual.widgets import Static

from ...services.run_feed import BASE_STATES, STATE_BASE, STATE_WORDS

STATES = BASE_STATES

# Compatibility names for callers that imported the vocabulary from here.
# They are the same objects as run_feed's, not a copy.
STATE_ALIASES = STATE_BASE
STATE_NAMES = STATE_WORDS

#: Runs of characters that a CSS class name cannot carry, such as a space.
_UNSAFE_CLASS = re.compile(r"[^a-z0-9_-]+")


def state_class(word: str) -> str:
    """A valid CSS class for a state word: ``no file`` -> ``-no-file``."""
    slug = _UNSAFE_CLASS.sub("-", str(word or "").strip().lower()).strip("-")
    if not slug:
        slug = "neutral"
    elif slug[0].isdigit():
        # A class may not start with a digit; the leading hyphen would not help.
        slug = f"s-{slug}"
    return f"-{slug}"


class StatusChip(Static):
    DEFAULT_CSS = """
    StatusChip {
        width: auto;
        height: 1;
        padding: 0 $space-1;
        background: $sel-bg;
        color: $on-surface;
        text-style: bold;
        transition: background $motion-highlight, color $motion-highlight;
    }
    StatusChip.-ok,
    StatusChip.-ready {
        background: $sel-bg;
        color: $ok;
    }
    StatusChip.-warn,
    StatusChip.-running,
    StatusChip.-loading {
        background: $surface-container-high;
        color: $warning;
    }
    StatusChip.-error,
    StatusChip.-failed {
        background: $error;
        color: $on-error;
    }
    StatusChip.-neutral,
    StatusChip.-idle,
    StatusChip.-blocked {
        background: $surface-container-high;
        color: $on-surface-variant;
    }
    StatusChip.-blocked {
        color: $text-disabled;
    }
    """

    def __init__(self, text: str = "", state: str = "neutral", **kwargs) -> None:
        super().__init__(text, **kwargs)
        self.state = ""
        self.word = "neutral"
        self._state_classes: set[str] = set()
        self.set_state(state)

    def set_state(self, state: str) -> None:
        word = str(state or "").strip().lower()
        if word not in STATE_ALIASES:
            word = "neutral"
        self.word = word
        self.state = STATE_ALIASES[word]
        # The word's own class keeps its identity; the base state's class is
        # what the CSS paints, so a word with no rule of its own still gets a
        # colour. Only these two change, never the whole vocabulary.
        classes = {state_class(word), state_class(self.state)}
        for name in self._state_classes - classes:
            self.remove_class(name)
        for name in classes - self._state_classes:
            self.add_class(name)
        self._state_classes = classes

    def set_text(self, text: str, state: str | None = None) -> None:
        self.update(text)
        if state is not None:
            self.set_state(state)


__all__ = ["STATES", "STATE_ALIASES", "STATE_NAMES", "StatusChip"]
