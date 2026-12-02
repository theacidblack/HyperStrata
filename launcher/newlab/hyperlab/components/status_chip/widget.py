"""A state word, colour second. Every state also says its word.

The base states are the design system's four (ok, warn, error, neutral).  The
running, loading, ready, failed, blocked and idle words are aliases: each one
paints with the same token as its base state, so a status never invents a
colour of its own.
"""

from __future__ import annotations

from textual.widgets import Static

STATES = ("ok", "warn", "error", "neutral")

# The words a page actually sets, and the base state that paints each one.
STATE_ALIASES: dict[str, str] = {
    "ok": "ok",
    "ready": "ok",
    "done": "ok",
    "loaded": "ok",
    "unloaded": "ok",
    "warn": "warn",
    "running": "warn",
    "loading": "warn",
    "starting": "warn",
    "working": "warn",
    "unloading": "warn",
    "cancelled": "warn",
    "error": "error",
    "failed": "error",
    "neutral": "neutral",
    "idle": "neutral",
    "stopped": "neutral",
    "blocked": "neutral",
}

# Every word the chip accepts, base words first.
STATE_NAMES: tuple[str, ...] = tuple(STATE_ALIASES)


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
        self.set_state(state)

    def set_state(self, state: str) -> None:
        word = str(state or "").strip().lower()
        if word not in STATE_ALIASES:
            word = "neutral"
        self.word = word
        self.state = STATE_ALIASES[word]
        for name in STATE_NAMES:
            self.set_class(name == word, f"-{name}")

    def set_text(self, text: str, state: str | None = None) -> None:
        self.update(text)
        if state is not None:
            self.set_state(state)


__all__ = ["STATES", "STATE_ALIASES", "STATE_NAMES", "StatusChip"]
