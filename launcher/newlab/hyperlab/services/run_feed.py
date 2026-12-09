"""The one state vocabulary shared by the run bar, pages and StatusChip.

A state is a word first and a colour second.  Every word a page or the run bar
can show lives here once, mapped to one of four base states; the chip paints
the base state's token and never invents a fifth hue.  Adding a word is a
one-line change in this file, and a test fails when a page uses a word that is
not here.
"""

from __future__ import annotations

#: The four base states.  Every word below resolves to exactly one of them.
BASE_STATES: tuple[str, ...] = ("ok", "warn", "error", "neutral")

#: Word -> base state.  This is the whole vocabulary; there is no second table.
STATE_BASE: dict[str, str] = {
    # ok: a thing is present, loaded or finished.
    "ok": "ok",
    "ready": "ok",
    "done": "ok",
    "loaded": "ok",
    "unloaded": "ok",
    # warn: a thing is moving, or needs a look.
    "warn": "warn",
    "running": "warn",
    "loading": "warn",
    "starting": "warn",
    "preparing": "neutral",
    "working": "warn",
    "draining": "neutral",
    "cancelling": "warn",
    "unloading": "warn",
    "stopping": "warn",
    "cancelled": "warn",
    "queued": "warn",
    "prefill": "warn",
    "answering": "warn",
    "reading": "warn",
    "generating": "warn",
    # A file problem is a warning: the row is still there and can be fixed.
    "missing": "warn",
    "no file": "warn",
    # error: a thing failed or was refused.
    "error": "error",
    "failed": "error",
    "missing file": "error",
    # neutral: nothing is running, or the state is unknown.
    "neutral": "neutral",
    "idle": "neutral",
    "stopped": "neutral",
    "blocked": "neutral",
    "not ready": "neutral",
    "recovering": "neutral",
    "unresponsive": "neutral",
}

#: Every word the chip accepts, base words first.
STATE_WORDS: tuple[str, ...] = tuple(STATE_BASE)

#: Base state -> the palette role that paints it.  A word maps to a state,
#: and the state maps to a colour: colour never carries the meaning alone.
STATE_COLOUR: dict[str, str] = {
    "ok": "ok",
    "warn": "warning",
    "error": "error",
    "neutral": "on-surface-variant",
}


def base_state(word: str) -> str:
    """The base state for a word; an unknown word is neutral, never a crash."""
    return STATE_BASE.get(str(word or "").strip().lower(), "neutral")


__all__ = [
    "BASE_STATES",
    "STATE_BASE",
    "STATE_COLOUR",
    "STATE_WORDS",
    "base_state",
]
