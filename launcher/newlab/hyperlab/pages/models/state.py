"""One state word per row, and one sentence only when there is news.

The table's STATE column always carries a word, because colour never carries
the state alone.  The detail sentence under the table says nothing for a ready
file: the row is present, so the file is there, and a second ``file ok`` pushed
the useful facts off the screen.  A file that is missing or refused keeps that
word in the table and gets one sentence with the key that fixes it.
"""

from __future__ import annotations

from hyperlab.services import models as service
from hyperlab.services.run_feed import STATE_COLOUR, base_state

#: Presentation only: the canonical word -> the short label the table shows.
#: The vocabulary and its meaning live in ``services/run_feed.py``; this map
#: never adds a word or a state, it only shortens one for the column.
STATE_LABELS: dict[str, str] = {
    "ready": "file ok",
    "reading": "reading",
    "missing": "missing",
    "missing file": "missing",
    "no file": "no file",
    "not ready": "refused",
}

#: Presentation only: a word -> the palette role that paints it.  The base
#: state (and so the meaning) still comes from run_feed; this only chooses the
#: shade for a file problem, which is a warning rather than a hard error.
STATE_ROLES: dict[str, str] = {
    "ready": "muted",
    "reading": "muted",
    "missing": "warn",
    "no file": "warn",
    "not ready": "bad",
}


def state_word(state: service.ModelState) -> str:
    """The short state column word: ready, missing, no file or refused."""
    return STATE_LABELS.get(str(state.word or "").strip().lower(), "refused")


def state_role(state: service.ModelState) -> str:
    """The palette role for the state word; a word carries the meaning."""
    word = str(state.word or "").strip().lower()
    return STATE_ROLES.get(word) or STATE_COLOUR.get(base_state(word), "error")


def state_sentence(state: service.ModelState) -> str:
    """What is wrong with the file and the one key that acts on it.

    A ready file returns nothing: the detail line is for news, not for a
    second copy of the row.
    """
    if state.word == "ready":
        return ""
    if state.word == "reading":
        return ""
    if state.word == "missing":
        return "missing: the file is not there; press p to point this launcher at a file"
    if state.word == "no file":
        return "no file: no model file is set; press p to pick one for this launcher"
    reason = str(state.reason or "").strip() or "this file cannot load"
    return f"refused: {reason}; press p to pick another file or del to remove this launcher"


__all__ = [
    "STATE_LABELS",
    "STATE_ROLES",
    "state_role",
    "state_sentence",
    "state_word",
]
