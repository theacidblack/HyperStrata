"""One file-state mark per row, and one sentence only when there is news.

A ready file says nothing.  The row is present, so the file is there; saying
``file ok`` on every row is a fact with no information, and it pushed the real
state words off the screen.  A file that is missing or refused carries a glyph
in front of its name, and the detail line says what to do about it.
"""

from __future__ import annotations

from hyperlab.services import models as service

FILE_WORDS = {
    "ready": "file ok",
    "missing": "missing",
    "no file": "no file",
    "not ready": "refused",
}

#: The mark a row carries when its file needs attention: (prefix, colour role).
#: ``ready`` has no mark at all.  Only ``bad`` is red; the rest is text plus a
#: glyph, so a monochrome screen still reads.
STATE_MARKS: dict[str, tuple[str, str]] = {
    "ready": ("", ""),
    "missing": ("! ", ""),
    "no file": ("! ", ""),
    "not ready": ("x ", "bad"),
}


def file_word(state: service.ModelState) -> str:
    """The file-state word for one row: 'file ok', 'missing' or 'refused'."""
    return FILE_WORDS.get(state.word, state.word)


def state_mark(state: service.ModelState) -> tuple[str, str]:
    """The glyph and colour role a row carries; empty when the file is fine."""
    return STATE_MARKS.get(state.word, ("x ", "bad"))


def state_sentence(state: service.ModelState) -> str:
    """What is wrong with the file and the one key that acts on it.

    A ready file returns nothing: the detail line is for news, not for a
    second copy of the row.
    """
    if state.word == "ready":
        return ""
    if state.word == "missing":
        return "missing: the file is not there; press p to point this launcher at a file"
    if state.word == "no file":
        return "no file: no model file is set; press p to pick one for this launcher"
    reason = str(state.reason or "").strip() or "this file cannot load"
    return f"refused: {reason}; press p to pick another file or del to remove this launcher"


__all__ = ["FILE_WORDS", "STATE_MARKS", "file_word", "state_mark", "state_sentence"]
