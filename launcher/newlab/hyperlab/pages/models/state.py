"""One file-state word per row, and one sentence that says what to do next.

``ready`` on the row and in the run bar means the same thing: a live server.
A model file is never called ready here.  The row says what the file is, and
the detail says what to do about it, in one sentence, without a log.
"""

from __future__ import annotations

from hyperlab.services import models as service

FILE_WORDS = {
    "ready": "file ok",
    "missing": "missing",
    "no file": "no file",
    "not ready": "refused",
}


def file_word(state: service.ModelState) -> str:
    """The file-state word for one row: 'file ok', 'missing' or 'refused'."""
    return FILE_WORDS.get(state.word, state.word)


def state_sentence(state: service.ModelState) -> str:
    """What is wrong with the file and the one key that acts on it."""
    if state.word == "ready":
        return (
            "file ok: this engine can load it; its tokenizer is built on the "
            "first start"
        )
    if state.word == "missing":
        return "missing: the file is not there; press p to point this launcher at a file"
    if state.word == "no file":
        return "no file: no model file is set; press p to pick one for this launcher"
    reason = str(state.reason or "").strip() or "this file cannot load"
    return f"refused: {reason}; press p to pick another file or d to remove this launcher"


__all__ = ["FILE_WORDS", "file_word", "state_sentence"]
