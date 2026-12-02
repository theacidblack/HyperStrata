"""The lab crash log (X10): one file, one sentence to the user.

A page that raises writes ``LAB_HOME/lab-error.log`` with the time, the page and
the full traceback, and the shell says one sentence.  The app stays open, so the
user can save their work or leave the screen; the file holds the detail.
"""

from __future__ import annotations

import traceback
from datetime import datetime
from pathlib import Path

from . import catalog
from .components.toast import one_line

FILE_NAME = "lab-error.log"


def crash_log_path(lab: catalog.LabPaths | None = None) -> Path:
    lab = lab or catalog.paths()
    return Path(lab.lab_home) / FILE_NAME


def crash_body(error: BaseException, page: str = "", now: datetime | None = None) -> str:
    """The block written to the log: time, page, traceback."""
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"time: {stamp}",
        f"page: {page or '(none)'}",
        f"type: {type(error).__name__}",
        f"message: {one_line(error)}",
        "traceback:",
        "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ).rstrip(),
        "",
    ]
    return "\n".join(lines)


def write_crash_log(
    error: BaseException,
    page: str = "",
    lab: catalog.LabPaths | None = None,
    now: datetime | None = None,
) -> Path | None:
    """Append one block to ``LAB_HOME/lab-error.log``; None when unwritable."""
    path = crash_log_path(lab)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(crash_body(error, page, now) + "\n")
        return path
    except OSError:
        return None


def error_sentence(error: BaseException) -> str:
    """The one sentence the user sees; no traceback, no newline."""
    text = one_line(error)
    if not text:
        text = type(error).__name__
    return f"the lab hit an error: {text}"


__all__ = [
    "FILE_NAME",
    "crash_body",
    "crash_log_path",
    "error_sentence",
    "write_crash_log",
]
