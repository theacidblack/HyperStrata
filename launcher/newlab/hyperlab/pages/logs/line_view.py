"""One streaming log row: a quiet clock, a fixed kind word, then the message.

Four kinds cover the load, ready and error states: ``info``, ``load``,
``ready`` and ``error``.  Each kind owns one palette role, so the marker reads
the same in every theme and colour is never used as decoration.  A request or
chat line carries no kind word of its own - the gutter stays for states a
reader acts on - but its body keeps the request role and its numbers are
painted.  The clock is always eight cells wide and the marker is always five,
so a row never shifts sideways as the log grows.

The body keeps its own width: a long line is cut once, with one ellipsis, at
the caller's width.  Nothing wraps into a second row.
"""

from __future__ import annotations

import re

from rich.text import Text

from ...tokens import palette

KINDS: tuple[str, ...] = ("info", "load", "ready", "error")
KIND_WIDTH = 5
STAMP_WIDTH = 8
GUTTER_WIDTH = 2
ELLIPSIS = "\u2026"

# A kind is data, not decoration.  Every role here is a theme token.
KIND_ROLE = {
    "info": "text-soft",
    "load": "accent",
    "ready": "ok",
    "error": "bad",
}

# The body is the quiet part; a request row is the one a reader scans for.
BODY_ROLE = {
    "info": "text-soft",
    "load": "log",
    "ready": "log",
    "error": "log",
}

# Every kind must name a real theme role: an unknown role resolves to an
# empty style, which used to leave one marker silently unpainted.
assert set(KIND_ROLE.values()) <= set(palette.ROLE_NAMES), KIND_ROLE
assert set(BODY_ROLE.values()) <= set(palette.ROLE_NAMES), BODY_ROLE

_TS_RE = re.compile(
    r"^\s*\[?(?:\d{4}-\d{2}-\d{2}[ T])?(\d{2}:\d{2}:\d{2})(?:[.,]\d+)?\]?\s*"
)
_ERROR_RE = re.compile(
    r"\b(error|critical|fatal|fail|failed|failure|traceback|refused|rejected)\b"
    r"|out of memory|could not|did not|cannot"
)
_READY_RE = re.compile(
    r"^\s*ready\b|ready:\s+http|server is up|listening on|READY\s"
)
_LOAD_RE = re.compile(
    r"^\s*load\b|loading the model|reading the model|reading the weights"
    r"|loaded in|\bwarm(ing|ed)?\b|\b\d+%\s*\("
)
_CHAT_RE = re.compile(
    r"^\s*(read|think|answer|write|done|req|chat)\b"
    r"|^\s*\[hyper\]|reading the prompt|generated in|prompt \d+ tokens"
)
_HYPER_RE = re.compile(r"^\[hyper\]")
# One number, kept whole: a comma inside a grouped count (20,932) belongs to
# the number, never a boundary, so it is painted as one run and not "20" + "932".
_HYPER_NUMBER_RE = re.compile(
    r"(?<![\w.:/,-])(\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\d+(?:\.\d+)?%?)(?=(?:t/s|s)?(?![\w.:/,-]))"
)
_TRACEBACK_START_RE = re.compile(r"traceback \(most recent call last\)", re.IGNORECASE)


def clip(text: object, width: int) -> str:
    """One line at most ``width`` cells, cut once with an ellipsis."""
    value = str(text or "")
    if width <= 0:
        return ""
    if len(value) <= width:
        return value
    if width == 1:
        return ELLIPSIS
    return value[: width - 1] + ELLIPSIS


def kind_of(line: str) -> str:
    """The one kind word a line carries; error wins, info is the fallback.

    A request or chat line has no kind of its own: it reads as ``info`` in the
    gutter, while ``is_request`` still gives its body the request treatment.
    """
    text = str(line or "")
    if _ERROR_RE.search(text.lower()):
        return "error"
    if _READY_RE.search(text):
        return "ready"
    if _LOAD_RE.search(text):
        return "load"
    return "info"


def is_request(line: str) -> bool:
    """True for a request or chat line: the body a reader scans for."""
    return bool(_CHAT_RE.search(str(line or "")))


def split_stamp(line: str) -> tuple[str, str]:
    """``HH:MM:SS`` and the rest, or an empty clock and the whole line."""
    text = str(line or "")
    match = _TS_RE.match(text)
    if not match:
        return "", text
    return match.group(1), text[match.end():]


def traceback_rows(
    lines, active: bool = False
) -> tuple[list[bool], bool]:
    """Which rows continue a traceback, and whether one is still open.

    A traceback runs from its ``Traceback (most recent call last):`` line to
    the next blank line; every row between is part of the error chain, so it
    is painted as error even when the row itself carries no keyword.
    """
    mask: list[bool] = []
    for line in lines:
        text = str(line or "")
        if _TRACEBACK_START_RE.search(text):
            active = True
        elif active and not text.strip():
            active = False
        mask.append(active)
    return mask, active


def _append_body(
    text: Text, body: str, theme: str, *, numbers: bool = False, role: str = "log"
) -> None:
    """A [hyper] row: the gutter muted, the leading word bold, every number the accent."""
    style = palette.colour(theme, role)
    if _HYPER_RE.match(body):
        text.append("[hyper]", style=palette.colour(theme, "muted"))
        rest = body[len("[hyper]"):]
    elif numbers:
        rest = body
    else:
        text.append(body, style=style)
        return
    pos = 0
    for match in _HYPER_NUMBER_RE.finditer(rest):
        if match.start() > pos:
            text.append(rest[pos:match.start()], style=style)
        text.append(match.group(1), style=palette.colour(theme, "accent"))
        pos = match.end()
    if pos < len(rest):
        text.append(rest[pos:], style=style)


def line_text(
    line: str,
    theme: str = palette.DEFAULT_THEME,
    *,
    newest: bool = False,
    width: int | None = None,
    kind: str | None = None,
) -> Text:
    """One row: gutter, clock, kind word, message.  Stable widths throughout."""
    stamp, rest = split_stamp(line)
    resolved = kind if kind in KIND_ROLE else kind_of(rest)
    request = is_request(rest)
    body_source = rest.lstrip()
    gutter = "> " if newest else " " * GUTTER_WIDTH
    clock = f"{stamp:>{STAMP_WIDTH}}  " if stamp else ""
    marker = f"{resolved.upper():<{KIND_WIDTH}} "
    prefix = gutter + clock + marker
    body = clip(body_source, width - len(prefix)) if width is not None else body_source

    text = Text()
    if newest:
        text.append(gutter, style=palette.colour(theme, "accent"))
    else:
        text.append(gutter)
    text.append(clock, style=palette.colour(theme, "dim"))
    text.append(
        f"{resolved.upper():<{KIND_WIDTH}}",
        style=palette.colour(theme, KIND_ROLE[resolved]),
    )
    text.append(" ")
    _append_body(
        text,
        body,
        theme,
        numbers=request,
        role="text" if request and resolved == "info" else BODY_ROLE[resolved],
    )
    return text


def newest_note(
    following: bool,
    paused_text: str = "",
    theme: str = palette.DEFAULT_THEME,
    detail: str = "",
) -> Text:
    """The bottom strip: the newest line is here, and follow is easy to read."""
    text = Text()
    if following:
        text.append("> ", style=palette.colour(theme, "accent"))
        text.append("newest", style=palette.colour(theme, "accent"))
        if detail:
            text.append("   " + detail, style=palette.colour(theme, "dim"))
        text.append("   following the end", style=palette.colour(theme, "dim"))
    else:
        note = paused_text or "paused; f resumes"
        if detail:
            note = detail + "   " + note
        text.append(note, style=palette.colour(theme, "dim"))
    return text


__all__ = [
    "ELLIPSIS",
    "GUTTER_WIDTH",
    "KINDS",
    "KIND_ROLE",
    "KIND_WIDTH",
    "STAMP_WIDTH",
    "clip",
    "is_request",
    "kind_of",
    "line_text",
    "newest_note",
    "split_stamp",
    "traceback_rows",
]
