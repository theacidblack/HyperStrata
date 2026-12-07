"""Text for the Server page's own surfaces: the request row and the footer.

The Server page is an inference surface, not a log view.  It paints one record
per finished request, with fixed cells so a rate going from ``9`` to ``100``
never moves the column beside it.  This module is the only place that decides
how such a record reads; ``inference.py`` decides what the record holds.

Colour is a role, never a value.  Prefill is the screen's accent, decode is the
second neutral accent, a slow answer turns the warning role and adds the word
``SLOW``, a failed request turns the error role and says ``FAILED``.  Metadata
is dim.  Every role name below is a theme token, checked at import.

The body keeps the caller's width: a long value is cut once with one ellipsis,
and nothing wraps except the footer's own note.  A request at a narrow width is
two short rows (what came in, how fast) rather than one clipped one.
"""

from __future__ import annotations

import re

from rich.text import Text

from ...tokens import palette

ELLIPSIS = "\u2026"
DOT = " \u00b7 "
ARROW = " \u2192 "

STAMP_WIDTH = 8
KIND_WIDTH = 6
WIDE_MIN = 96

# Fixed cells of the wide row; the header uses the same numbers.
CELLS: tuple[tuple[str, str, int, str], ...] = (
    # (name, header, width, align)
    ("prompt", "PROMPT", 11, "right"),
    ("prefill", "PREFILL", 10, "right"),
    ("output", "OUTPUT", 9, "right"),
    ("decode", "DECODE", 10, "right"),
    ("total", "TOTAL", 7, "right"),
    ("cache", "CACHE", 5, "right"),
    ("drafts", "DRAFTS", 8, "right"),
    ("stop", "STOP", 11, "left"),
)
WIDE_CELLS = ("prompt", "prefill", "output", "decode", "total", "cache")
DRAFT_MIN = 170
STOP_MIN = 190

_ROLE = {
    "prefill": "accent",
    "decode": "accent2",
    "slow": "warn",
    "error": "bad",
    "ok": "ok",
    "meta": "dim",
    "text": "text",
    "soft": "text-soft",
}
assert set(_ROLE.values()) <= set(palette.ROLE_NAMES), _ROLE

_SLOW_RE = re.compile(r"^\s*$")


def role(name: str) -> str:
    """The theme role for one semantic part of a row."""
    return _ROLE.get(name, "text")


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


def rate_text(value: float | None) -> str:
    """A rate the way the engine prints it: 1,989 not 1989.0.

    One formatter lives in ``services.live``; this is its optional-value view.
    """
    if value is None:
        return ""
    from hyperlab.services.live import rate_text as one_rate

    return one_rate(float(value))


def count_text(value: int | None) -> str:
    return "" if value is None else f"{int(value):,}"


def seconds_text(milliseconds: float | None) -> str:
    """A duration in one unit: 714 ms as ``0.7 s``, 7,169 ms as ``7.2 s``."""
    if milliseconds is None:
        return ""
    return f"{milliseconds / 1000:.1f} s"


def percent_text(value: float | None) -> str:
    return "" if value is None else f"{value:.0f}%"


def _cell(value: str, width: int, align: str) -> str:
    return f"{value:>{width}}" if align == "right" else f"{value:<{width}}"


def _append(text: Text, value: str, width: int, align: str, theme: str,
            style: str = "text") -> None:
    text.append(_cell(value, width, align), style=palette.colour(theme, role(style)))


def column_names(width: int | None) -> list[str]:
    """The cells a wide row carries at this width, in column order."""
    names = ["prompt", "prefill", "output", "decode", "total", "cache"]
    if width is None or width >= DRAFT_MIN:
        names.append("drafts")
    return names


def request_header(theme: str, width: int | None = None) -> Text:
    """The column names over a wide request row; None of it is a value."""
    cells = {name: (header, cell, align) for name, header, cell, align in CELLS}
    text = Text()
    text.append(f"{'TIME':>{STAMP_WIDTH}}  ", style=palette.colour(theme, "dim"))
    text.append(f"{'KIND':<{KIND_WIDTH}}", style=palette.colour(theme, "dim"))
    for name in column_names(width):
        _header, cell, _align = cells[name]
        text.append(" ")
        text.append(f"{_header:>{cell}}", style=palette.colour(theme, "dim"))
    if width is not None and len(text.plain) > width:
        text.truncate(width, overflow="ellipsis")
    return text


def _wide_cells(request, width: int | None) -> list[str]:
    """The cells shown at this width, in column order."""
    names = column_names(width)
    if width is not None and width >= STOP_MIN and getattr(request, "stop", ""):
        names.append("stop")
    return names


def _wide_values(request, slow: bool) -> dict[str, tuple[str, str]]:
    """One (value, style) pair per cell name."""
    drafts = (
        f"{count_text(request.drafts_ok)}/{count_text(request.drafts_all)}"
        if getattr(request, "drafts_all", 0)
        else "not measured"
    )
    decode_style = "slow" if slow else "decode"
    decode = rate_text(request.decode) + " t/s"
    if slow:
        decode += " SLOW"
    return {
        "prompt": (f"{count_text(request.prompt)} tok", "text"),
        "prefill": (rate_text(request.prefill) + " t/s", "prefill"),
        "output": (f"{count_text(request.output)} tok", "text"),
        "decode": (decode, decode_style),
        "total": (seconds_text(request.total_ms), "soft"),
        "cache": (percent_text(request.cache_percent), "soft"),
        "drafts": (drafts, "soft" if request.drafts_all else "meta"),
        "stop": (getattr(request, "stop", "") or "not measured", "soft"),
    }


def request_text(
    request,
    theme: str = palette.DEFAULT_THEME,
    width: int | None = None,
    slow: bool = False,
) -> list[Text]:
    """One request: a fixed wide row, or two short rows at a narrow width."""
    stamp = f"{str(getattr(request, 'at', '') or ''):>{STAMP_WIDTH}}  "
    kind = str(getattr(request, "kind", "") or "req").upper()[:KIND_WIDTH]
    failed = str(getattr(request, "stop", "") or "").lower() in ("error", "failed")
    if width is not None and width >= WIDE_MIN:
        text = Text()
        text.append(stamp, style=palette.colour(theme, "dim"))
        text.append(
            f"{kind:<{KIND_WIDTH}}",
            style=palette.colour(theme, "bad" if failed else "text-soft"),
        )
        values = _wide_values(request, slow)
        cells = {name: (header, cell, align) for name, header, cell, align in CELLS}
        for name in _wide_cells(request, width):
            _header, cell, align = cells[name]
            value, style = values[name]
            text.append(" ")
            _append(text, value, cell, align, theme, style)
        if width is not None and len(text.plain) > width:
            text.truncate(width, overflow="ellipsis")
        return [text]

    # Narrow: what came in on one row, how fast on the next; nothing is cut
    # before the reader has seen the two numbers that matter.
    head = Text()
    head.append(stamp, style=palette.colour(theme, "dim"))
    head.append(
        f"{kind:<{KIND_WIDTH}}",
        style=palette.colour(theme, "bad" if failed else "text-soft"),
    )
    head.append(f"{count_text(request.prompt)} in", style=palette.colour(theme, "text"))
    head.append(DOT, style=palette.colour(theme, "dim"))
    head.append(f"{count_text(request.output)} out", style=palette.colour(theme, "text"))
    head.append(DOT, style=palette.colour(theme, "dim"))
    head.append(seconds_text(request.total_ms), style=palette.colour(theme, "text-soft"))
    if getattr(request, "drafts_all", 0):
        head.append(DOT, style=palette.colour(theme, "dim"))
        head.append(
            f"drafts {count_text(request.drafts_ok)}/{count_text(request.drafts_all)}",
            style=palette.colour(theme, "text-soft"),
        )
    speed = Text()
    speed.append(" " * (STAMP_WIDTH + 1 + KIND_WIDTH), style="")
    speed.append("prefill ", style=palette.colour(theme, "dim"))
    speed.append(rate_text(request.prefill) + " t/s", style=palette.colour(theme, "accent"))
    speed.append(DOT, style=palette.colour(theme, "dim"))
    speed.append("decode ", style=palette.colour(theme, "dim"))
    speed.append(
        rate_text(request.decode) + " t/s",
        style=palette.colour(theme, "slow" if slow else "decode"),
    )
    if slow:
        speed.append(" SLOW", style=palette.colour(theme, "warn"))
    speed.append(DOT, style=palette.colour(theme, "dim"))
    speed.append("cache ", style=palette.colour(theme, "dim"))
    speed.append(percent_text(request.cache_percent), style=palette.colour(theme, "text-soft"))
    if width is not None:
        head.truncate(width, overflow="ellipsis")
        speed.truncate(width, overflow="ellipsis")
    return [head, speed]


def event_text(event, theme: str = palette.DEFAULT_THEME,
               width: int | None = None) -> Text:
    """One lifecycle or error row: the time, the one word, then the sentence."""
    word = str(getattr(event, "word", "") or "NOTE").upper()
    failed = word in ("FAILED", "ERROR")
    role_name = "bad" if failed else "ok"
    text = Text()
    stamp = str(getattr(event, "at", "") or "")
    if stamp:
        text.append(f"{stamp:>{STAMP_WIDTH}}  ", style=palette.colour(theme, "dim"))
    else:
        text.append(" " * (STAMP_WIDTH + 2), style="")
    text.append(f"{word:<{KIND_WIDTH}}", style=palette.colour(theme, role_name))
    text.append(" ")
    body = str(getattr(event, "text", "") or "")
    if width is not None:
        body = clip(body, max(1, width - STAMP_WIDTH - 3 - KIND_WIDTH))
    text.append(body, style=palette.colour(theme, "text-soft" if not failed else "bad"))
    return text


def footer_note(
    following: bool,
    paused_text: str = "",
    theme: str = palette.DEFAULT_THEME,
    detail: str = "",
    frozen: bool = False,
) -> Text:
    """The strip under the stream: following, paused, or the end of a run."""
    text = Text()
    if frozen and not paused_text:
        text.append("end of the recorded run", style=palette.colour(theme, "dim"))
        if detail:
            text.append("   " + detail, style=palette.colour(theme, "bad"))
        return text
    if following:
        text.append("> ", style=palette.colour(theme, "accent"))
        text.append("newest", style=palette.colour(theme, "accent"))
        text.append("   following the end", style=palette.colour(theme, "dim"))
        if detail:
            text.append("   " + detail, style=palette.colour(theme, "bad"))
        return text
    text.append(paused_text or "paused; f follows the newest request",
                style=palette.colour(theme, "dim"))
    if detail:
        text.append("   " + detail, style=palette.colour(theme, "bad"))
    return text


__all__ = [
    "ARROW",
    "CELLS",
    "DOT",
    "ELLIPSIS",
    "KIND_WIDTH",
    "STAMP_WIDTH",
    "WIDE_CELLS",
    "WIDE_MIN",
    "clip",
    "count_text",
    "event_text",
    "footer_note",
    "percent_text",
    "rate_text",
    "request_header",
    "request_text",
    "role",
    "seconds_text",
]
