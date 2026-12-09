"""One log line: a dim timestamp and a coloured level word."""

from __future__ import annotations

import re

from rich.text import Text
from textual.widgets import Static

from ...tokens import palette

_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FAIL)\b")
_TS_RE = re.compile(
    r"^(\s*(?:\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]?|\[?\d{2}:\d{2}:\d{2}\]?)\s*)"
)
# Palette role names, so a log line reads on every preset.
_LEVEL_ROLE = {
    "DEBUG": "dim",
    "INFO": "text-soft",
    "WARN": "warn",
    "WARNING": "warn",
    "ERROR": "bad",
    "CRITICAL": "bad",
    "FAIL": "bad",
}


def colour_line(line: str, theme: str = palette.DEFAULT_THEME) -> Text:
    """Dim a leading timestamp, colour only the level word, keep the rest log."""
    body = palette.colour(theme, "log")
    stamp = _TS_RE.match(line)
    prefix = stamp.group(1) if stamp else ""
    rest = line[len(prefix):]
    text = Text()
    if prefix:
        text.append(prefix, style=palette.colour(theme, "dim"))
    match = _LEVEL_RE.search(rest)
    if not match:
        text.append(rest, style=body)
        return text
    start, end = match.span()
    role = _LEVEL_ROLE.get(match.group(1), "log")
    text.append(rest[:start], style=body)
    text.append(rest[start:end], style=palette.colour(theme, role))
    text.append(rest[end:], style=body)
    return text


class LogLine(Static):
    DEFAULT_CSS = """
    LogLine {
        height: 1;
        color: $log;
    }
    """

    def __init__(self, line: str = "", theme: str = palette.DEFAULT_THEME, **kwargs) -> None:
        super().__init__(colour_line(line, theme), **kwargs)
        self.add_class("-log-line")
        self.add_class("type-code")

    def set_line(self, line: str, theme: str = palette.DEFAULT_THEME) -> None:
        self.update(colour_line(line, theme))
