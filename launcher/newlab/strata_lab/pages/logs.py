"""Logs page: read-only tail of the newest log file.  r reloads."""

from __future__ import annotations

import re

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import RichLog, Static

from .. import catalog
from ..theme import ERROR, ON_SURFACE_VARIANT, OUTLINE, PRIMARY

_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FAIL)\b")
_TS_RE = re.compile(
    r"^(\s*(?:\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]?|\[?\d{2}:\d{2}:\d{2}\]?)\s*)"
)
_LEVEL_STYLE = {
    "DEBUG": ON_SURFACE_VARIANT,
    "INFO": PRIMARY,
    "WARN": PRIMARY,
    "WARNING": PRIMARY,
    "ERROR": ERROR,
    "CRITICAL": ERROR,
    "FAIL": ERROR,
}


def colour_line(line: str) -> Text:
    """Dim a leading timestamp, colour only the level word, keep the rest muted."""
    stamp = _TS_RE.match(line)
    prefix = stamp.group(1) if stamp else ""
    rest = line[len(prefix):]
    text = Text()
    if prefix:
        text.append(prefix, style=OUTLINE)
    match = _LEVEL_RE.search(rest)
    if not match:
        text.append(rest, style=ON_SURFACE_VARIANT)
        return text
    start, end = match.span()
    text.append(rest[:start], style=ON_SURFACE_VARIANT)
    text.append(rest[start:end], style=_LEVEL_STYLE.get(match.group(1), ON_SURFACE_VARIANT))
    text.append(rest[end:], style=ON_SURFACE_VARIANT)
    return text


class LogsPage(Vertical):
    PAGE_NAME = "Logs"
    BINDINGS = [Binding("r", "reload_log", "Reload")]

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Logs", classes="title")
            yield Static("", id="logs-status", classes="subtitle")
        yield RichLog(id="logs-view", highlight=False, markup=False, wrap=False)

    def on_mount(self) -> None:
        self.reload()

    def action_reload_log(self) -> None:
        self.reload()

    def reload(self) -> None:
        path = catalog.newest_log()
        body = catalog.tail_text(path, max_lines=200)
        lines = body.splitlines()
        self.query_one("#logs-status", Static).update(
            f"{path.name} - last {len(lines)} lines" if path else "no log file in LAB_HOME/logs"
        )
        view = self.query_one("#logs-view", RichLog)
        view.clear()
        for line in lines:
            view.write(colour_line(line))
