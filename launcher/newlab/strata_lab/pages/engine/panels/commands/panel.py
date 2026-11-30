"""The exact Configure and build commands the Build action will run.

Each argv item gets its own line with a two-cell hanging indent.  A long
argument is continued at a path separator, never in the middle of a word.
"""

from __future__ import annotations

import re

from textual import events
from textual.app import ComposeResult
from textual.widgets import Static

from strata_lab import plan
from strata_lab.components import Panel

INDENT = "  "


def _split_path(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[\\/])", text) if part]


def _wrap_arg(arg: str, width: int, indent: str) -> list[str]:
    room = max(1, width - len(indent))
    if len(arg) <= room:
        return [indent + arg]
    lines: list[str] = []
    head = ""
    rest = arg
    if "=" in arg:
        head, rest = arg.split("=", 1)
        head += "="
        if len(indent) + len(head) <= width:
            lines.append(indent + head)
            rest_indent = indent
        else:
            head = ""
            rest = arg
            rest_indent = indent
    else:
        rest_indent = indent
    current = rest_indent
    for part in _split_path(rest) or [rest]:
        while len(part) > max(1, width - len(current)):
            room_now = max(1, width - len(current))
            if current.strip():
                lines.append(current)
                current = indent
                continue
            lines.append(indent + part[:room_now])
            part = part[room_now:]
        if len(current) + len(part) > width and current.strip():
            lines.append(current)
            current = indent
        current += part
    if current.strip():
        lines.append(current)
    return lines


def command_lines(argv: list[str], width: int) -> list[str]:
    if not argv:
        return ["--"]
    lines = [str(argv[0])]
    width = max(len(INDENT) + 8, width)
    for arg in argv[1:]:
        lines.extend(_wrap_arg(str(arg), width, INDENT))
    return lines


class CommandsPanel(Panel):
    def __init__(self) -> None:
        super().__init__("Commands", "One argument per line; two-cell hanging indent.")
        self.current: plan.Plan | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Static("Configure", classes="caption")
        yield Static("--", id="engine-configure", classes="command")
        yield Static("Build", classes="caption")
        yield Static("--", id="engine-build-cmd", classes="command")
        yield Static("", id="engine-command-note", classes="caption")

    def on_resize(self, event: events.Resize) -> None:
        self._render_commands()

    def set_plan(self, current: plan.Plan) -> None:
        self.current = current
        self._render_commands()

    def _width(self) -> int:
        width = self.content_size.width or self.size.width
        return width if width > 0 else 96

    def _render_commands(self) -> None:
        if self.current is None:
            return
        width = self._width()
        configure = "\n".join(command_lines(self.current.command, width))
        build = "\n".join(command_lines(self.current.build, width))
        try:
            self.query_one("#engine-configure", Static).update(configure)
            self.query_one("#engine-build-cmd", Static).update(build)
            note = ""
            if self.current.needs_vcvars:
                note = (
                    "Ninja needs the Visual Studio environment; run this from "
                    "an x64 Native Tools prompt."
                )
            self.query_one("#engine-command-note", Static).update(note)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            pass


__all__ = ["CommandsPanel", "command_lines"]
