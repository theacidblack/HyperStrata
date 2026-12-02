"""A row of actions and a hint on the right."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static


class Toolbar(Horizontal):
    DEFAULT_CSS = """
    Toolbar {
        height: 3;
    }
    Toolbar .toolbar-hint {
        width: 1fr;
        content-align: right middle;
        color: $on-surface-variant;
    }
    """

    def __init__(self, hint: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.hint = hint
        self.add_class("-toolbar")

    def compose(self) -> ComposeResult:
        yield Static(self.hint, classes="toolbar-hint")

    def set_hint(self, hint: str) -> None:
        self.hint = hint
        self.query_one(".toolbar-hint", Static).update(hint)
