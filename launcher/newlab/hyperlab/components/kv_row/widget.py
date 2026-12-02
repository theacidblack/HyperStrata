"""A label in twelve cells and a value that takes the rest of the row.

The value wraps under its own column; it is never shortened.  An optional note
sits after two spaces and is dimmed.  No border and no filled background: this
is a report row, not a card.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

LABEL_WIDTH = 12


class KvRow(Horizontal):
    """One key/value row of the text report."""

    DEFAULT_CSS = """
    KvRow {
        height: auto;
        width: 1fr;
    }
    KvRow .label {
        width: 12;
        height: auto;
        margin-right: $space-2;
        color: $on-surface-variant;
    }
    KvRow .value {
        width: 1fr;
        height: auto;
        color: $on-surface;
        text-wrap: wrap;
    }
    KvRow .note {
        color: $on-surface-variant;
    }
    """

    def __init__(
        self,
        label: str,
        value: str = "",
        note: str = "",
        value_id: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.label = label
        self._value = value
        self._note = note
        self._value_id = value_id
        self.add_class("kv")

    def compose(self) -> ComposeResult:
        yield Static(self.label, classes="label")
        yield Static(self._text(), classes="value", id=self._value_id)

    def _text(self) -> Text:
        text = Text(str(self._value))
        if self._note:
            text.append("  ")
            text.append(str(self._note), style="dim")
        return text

    def set_value(self, value: str, note: str | None = None) -> None:
        self._value = value
        if note is not None:
            self._note = note
        self.query_one(".value", Static).update(self._text())


__all__ = ["KvRow", "LABEL_WIDTH"]
