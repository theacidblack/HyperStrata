"""A label in twelve cells and a value that takes the rest of the row.

The value wraps under its own column; it is never shortened.  An optional note
sits after two spaces and is dimmed.  No border and no filled background: this
is a report row, not a card.

:class:`ElidedValue` is the opposite choice for a value that is a fact rather
than something to read whole (a path on Settings): it stays on one line, keeps
both ends and puts one ellipsis in the middle.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from hyperlab import catalog

LABEL_WIDTH = 12


class ElidedValue(Static):
    """A value on one line: both ends kept, one ellipsis, never a mid-word wrap.

    A long path used to break wherever the column ended (``labhom`` / ``e``),
    which reads as two values and hides the leaf.  The full text stays in
    :attr:`full_text`; only the painted line is shortened, and only to the
    width the widget really has, so a resize re-elides instead of overflowing.
    """

    def __init__(self, value: object = "", **kwargs) -> None:
        kwargs.setdefault("markup", False)
        super().__init__("", **kwargs)
        self._full_text = str(value or "")

    @property
    def full_text(self) -> str:
        return self._full_text

    def update(self, value: object) -> "ElidedValue":  # type: ignore[override]
        self._full_text = str(value or "")
        self.refresh()
        return self

    def shown_text(self) -> str:
        width = int(getattr(self.size, "width", 0) or 0)
        if width <= 0:
            return self._full_text
        return catalog.shorten_middle(self._full_text, width)

    def render(self) -> str:
        return self.shown_text()

    def on_resize(self, _event) -> None:  # noqa: ANN001 - Textual resize event
        self.refresh()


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


__all__ = ["ElidedValue", "KvRow", "LABEL_WIDTH"]
