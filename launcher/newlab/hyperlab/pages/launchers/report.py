"""Report grammar: CAPS section header, blank line, then aligned key/value rows.

This is the legacy lab look: two cells of gutter, a 12-cell label column and a
value at cell 16.  No borders, no backgrounds.  A value takes the rest of the
line and wraps under its own column.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

LABEL_WIDTH = 12


class KvRow(Horizontal):
    """One label and its value; the value wraps and keeps its whole text."""

    DEFAULT_CSS = """
    KvRow {
        height: auto;
        width: 1fr;
        padding-left: $space-2;
    }
    KvRow .label {
        width: 12;
        margin-right: $space-2;
        color: $on-surface-variant;
    }
    KvRow .value {
        width: 1fr;
        height: auto;
        color: $on-surface;
        text-wrap: wrap;
    }
    """

    def __init__(
        self,
        label: str,
        value: object = "-",
        value_id: str | None = None,
        classes: str = "",
        **kwargs,
    ) -> None:
        super().__init__(classes=("kv " + classes).strip(), **kwargs)
        self.label = label
        self._value = value
        self._value_id = value_id

    def compose(self) -> ComposeResult:
        yield Static(self.label, classes="label")
        yield Static(self._value, classes="value", id=self._value_id)

    def set_value(self, value: object) -> None:
        self._value = value
        try:
            self.query_one(".value", Static).update(value)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    @property
    def value(self) -> object:
        return self._value


class Section(Vertical):
    """A CAPS header, one blank line, then the rows the page gives it."""

    DEFAULT_CSS = """
    Section {
        height: auto;
        width: 1fr;
        margin-bottom: $space-1;
    }
    Section .section {
        height: 1;
        padding-left: $space-2;
        color: $on-surface;
        text-style: bold;
    }
    Section .section-gap {
        height: 1;
    }
    Section .section-body {
        height: auto;
        width: 1fr;
    }
    """

    def __init__(self, title: str, classes: str = "", **kwargs) -> None:
        super().__init__(classes=("section-block " + classes).strip(), **kwargs)
        self.title = title

    def header(self):
        yield Static(self.title.upper(), classes="section")
        yield Static("", classes="section-gap")

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Vertical(classes="section-body")

    def body(self) -> Vertical:
        return self.query_one(".section-body", Vertical)


def hint_line(key: str, text: str, tail: str = ""):
    """A gutter line whose key is bold and whose words are muted."""
    from rich.text import Text

    line = Text("  ")
    line.append(key, style="bold")
    line.append(" " + text)
    if tail:
        line.append("   " + tail, style="dim")
    return line


__all__ = ["KvRow", "LABEL_WIDTH", "Section", "hint_line"]
