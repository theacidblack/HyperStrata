"""Report grammar: CAPS section header, blank line, then aligned key/value rows.

This is the legacy lab look: two cells of gutter, a 12-cell label column and a
value at cell 16.  No borders, no backgrounds.  A value takes the rest of the
line and wraps under its own column.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Static

LABEL_WIDTH = 12


class KvRow(Horizontal):
    """One label and its value; the value wraps and keeps its whole text.

    A row is reachable with the mouse and with the cursor: one click selects
    it, a double click acts on it, and Enter acts on the selected row.
    """

    can_focus = True

    class Selected(Message):
        """One row became the selected row."""

        def __init__(self, row: "KvRow") -> None:
            super().__init__()
            self.row = row

    class Activated(Message):
        """A row was asked to do the thing it promises."""

        def __init__(self, row: "KvRow") -> None:
            super().__init__()
            self.row = row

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
    KvRow.-selected {
        background: $primary-container;
    }
    KvRow.-selected .label,
    KvRow.-selected .value {
        color: $on-primary-container;
    }
    """

    def __init__(
        self,
        label: str,
        value: object = "-",
        value_id: str | None = None,
        classes: str = "",
        action: str = "",
        **kwargs,
    ) -> None:
        super().__init__(classes=("kv " + classes).strip(), **kwargs)
        self.label = label
        self._value = value
        self._value_id = value_id
        self.row_action = action

    # --- mouse and cursor ----------------------------------------------
    def on_click(self, event) -> None:  # noqa: ANN001 - Textual click event
        if int(getattr(event, "chain", 1) or 1) >= 2:
            self.post_message(self.Activated(self))
            return
        self.select()

    def select(self) -> None:
        """Make this row the one the cursor and Enter act on."""
        parent = self.parent
        if parent is not None:
            try:
                for row in parent.query(KvRow):
                    row.remove_class("-selected")
            except Exception:  # noqa: BLE001 - a row may be leaving the tree
                pass
        self.add_class("-selected")
        try:
            self.focus()
        except Exception:  # noqa: BLE001 - focus is a convenience
            pass
        self.post_message(self.Selected(self))

    def activate(self) -> None:
        """Ask the page to do this row's action."""
        self.post_message(self.Activated(self))

    def compose(self) -> ComposeResult:
        yield Static(self.label, classes="label", markup=False)
        # A value is literal text: a path with square brackets is not markup.
        yield Static(self._value, classes="value", id=self._value_id, markup=False)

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
