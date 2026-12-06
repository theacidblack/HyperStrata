"""Report grammar: CAPS section header, then aligned key/value rows.

This is the legacy lab look: two cells of gutter, a 12-cell label column, a
two-cell marker and a value at cell 19.  No borders, no backgrounds.  A value
takes the rest of the line and wraps under its own column.

The marker tells the owner what the row does before Enter is pressed:

* blank for a fact (a path, a size, a timestamp);
* ``[x]`` / ``[ ]`` for a toggle;
* ``>`` for a row that opens something;
* ``!`` for a row that changes or deletes data and asks first.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Static

LABEL_WIDTH = 12
KINDS = ("info", "toggle", "action", "choice", "danger")


def marker_text(kind: str, on: bool | None = None) -> str:
    if kind == "toggle":
        return "[x]" if on else "[ ]"
    if kind == "action":
        return ">"
    if kind == "choice":
        return "~"
    if kind == "danger":
        return "!"
    return ""


class KvRow(Horizontal):
    """One label, its value, and a separate note column.

    The value is the setting alone, so it reads without a key name in the
    sentence.  The note holds what is true about it (its shipped default,
    where it is stored, whether it changed since load) in its own column.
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
        background: transparent;
    }
    KvRow .marker {
        width: 3;
        height: auto;
        margin-right: $space-1;
        color: $on-surface-variant;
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
    KvRow .hint {
        width: 1fr;
        height: auto;
        margin-left: $space-2;
        color: $on-surface-variant;
        text-wrap: wrap;
    }
    KvRow.-kind-toggle .marker {
        color: $on-surface-variant;
    }
    KvRow.-kind-toggle.-on .marker {
        color: $success;
        text-style: bold;
    }
    KvRow.-kind-action .marker,
    KvRow.-kind-choice .marker {
        color: $primary;
        text-style: bold;
    }
    KvRow.-kind-danger .marker {
        color: $error;
        text-style: bold;
    }
    /* The cursor is one tinted row across the whole grid, so it is never
       mistaken for hover or for a second selection.  The marker word still
       carries the row's meaning; the fill only says "you are here". */
    KvRow.-selected {
        background: $sel-bg;
    }
    KvRow.-selected .label,
    KvRow.-selected .value,
    KvRow.-selected .hint,
    KvRow.-selected .marker {
        color: $primary;
    }
    KvRow.-selected .value {
        text-style: bold;
    }
    """

    def __init__(
        self,
        label: str,
        value: object = "-",
        value_id: str | None = None,
        classes: str = "",
        action: str = "",
        note: object = "",
        kind: str = "info",
        on: bool | None = None,
        **kwargs,
    ) -> None:
        self._kind = kind if kind in KINDS else "info"
        self._on = on
        super().__init__(classes=("kv " + classes).strip(), **kwargs)
        self.add_class(f"-kind-{self._kind}")
        if self._kind == "toggle" and self._on:
            self.add_class("-on")
        self.label = label
        self._value = value
        self._value_id = value_id
        self._note = note
        self.row_action = action

    # --- mouse and cursor ----------------------------------------------
    def on_click(self, event) -> None:  # noqa: ANN001 - Textual click event
        if int(getattr(event, "chain", 1) or 1) >= 2:
            self.post_message(self.Activated(self))
            return
        self.select()

    def select(self) -> None:
        """Make this row the one the cursor and Enter act on."""
        # Settings draws six panels.  Clearing only the row's own parent left a
        # previous panel's row selected, so two rows looked chosen at once.
        try:
            for row in self.screen.query(KvRow):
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
        yield Static(
            marker_text(self._kind, self._on), classes="marker", markup=False
        )
        yield Static(self.label, classes="label", markup=False)
        # A value is literal text: a path with square brackets is not markup.
        yield Static(self._value, classes="value", id=self._value_id, markup=False)
        hint = Static(self._note, classes="hint", markup=False)
        hint.display = bool(str(self._note or "").strip())
        yield hint

    # --- state ----------------------------------------------------------
    def _paint_marker(self) -> None:
        try:
            widget = self.query_one(".marker", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        widget.update(marker_text(self._kind, self._on))

    def set_kind(self, kind: str, on: bool | None = None) -> None:
        """Set the row's affordance and repaint its marker."""
        chosen = kind if kind in KINDS else "info"
        try:
            self.remove_class(f"-kind-{self._kind}")
            self.remove_class("-on")
        except Exception:  # noqa: BLE001 - a row may not be mounted
            pass
        self._kind = chosen
        self._on = on
        try:
            self.add_class(f"-kind-{chosen}")
            if chosen == "toggle" and on:
                self.add_class("-on")
        except Exception:  # noqa: BLE001 - a row may not be mounted
            pass
        self._paint_marker()

    def set_value(self, value: object, note: object | None = None) -> None:
        self._value = value
        if note is not None:
            self._note = note
        try:
            self.query_one(".value", Static).update(value)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass
        try:
            hint = self.query_one(".hint", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        if note is None:
            return
        text = str(note or "")
        hint.update(text)
        hint.display = bool(text.strip())

    def set_note(self, note: object) -> None:
        """The note column alone: defaults, where it is stored, changed since load."""
        self._note = note
        try:
            hint = self.query_one(".hint", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        text = str(note or "")
        hint.update(text)
        hint.display = bool(text.strip())

    @property
    def value(self) -> object:
        return self._value

    @property
    def note(self) -> object:
        return self._note

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def is_on(self) -> bool | None:
        return self._on

    def search_text(self) -> str:
        """Every word this row shows, lowercased, for the Settings find box."""
        return " ".join(
            part
            for part in (
                str(self.label),
                str(self._value),
                str(self._note),
                self._kind,
                str(self._value_id or ""),
            )
            if part
        ).lower()


class Section(Vertical):
    """A CAPS header followed directly by the rows the page gives it.

    ``category`` lets the Settings workspace show one group at a time.  A
    section with no category is always shown.
    """

    DEFAULT_CSS = """
    Section {
        height: auto;
        width: 1fr;
        margin-top: $space-1;
    }
    Section .section {
        height: 1;
        padding-left: $space-2;
        margin-top: 0;
        margin-bottom: 0;
        color: $on-surface;
        text-style: bold;
    }
    Section .section-body {
        height: auto;
        width: 1fr;
    }
    """

    def __init__(
        self, title: str, category: str = "", classes: str = "", **kwargs
    ) -> None:
        super().__init__(classes=("section-block " + classes).strip(), **kwargs)
        self.title = title
        self.category = category

    def header(self):
        head = Static(self.title.upper(), classes="section")
        # base.tcss gives the shared ``.section`` class a top margin; within a
        # Settings group the section widget already owns that gap, so the head
        # itself must not add a second blank line.
        head.styles.margin = 0
        yield head

    def compose(self) -> ComposeResult:
        yield from self.header()

    def body(self) -> "Section":
        return self


def hint_line(key: str, text: str, tail: str = ""):
    """A gutter line whose key is bold and whose words are muted."""
    from rich.text import Text

    line = Text("  ")
    line.append(key, style="bold")
    line.append(" " + text)
    if tail:
        line.append("   " + tail, style="dim")
    return line


__all__ = ["KINDS", "KvRow", "LABEL_WIDTH", "Section", "hint_line", "marker_text"]
