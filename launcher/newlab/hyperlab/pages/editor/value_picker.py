"""One row's value picker: the standard, its neighbours, or a typed value.

The editor's Enter path needs one modal that explains a row and sets it three
ways: pick a known-good value, step to a neighbour of the standard, or type
one.  The facts come from :class:`hyperlab.services.flag_docs.FlagDoc`, so the
same table feeds the help line, the range and the refusal sentence.

The modal returns the chosen value as a string, or None when cancelled.
"""

from __future__ import annotations

from dataclasses import dataclass

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from hyperlab.services.flag_docs import FlagDoc
from .prompt import PromptScreen

#: The key of the last table row, the one that opens the typed box.
TYPE_ROW = "type"


@dataclass(frozen=True)
class ValueRow:
    """Everything the picker needs about one editor row."""

    label: str
    doc: FlagDoc
    current: str = ""
    step: float = 0


def _is_number(value: str) -> bool:
    try:
        float(str(value))
        return True
    except (TypeError, ValueError):
        return False


def _format(number: float, step: float) -> str:
    """A stepped value without a trailing ``.0`` when the step is whole."""
    if float(step).is_integer() and float(number).is_integer():
        return str(int(number))
    return f"{number:g}"


def candidate_values(row: ValueRow) -> list[str]:
    """The standard first, then one step up and down, then the choices.

    A value outside the recorded range is left out, so every row the picker
    offers is one the engine accepts.  The current value is kept last when it
    differs, so opening a row never hides what it holds now.
    """
    doc = row.doc
    out: list[str] = []

    def add(value: str) -> None:
        if value and value not in out:
            out.append(value)

    standard = str(doc.standard or "")
    if standard and standard != "PENDING":
        add(standard)
        if _is_number(standard) and row.step:
            base = float(standard)
            step = float(row.step) or 1.0
            for delta in (step, -step):
                value = base + delta
                if doc.minimum is not None and value < doc.minimum:
                    continue
                if doc.maximum is not None and value > doc.maximum:
                    continue
                add(_format(value, step))
    for value in doc.choices:
        add(str(value))
    current = str(row.current or "").strip()
    if current and current not in ("-", "PENDING"):
        add(current)
    return out


def check_value(row: ValueRow, text: str) -> tuple[str, str]:
    """Return ``(value, "")`` when accepted, else ``("", one sentence)``."""
    value = str(text or "").strip()
    if not value:
        return "", "type a value first"
    doc = row.doc
    if doc.choices and value not in doc.choices:
        return "", "must be one of: " + ", ".join(doc.choices)
    if doc.minimum is not None or doc.maximum is not None:
        if not _is_number(value):
            return "", "enter a number"
        number = float(value)
        if doc.minimum is not None and number < doc.minimum:
            return "", f"refused: the least is {doc.minimum:g}"
        if doc.maximum is not None and number > doc.maximum:
            return "", f"refused: the most is {doc.maximum:g}"
    return value, ""


class ValuePicker(ModalScreen[str | None]):
    """Pick, step or type one row's value; dismiss with it or None."""

    DEFAULT_CSS = """
    ValuePicker {
        align: center middle;
        background: $surface 80%;
    }
    ValuePicker .picker {
        width: 92;
        max-width: 100%;
        height: 70%;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    ValuePicker .picker-title {
        color: $on-surface;
        text-style: bold;
    }
    ValuePicker .picker-note {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    ValuePicker .picker-foot {
        color: $on-surface-variant;
    }
    ValuePicker .picker-error {
        color: $error;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("backspace", "cancel", "Back"),
        Binding("enter", "use", "Use"),
        Binding("t", "type_value", "Type"),
        Binding("w", "cursor_up_local", "Up", show=False),
        Binding("s", "cursor_down_local", "Down", show=False),
        Binding("home", "cursor_first", "First", show=False, priority=True),
        Binding("end", "cursor_last", "Last", show=False, priority=True),
    ]

    def __init__(self, row: ValueRow, **kwargs) -> None:
        super().__init__(**kwargs)
        self.row = row
        self.values = candidate_values(row)
        self.error = ""

    def compose(self) -> ComposeResult:
        with Vertical(classes="picker"):
            yield Static(self.row.label, classes="picker-title")
            yield Static(
                self.row.doc.what or "PENDING", id="value-doc", classes="picker-note"
            )
            yield Static(self._range_line(), id="value-range", classes="picker-note")
            yield DataTable(id="value-table", zebra_stripes=False, cursor_type="row")
            yield Static("", id="value-foot", classes="picker-foot")
            yield Static("", id="value-error", classes="picker-error")

    def _range_line(self) -> str:
        doc = self.row.doc
        unit = doc.unit or "text"
        if doc.minimum is not None and doc.maximum is not None:
            allowed = f"{doc.minimum:g} to {doc.maximum:g}"
        elif doc.minimum is not None:
            allowed = f"at least {doc.minimum:g}"
        elif doc.maximum is not None:
            allowed = f"at most {doc.maximum:g}"
        else:
            allowed = "no range recorded"
        standard = doc.standard or "PENDING"
        return (
            f"unit: {unit}   allowed: {allowed}   "
            f"standard: *{standard}   enter picks, t types, esc backs out"
        )

    def on_mount(self) -> None:
        table = self.query_one("#value-table", DataTable)
        # The modal is at most 92 wide, and its border and padding sit outside.
        inner = max(40, min(92, int(self.app.size.width or 80)) - 8)
        room = max(24, inner - 8)
        self._value_width = max(10, min(24, room // 3))
        self._note_width = max(10, room - 2 - self._value_width - 2)
        table.add_column("", width=2)
        table.add_column("VALUE", width=self._value_width)
        table.add_column("NOTE", width=self._note_width)
        for index, value in enumerate(self.values):
            mark = "*" if value == self.row.doc.standard else " "
            table.add_row(
                mark,
                value,
                self._note(value),
                key=str(index),
            )
        table.add_row(" ", "type a value...", "any accepted value", key=TYPE_ROW)
        if table.row_count:
            table.move_cursor(row=0)
            self._show(0)
        table.focus()

    def _note(self, value: str) -> str:
        doc = self.row.doc
        if value == doc.standard:
            return "the standard"
        if value in doc.choices:
            return doc.choices[value]
        if value == str(self.row.current or ""):
            return "in use now"
        return ""

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show(event.cursor_row)

    def _show(self, index: int) -> None:
        foot = self.query_one("#value-foot", Static)
        if index >= len(self.values):
            foot.update("enter or t opens the typed box; the same range applies")
            return
        if not self.values or index < 0:
            foot.update("")
            return
        foot.update(f"enter picks: {self.values[index]}")

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "value-table":
            self.action_use()

    def _move(self, delta: int) -> None:
        table = self.query_one("#value-table", DataTable)
        if table.row_count <= 0:
            return
        row = max(0, min(table.cursor_row + int(delta), table.row_count - 1))
        table.move_cursor(row=row)
        self._show(row)

    def action_cursor_up_local(self) -> None:
        self._move(-1)

    def action_cursor_down_local(self) -> None:
        self._move(1)

    def action_cursor_first(self) -> None:
        table = self.query_one("#value-table", DataTable)
        if table.row_count:
            table.move_cursor(row=0)
            self._show(0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#value-table", DataTable)
        if table.row_count:
            row = table.row_count - 1
            table.move_cursor(row=row)
            self._show(row)

    def action_use(self) -> None:
        table = self.query_one("#value-table", DataTable)
        index = table.cursor_row
        if index < 0 or index >= len(self.values):
            self.action_type_value()
            return
        self.accept_text(self.values[index])

    def action_type_value(self) -> None:
        """T: ask for one line, with the same gate as every other pick."""
        self.app.push_screen(
            PromptScreen(
                self.row.label,
                str(self.row.current or ""),
                f"{self.row.doc.what}  ({self._range_line()})",
                validator=lambda text: check_value(self.row, text)[1],
            ),
            self._typed_answer,
        )

    def _typed_answer(self, text: str | None) -> None:
        if text is None:
            return
        self.accept_text(text)

    def accept_text(self, text: str) -> bool:
        """Validate one value; on success dismiss with it, else show why not."""
        value, error = check_value(self.row, text)
        if error:
            self._show_error(error)
            return False
        self.dismiss(value)
        return True

    def _show_error(self, message: str) -> None:
        self.error = str(message or "")
        try:
            self.query_one("#value-error", Static).update(self.error)
        except Exception:  # noqa: BLE001 - a call before the first frame
            pass

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = [
    "TYPE_ROW",
    "ValuePicker",
    "ValueRow",
    "candidate_values",
    "check_value",
]
