"""One candidate list: draft files or projectors, nearest first."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from strata_lab.services.models import Candidate

_RULE = {
    "draft": "a drafter is a small model, never a second copy; the family and vocabulary must match",
    "mmproj": "projectors near this model, best first; the one in use is marked *",
}


class CandidateScreen(ModalScreen[str | None]):
    DEFAULT_CSS = """
    CandidateScreen {
        align: center middle;
        background: $surface 80%;
    }
    CandidateScreen .picker {
        width: 92;
        height: 70%;
        background: $surface-container-high;
        border: $shape-hard $primary;
        padding: $space-2 $space-3;
    }
    CandidateScreen .picker-title {
        color: $primary;
        text-style: bold;
    }
    CandidateScreen .picker-note {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    CandidateScreen .picker-foot {
        color: $on-surface-variant;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("enter", "use", "Use"),
    ]

    def __init__(self, kind: str, candidates: list[Candidate], **kwargs) -> None:
        super().__init__(**kwargs)
        self.kind = kind
        self.candidates = candidates

    def compose(self) -> ComposeResult:
        with Vertical(classes="picker"):
            yield Static(f"{self.kind} candidates", classes="picker-title")
            yield Static(_RULE.get(self.kind, ""), classes="picker-note")
            yield DataTable(id="picker-table", zebra_stripes=False)
            yield Static("", id="picker-foot", classes="picker-foot")

    def on_mount(self) -> None:
        table = self.query_one("#picker-table", DataTable)
        table.add_column("", width=2)
        table.add_column("FILE", width=52)
        table.add_column("WHERE", width=17)
        table.add_column("NOTE", width=22)
        for index, item in enumerate(self.candidates):
            mark = "*" if item.in_use else ""
            note = "" if item.ok else item.reason
            table.add_row(mark, item.label, item.where, note, key=str(index))
        if self.candidates:
            table.move_cursor(row=0)
            self._show(0)
        table.focus()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show(event.cursor_row)

    def _show(self, index: int) -> None:
        foot = self.query_one("#picker-foot", Static)
        if not self.candidates or index < 0 or index >= len(self.candidates):
            foot.update("")
            return
        item = self.candidates[index]
        if item.in_use:
            foot.update(f"in use:     {item.path}")
        elif item.ok:
            foot.update(f"enter uses: {item.path}")
        else:
            foot.update(f"refused:    {item.reason}")

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_use()

    def action_use(self) -> None:
        table = self.query_one("#picker-table", DataTable)
        if not self.candidates or table.cursor_row < 0:
            self.dismiss(None)
            return
        index = table.cursor_row
        if index >= len(self.candidates):
            self.dismiss(None)
            return
        item = self.candidates[index]
        if not item.ok:
            self._show(index)
            return
        self.dismiss(item.path)

    def action_cancel(self) -> None:
        self.dismiss(None)
