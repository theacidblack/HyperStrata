"""One candidate list: draft files or projectors, nearest first."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab.services.models import Candidate
from .prompt import PromptScreen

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
        max-width: 100%;
        height: 70%;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    CandidateScreen .picker-title {
        color: $on-surface;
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
        Binding("backspace", "cancel", "Back"),
        Binding("enter", "use", "Use"),
        Binding("b", "browse", "Browse"),
        Binding("w", "cursor_up_local", "Up", show=False),
        Binding("s", "cursor_down_local", "Down", show=False),
        Binding("home", "cursor_first", "First", show=False, priority=True),
        Binding("end", "cursor_last", "Last", show=False, priority=True),
    ]

    def __init__(self, kind: str, candidates: list[Candidate], **kwargs) -> None:
        super().__init__(**kwargs)
        self.kind = kind
        self.candidates = candidates

    def compose(self) -> ComposeResult:
        with Vertical(classes="picker"):
            yield Static(f"{self.kind} candidates", classes="picker-title")
            yield Static(_RULE.get(self.kind, ""), classes="picker-note")
            yield DataTable(id="picker-table", zebra_stripes=False, cursor_type="row")
            yield Static("", id="picker-foot", classes="picker-foot")

    def on_mount(self) -> None:
        table = self.query_one("#picker-table", DataTable)
        # The picker is at most 92 wide, and its border and three-cell
        # padding sit outside the table.
        inner = max(40, min(92, int(self.app.size.width or 80)) - 8)
        room = max(24, inner - 8)
        file_width = max(16, room - 2 - 17 - 22)
        self._file_width = file_width
        table.add_column("", width=2)
        table.add_column("FILE", width=file_width)
        table.add_column("WHERE", width=17)
        table.add_column("NOTE", width=22)
        for index, item in enumerate(self.candidates):
            mark = "*" if item.in_use else ""
            note = "" if item.ok else item.reason
            table.add_row(
                mark,
                catalog.shorten_middle(item.label, file_width),
                catalog.shorten_middle(item.where, 17),
                catalog.shorten_middle(note, 22),
                key=str(index),
            )
        table.add_row("", "Browse for a file...", "", "", key="browse")
        if self.candidates:
            table.move_cursor(row=0)
            self._show(0)
        table.focus()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show(event.cursor_row)

    def _show(self, index: int) -> None:
        foot = self.query_one("#picker-foot", Static)
        if index == len(self.candidates):
            foot.update("enter or b opens a path box; the same gate applies")
            return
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
        if event.data_table.id == "picker-table":
            self.action_use()

    def _move(self, delta: int) -> None:
        table = self.query_one("#picker-table", DataTable)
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
        table = self.query_one("#picker-table", DataTable)
        if table.row_count:
            table.move_cursor(row=0)
            self._show(0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#picker-table", DataTable)
        if table.row_count:
            row = table.row_count - 1
            table.move_cursor(row=row)
            self._show(row)

    def action_use(self) -> None:
        table = self.query_one("#picker-table", DataTable)
        if not self.candidates or table.cursor_row < 0:
            self.dismiss(None)
            return
        index = table.cursor_row
        if index == len(self.candidates):
            self.action_browse()
            return
        if index >= len(self.candidates):
            self.dismiss(None)
            return
        item = self.candidates[index]
        if not item.ok:
            self._show(index)
            return
        self.dismiss(item.path)

    def action_browse(self) -> None:
        self.app.push_screen(
            PromptScreen(
                f"{self.kind} file",
                "",
                "Type the full path. The same family, vocabulary and size gate applies.",
            ),
            self._browse_answer,
        )

    def _browse_answer(self, path: str | None) -> None:
        if path:
            self.dismiss(path)

    def action_cancel(self) -> None:
        self.dismiss(None)
