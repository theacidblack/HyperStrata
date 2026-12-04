"""Setup folder list and the built-in browser rows (X03)."""

from __future__ import annotations

from dataclasses import dataclass

from textual.app import ComposeResult
from textual.widgets import DataTable

from hyperlab.components import Panel


@dataclass(frozen=True)
class FolderRow:
    label: str
    path: str


class FoldersPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__(
            "Folders",
            "I adds a folder, T or M types a path, Del removes one, B opens the "
            "system folder dialog, S saves the supported files as launchers.",
            **kwargs,
        )
        self.rows: list[FolderRow] = []
        self.cursor = 0
        self.mode = "folders"

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="setup-folders", cursor_type="row", zebra_stripes=False)

    def on_mount(self) -> None:
        table = self.query_one("#setup-folders", DataTable)
        table.add_columns("FOLDER", "MODE")
        self.render_rows()

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_rows(self, rows: list[FolderRow], keep: bool = False) -> None:
        self.rows = rows
        if not keep:
            self.cursor = 0
        self.render_rows()

    def render_rows(self) -> None:
        try:
            table = self.query_one("#setup-folders", DataTable)
        except Exception:  # noqa: BLE001 - a panel composes before it mounts
            return
        table.clear()
        for row in self.rows:
            table.add_row(row.label, self.mode)
        if self.rows:
            index = max(0, min(self.cursor, len(self.rows) - 1))
            table.move_cursor(row=index)
        else:
            table.add_row("no folder yet", self.mode)

    def selected(self) -> FolderRow | None:
        if not self.rows:
            return None
        return self.rows[max(0, min(self.cursor, len(self.rows) - 1))]

    def move(self, delta: int) -> bool:
        if not self.rows:
            return False
        before = self.cursor
        self.cursor = max(0, min(len(self.rows) - 1, self.cursor + delta))
        self.render_rows()
        return self.cursor != before

    def home(self) -> bool:
        if not self.rows:
            return False
        self.cursor = 0
        self.render_rows()
        return True

    def end(self) -> bool:
        if not self.rows:
            return False
        self.cursor = len(self.rows) - 1
        self.render_rows()
        return True
