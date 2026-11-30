"""Editor fields pane: grouped rows in the exact order of the UX spec."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import DataTable
from rich.text import Text

from strata_lab.components import Panel
from strata_lab.services import models as service
from strata_lab.tokens.type import tracked


class EditorFieldsPanel(Panel):
    def __init__(self) -> None:
        super().__init__("Fields", "Every value saves to the catalog.")
        self.rows: list[service.EditorRow] = []
        self.keys: list[str | None] = []

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="editor-fields", zebra_stripes=False)

    def reload(self) -> None:
        page = self.app.query_one("#page-editor")
        row = getattr(page, "model_row", None)
        table = self.query_one("#editor-fields", DataTable)
        table.clear(columns=True)
        table.add_column(tracked("FIELD"), width=26)
        table.add_column(tracked("VALUE"), width=34)
        table.add_column(tracked("STATE"), width=6)
        self.rows = service.editor_rows(row or {}) if row else []
        self.keys = []
        for item in self.rows:
            if item.group:
                table.add_row(Text(item.group, style="bold"), "", "", key=None)
                self.keys.append(None)
            value = item.value if item.ok else f"{item.value}  n/a"
            table.add_row(item.label, value, "" if item.ok else "n/a", key=item.key)
            self.keys.append(item.key if item.ok else None)
        self._focus_first()

    def _focus_first(self) -> None:
        table = self.query_one("#editor-fields", DataTable)
        if table.row_count:
            table.move_cursor(row=0)

    def select_key(self, key: str) -> None:
        table = self.query_one("#editor-fields", DataTable)
        for index, value in enumerate(self.keys):
            if value == key:
                table.move_cursor(row=index)
                return

    def current_key(self) -> str | None:
        table = self.query_one("#editor-fields", DataTable)
        if table.cursor_row < 0 or table.cursor_row >= len(self.keys):
            return None
        return self.keys[table.cursor_row]

    def current_row(self) -> service.EditorRow | None:
        key = self.current_key()
        for item in self.rows:
            if item.key == key:
                return item
        return None
