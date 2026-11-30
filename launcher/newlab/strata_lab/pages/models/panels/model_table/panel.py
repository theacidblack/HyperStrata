"""The Models table. The selected model sits in its own panel below it."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import DataTable, Static

from strata_lab import catalog
from strata_lab.components import EmptyState, Panel
from strata_lab.services import models as service
from strata_lab.tokens import breakpoints, palette

from ..model_detail.panel import DetailPanel

FAMILY_WIDTH = 8
QUANT_WIDTH = 10
SIZE_WIDTH = 7
STATE_WIDTH = 8
COMPACT_COLUMNS = 100


class ModelTablePanel(Panel):
    DEFAULT_CSS = """
    ModelTablePanel {
        height: 1fr;
    }
    ModelTablePanel #models-table {
        height: 1fr;
        max-height: 100%;
    }
    ModelTablePanel .panel-gap {
        height: 1;
    }
    """

    def __init__(self) -> None:
        super().__init__("Table", "One row per model file.")
        self.rows: list[dict] = []
        self.states: dict[str, service.ModelState] = {}
        self.order: list[str] = []

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="models-table", zebra_stripes=False)
        with Vertical(classes="empty-wrap", id="models-empty"):
            yield EmptyState("a model folder to list it here.", "Add")
        yield Static("", classes="panel-gap")
        yield DetailPanel()

    @property
    def compact(self) -> bool:
        width = self.app.size.width or 0
        return width < COMPACT_COLUMNS

    def _name_width(self, columns: int) -> int:
        width = self.size.width or (self.app.size.width - breakpoints.width_class(
            self.app.size.width or 120
        ).rail - 4)
        if width <= 0:
            width = 60
        fixed = 0 if self.compact else FAMILY_WIDTH + QUANT_WIDTH
        fixed += SIZE_WIDTH + STATE_WIDTH
        room = width - 6 - fixed - 2 * columns
        return max(12, room)

    def reload(self) -> None:
        lab = getattr(self.app, "lab_paths", None)
        loaded = service.load_rows(lab)
        self.rows = loaded.rows
        table = self.query_one("#models-table", DataTable)
        empty = self.query_one("#models-empty", Vertical)
        detail = self.query_one(DetailPanel)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)

        table.clear(columns=True)
        table.show_header = bool(self.rows)
        if not self.rows:
            table.display = False
            empty.display = True
            detail.clear()
            detail.set_notes(loaded.notes)
            return

        empty.display = False
        table.display = True
        table.styles.height = "1fr"
        table.styles.max_height = "100%"
        table.styles.min_height = 0
        columns = 3 if self.compact else 5
        table.add_column("NAME", width=self._name_width(columns))
        if not self.compact:
            table.add_column("FAMILY", width=FAMILY_WIDTH)
            table.add_column("QUANT", width=QUANT_WIDTH)
        table.add_column("SIZE", width=SIZE_WIDTH)
        table.add_column("STATE", width=STATE_WIDTH)
        quant_style = (
            f"bold {palette.colour(theme, 'on-primary-container')} "
            f"on {palette.colour(theme, 'primary-container')}"
        )
        state_style = {
            "ready": palette.colour(theme, "primary"),
            "missing": palette.colour(theme, "error"),
            "no file": palette.colour(theme, "on-surface-variant"),
            "not ready": palette.colour(theme, "error"),
        }
        name_width = self._name_width(columns)
        self.states = {}
        self.order = []
        for row in self.rows:
            header = service.header_for(str(row.get("gguf") or ""))
            state = service.model_state(row, header)
            model_id = str(row.get("id") or "")
            self.states[model_id] = state
            self.order.append(model_id)
            quant = str(row.get("quant") or service.quant_from_name(str(row.get("name") or "")))
            name = catalog.shorten_middle(str(row.get("name") or row.get("id") or "--"), name_width)
            cells = [Text(name, no_wrap=True)]
            if not self.compact:
                cells.append(Text(service.family_display(str(row.get("family") or "")) or "--"))
                cells.append(Text(f" {quant or '--'} ", style=quant_style))
            cells.append(Text(service.size_text(row), justify="right"))
            cells.append(Text(state.word, style=state_style.get(state.word, "")))
            table.add_row(*cells, key=model_id or None)
        self._show_detail(0)
        detail.set_notes(loaded.notes)

    def current_row(self) -> dict | None:
        table = self.query_one("#models-table", DataTable)
        if not self.order or table.cursor_row < 0 or table.cursor_row >= len(self.order):
            return None
        model_id = self.order[table.cursor_row]
        for row in self.rows:
            if str(row.get("id") or "") == model_id:
                return row
        return None

    def _show_detail(self, index: int) -> None:
        detail = self.query_one(DetailPanel)
        if not self.rows or index < 0 or index >= len(self.rows):
            detail.show(None)
            return
        row = self.rows[index]
        state = self.states.get(str(row.get("id") or "")) or service.model_state(row)
        detail.show(row, state)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id != "models-table":
            return
        self._show_detail(event.cursor_row)
