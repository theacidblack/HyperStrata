"""The Models table, as the old lab prints it.

One ready line, a CAPS column header (MODEL, FAMILY, SIZE, STATE), the rows with
a full-width selection bar, a thin rule, then the selected model's facts and its
full path.  No panel border, no section title.
"""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab.services import models as service
from hyperlab.tokens import breakpoints, palette

from hyperlab.components.report import dash_rule
from ...state import file_word
from ..model_detail.panel import DetailPanel

FAMILY_WIDTH = 10
SIZE_WIDTH = 9
STATE_WIDTH = 9
MAX_TABLE_ROWS = 30


class ModelTablePanel(Vertical):
    DEFAULT_CSS = """
    ModelTablePanel {
        height: auto;
        width: 1fr;
        background: transparent;
    }
    ModelTablePanel #models-ready,
    ModelTablePanel #models-empty-note,
    ModelTablePanel #models-note {
        height: auto;
        width: 1fr;
        padding-left: $space-2;
    }
    ModelTablePanel #models-empty,
    ModelTablePanel #models-empty-note {
        color: $on-surface-variant;
        padding-left: $space-2;
    }
    ModelTablePanel #models-empty {
        color: $on-surface;
        text-style: bold;
    }
    ModelTablePanel #models-table {
        height: auto;
        max-height: 30;
        width: 1fr;
        background: transparent;
        border: none;
    }
    ModelTablePanel #models-table > .datatable--header {
        background: transparent;
        color: $on-surface-variant;
        text-style: bold;
    }
    ModelTablePanel #models-rule {
        height: 1;
        width: 1fr;
        color: $outline-variant;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict] = []
        self.states: dict[str, service.ModelState] = {}
        self.order: list[str] = []
        self.notes: list[str] = []
        self.empty_reason = ""
        self.scan_line = ""
        self.scan_summary = ""

    def compose(self) -> ComposeResult:
        yield Static("", id="models-ready")
        yield Static("", id="models-note")
        yield DataTable(id="models-table", zebra_stripes=False, cursor_type="row")
        yield Static("No models yet.", id="models-empty")
        yield Static("O scans a folder for model files.", id="models-empty-note")
        yield Static("", id="models-rule")
        yield DetailPanel()

    @property
    def compact(self) -> bool:
        width = self.app.size.width or 0
        return width < 100

    def _table_width(self) -> int:
        width = self.content_size.width or self.size.width
        if width <= 0:
            width = (self.app.size.width or 120) - breakpoints.width_class(
                self.app.size.width or 120
            ).rail - 4
        return max(40, width)

    def _name_width(self) -> int:
        fixed = FAMILY_WIDTH + SIZE_WIDTH + STATE_WIDTH
        return max(10, self._table_width() - fixed - 2 * 4)

    def reload(self, loaded: service.LoadResult | None = None) -> None:
        if loaded is None:
            lab = getattr(self.app, "lab_paths", None)
            loaded = service.load_rows(lab)
        if loaded.notes:
            self.notes = list(loaded.notes)
        elif not loaded.first_run:
            self.notes = []
        self.rows = loaded.rows
        table = self.query_one("#models-table", DataTable)
        ready = self.query_one("#models-ready", Static)
        note = self.query_one("#models-note", Static)
        empty = self.query_one("#models-empty", Static)
        empty_note = self.query_one("#models-empty-note", Static)
        rule = self.query_one("#models-rule", Static)
        detail = self.query_one(DetailPanel)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        note.display = bool(self.scan_summary)
        note.update(self.scan_summary)

        selected_id = ""
        if table.row_count and 0 <= table.cursor_row < len(self.order):
            selected_id = self.order[table.cursor_row]
        scroll_y = int(table.scroll_y)

        table.clear(columns=True)
        if not self.rows:
            table.display = False
            rule.display = False
            ready.display = False
            empty.display = True
            empty_note.display = True
            broken = bool((loaded.load_failed or self.notes) and not self.empty_reason)
            if broken:
                name = Path(str(getattr(loaded, "path", "") or "")).name or "models.json"
                trouble = "could not be read" if loaded.load_failed else "is damaged"
                empty.update(f"the model list {name} {trouble}")
                first = self.notes[0] if self.notes else "the lab could not read it"
                empty_note.update(
                    f"{first}\n"
                    "Fix or move that file aside in the lab folder, then press O to scan a folder."
                )
                detail.display = False
                detail.clear()
                self._render_static(ready, "", theme)
                return
            detail.display = False
            detail.clear()
            folders = self._folders()
            note = "N adds a launcher; O opens Setup to scan a folder for model files."
            if folders:
                note = (
                    f"N adds a launcher; O opens Setup to rescan {folders[0]}."
                )
            if self.empty_reason:
                note = (
                    f"{self.empty_reason}\n"
                    "N adds a launcher by hand; O opens Setup to scan another folder."
                )
            empty.update("No models yet.")
            empty_note.update(note)
            self._render_static(ready, "", theme)
            return

        table.display = True
        rule.display = True
        detail.display = True
        ready.display = True
        empty.display = False
        empty_note.display = False
        self._render_static(ready, self.scan_line or self._count_line(), theme)
        table.styles.max_height = MAX_TABLE_ROWS
        table.styles.height = self._table_height(len(self.rows))
        name_width = self._name_width()
        table.add_column("MODEL", width=name_width)
        table.add_column("FAMILY", width=FAMILY_WIDTH)
        table.add_column("SIZE", width=SIZE_WIDTH)
        table.add_column("STATE", width=STATE_WIDTH)
        self.states = {}
        self.order = []
        muted = palette.colour(theme, "on-surface-variant")
        state_color = {
            "file ok": palette.colour(theme, "primary"),
            "missing": palette.colour(theme, "warning"),
            "no file": palette.colour(theme, "warning"),
            "refused": palette.colour(theme, "error"),
        }
        for row in self.rows:
            header = service.header_for(str(row.get("gguf") or ""))
            state = service.model_state(row, header)
            model_id = str(row.get("id") or "")
            self.states[model_id] = state
            self.order.append(model_id)
            # The GGUF file's own name is what tells two rows apart; the title
            # is a label the owner chose and can repeat across quants.
            file_name = Path(str(row.get("gguf") or "")).name
            title = file_name or str(row.get("name") or row.get("title") or model_id or "--")
            if self._takes_pictures(row):
                title += " +pictures"
            family = service.family_display(str(row.get("family") or "")) or ""
            word = file_word(state)
            cells = [
                Text(catalog.shorten_middle(title, name_width), no_wrap=True),
                Text(family[:FAMILY_WIDTH], style=muted),
                Text(service.size_text(row), justify="right", style=muted),
                Text(word, style=state_color.get(word, muted)),
            ]
            table.add_row(*cells, key=model_id or None)
        index = self.order.index(selected_id) if selected_id in self.order else 0
        table.move_cursor(row=index)
        if scroll_y:
            table.scroll_to(y=min(scroll_y, int(table.max_scroll_y)), animate=False)
        self._show_detail(index)
        detail.set_notes(self.notes)
        self._render_rule(rule)

    def _render_static(self, widget: Static, text: str, theme) -> None:
        widget.update(text)

    def _count_line(self) -> str:
        """The file count, and how many rows are on screen when not all are."""
        total = len(self.rows)
        ok = sum(
            1 for row in self.rows if file_word(service.model_state(row)) == "file ok"
        )
        line = f"{ok} of {total} files ok"
        visible = self._visible_rows()
        if visible and visible < total:
            line = f"{line}; showing {visible} of {total} rows"
        return line

    def _visible_rows(self) -> int:
        """The rows the table can paint now, header excluded."""
        try:
            table = self.query_one("#models-table", DataTable)
        except Exception:  # noqa: BLE001 - not mounted yet
            return 0
        height = int(table.size.height or 0)
        if height <= 1:
            height = self._table_height(len(self.rows))
        return max(0, height - 1)

    def _table_height(self, count: int) -> int:
        """The table scrolls inside the page; the detail below never leaves it."""
        try:
            page = self.screen.query_one("#page-models")
            available = int(page.size.height or 0)
        except Exception:  # noqa: BLE001 - before the first frame
            available = 0
        # The page host is the console minus the header and the two bottom rows;
        # the first frame can measure the page before the host clamps it.
        host = max(10, int(self.app.size.height or 24) - 6)
        available = min(available or host, host)
        # ready 1, rule 1, the detail's margin, then the detail: the state
        # sentence, the path (which wraps at a narrow terminal), the action
        # keys and the one legend line.
        detail = 7
        extra = 1 if self.scan_summary else 0
        room = max(3, available - (3 + detail + extra))
        return max(3, min(count + 1, room, MAX_TABLE_ROWS))

    def _render_rule(self, rule: Static) -> None:
        width = self._table_width()
        try:
            theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
            rule.update(Text(dash_rule(width), style=palette.colour(theme, "outline-variant")))
        except Exception:  # noqa: BLE001 - first frame
            rule.update(dash_rule(width))

    def on_resize(self, event: events.Resize) -> None:
        try:
            self._render_rule(self.query_one("#models-rule", Static))
            if self.rows and not self.scan_line:
                self._render_static(
                    self.query_one("#models-ready", Static),
                    self._count_line(),
                    getattr(self.app, "theme", palette.DEFAULT_THEME),
                )
        except Exception:  # noqa: BLE001 - first frame
            pass

    def set_scan_line(self, text: str) -> None:
        """Paint the ready line while a scan runs; '' restores the count."""
        self.scan_line = str(text or "")
        if not self.scan_line:
            # A scan that ended must not leave its own word on screen.  The
            # count is a fact the page owns, so it comes back at once.
            try:
                if self.rows:
                    ready = self.query_one("#models-ready", Static)
                    ready.display = True
                    self._render_static(
                        ready,
                        self._count_line(),
                        getattr(self.app, "theme", palette.DEFAULT_THEME),
                    )
                else:
                    self.reload()
            except Exception:  # noqa: BLE001 - not mounted yet
                pass
            return
        try:
            ready = self.query_one("#models-ready", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        if self.rows:
            ready.display = True
            self._render_static(
                ready, self.scan_line, getattr(self.app, "theme", palette.DEFAULT_THEME)
            )
        else:
            empty_note = self.query_one("#models-empty-note", Static)
            empty_note.display = True
            empty_note.update(self.scan_line)

    def _folders(self) -> list[str]:
        try:
            return list(service.model_roots(getattr(self.app, "lab_paths", None)))
        except Exception:  # noqa: BLE001 - a missing folder is not a crash
            return []

    @staticmethod
    def _takes_pictures(row: dict) -> bool:
        if str(row.get("variant") or "") == "vision":
            return True
        if str(row.get("id") or "").endswith("-vision"):
            return True
        return bool(row.get("vision"))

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
            self._tell_hint(None, None)
            return
        row = self.rows[index]
        state = self.states.get(str(row.get("id") or "")) or service.model_state(row)
        detail.show(row, state)
        self._tell_hint(row, state)

    def _tell_hint(self, row, state) -> None:  # noqa: ANN001 - a row and its state
        """The detail panel below the table already shows the same facts.

        The status row is left to the shell, which uses it for the scroll
        position when the table is taller than the window.
        """
        setter = getattr(self.app, "set_selection_hint", None)
        if callable(setter):
            setter("")

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id != "models-table":
            return
        self._show_detail(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Enter or a double click on the focused table opens the editor."""
        if event.data_table.id != "models-table":
            return
        row = self.current_row()
        if row is None:
            return
        page = self.screen.query_one("#page-models")
        open_editor = getattr(page, "open_editor", None)
        if callable(open_editor):
            open_editor(str(row.get("id") or ""))
