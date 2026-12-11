"""The Models table: name, quant, size, context and one state word.

The model's own name is the row's identity, so two launchers over the same file
stay apart.  The file name and full path belong to the detail block, under the
table.  A state is always a word in the STATE column (ready, missing, no file,
refused); colour only reinforces it, never carries it alone.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.coordinate import Coordinate
from textual.widgets import DataTable, Static

from hyperlab.services import discovery
from hyperlab.services import models as service
from hyperlab.tokens import breakpoints, palette

from ...state import state_role, state_word
from ..model_detail.panel import DetailPanel

NAME_CAP = 44
QUANT_CAP = 9
MAX_TABLE_ROWS = 30


def _shorten_tail(text: str, width: int) -> str:
    """Cut a label to ``width`` with one tail ellipsis.

    A word boundary is preferred when it is near the cut; a label never ends
    in the middle of a word if a whole word fits.
    """
    text = str(text or "")
    if width <= 0 or len(text) <= width:
        return text
    cut = text[: max(1, width - 1)]
    space = cut.rfind(" ")
    if space > 0 and space >= width - 7:
        cut = cut[:space]
    return cut.rstrip() + "\u2026"


class ModelTablePanel(Vertical):
    DEFAULT_CSS = """
    ModelTablePanel {
        height: auto;
        width: 1fr;
        min-width: 0;
        background: transparent;
    }
    ModelTablePanel #models-ready,
    ModelTablePanel #models-empty-note,
    ModelTablePanel #models-note {
        height: auto;
        width: 1fr;
        padding-left: 1;
    }
    ModelTablePanel #models-empty,
    ModelTablePanel #models-empty-note {
        color: $on-surface-variant;
        padding-left: 1;
    }
    ModelTablePanel #models-empty {
        color: $on-surface;
        text-style: bold;
    }
    ModelTablePanel #models-table {
        height: auto;
        max-height: 30;
        width: 1fr;
        min-width: 0;
        background: transparent;
        border: none;
    }
    ModelTablePanel #models-table > .datatable--header {
        background: transparent;
        color: $on-surface-variant;
        text-style: bold;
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
        self._signature: tuple | None = None
        self._loaded: service.LoadResult | None = None
        self._reading = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="models-ready")
        yield Static("", id="models-note")
        yield DataTable(id="models-table", zebra_stripes=False, cursor_type="row")
        yield Static("No models yet.", id="models-empty")
        yield Static("O scans a folder for model files.", id="models-empty-note")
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

    def _display_names(self) -> list[str]:
        """One name per row, disambiguated when two launchers share a name.

        The launcher name is the identity.  Two rows over the same file can
        still carry the same name (the catalog allows it), so a repeated name
        takes its folder on the end.  The row stays distinguishable at a
        glance without showing the whole path.
        """
        base: list[str] = []
        for row in self.rows:
            name = str(row.get("name") or row.get("title") or "").strip()
            if not name:
                name = Path(str(row.get("gguf") or "")).stem or str(row.get("id") or "")
            base.append(name)
        counts = Counter(base)
        out: list[str] = []
        for row, name in zip(self.rows, base):
            if counts[name] > 1:
                name = self._distinguish(row, name)
            out.append(name)
        return out

    @staticmethod
    def _distinguish(row: dict, name: str) -> str:
        gguf = str(row.get("gguf") or "")
        parent = Path(gguf).parent.name if gguf else ""
        if parent and parent.lower() not in name.lower():
            return f"{name} - {parent}"
        tail = str(row.get("id") or "")[-6:]
        return f"{name} - {tail}" if tail else name

    def _column_widths(
        self, names: list[str], quants: list[str], sizes: list[str],
        contexts: list[str], states: list[str],
    ) -> tuple[int, int, int, int, int]:
        """Name, quant, size, context and state, from content with caps.

        The meta columns are fixed by their widest real value, so every row
        reads as one grid; the name takes whatever is left.
        """
        # DataTable pads each cell by one cell on each side; five columns cost
        # ten cells.  Two more are kept spare for the vertical scrollbar, so a
        # long list never clips the STATE word.
        available = self._table_width() - 12
        quant_w = min(
            QUANT_CAP + 2,
            max(len("QUANT") + 2, max([len(q) for q in quants] or [0]) + 2),
        )
        size_w = max(len("SIZE") + 2, max([len(s) for s in sizes] or [0]) + 2, 8)
        ctx_w = max(len("CTX") + 2, max([len(c) for c in contexts] or [0]) + 2, 6)
        state_w = max(len("STATE") + 2, max([len(s) for s in states] or [0]) + 2, 7)
        fixed = quant_w + size_w + ctx_w + state_w
        name_w = min(
            NAME_CAP + 2,
            max([len(name) for name in names] or [8]) + 2,
            max(12, available - fixed),
        )
        return name_w, quant_w, size_w, ctx_w, state_w

    @staticmethod
    def _rows_cells(
        name: str, quant: str, size: str, ctx: str, word: str,
        name_w: int, theme: str, role: str, muted: str,
        updated: bool = False, group: str = "",
    ) -> list[Text]:
        """The five cells of one row, aligned with the header.

        ``updated`` marks a launcher an engine update auto-resolved this
        load: a green ``*`` after the name, shown once per resolution.
        ``group`` is the engine group tag prefixed to the name when the
        list spans several engines, so launchers read as engine sections.
        """
        name_cell = Text("", no_wrap=True)
        if group:
            name_cell.append(f"{group} ", style="bold " + muted)
        name_cell.append(_shorten_tail(name, max(8, name_w - 2)))
        if updated:
            name_cell.append(" *", style="green")
        return [
            name_cell,
            Text((quant or "-")[: QUANT_CAP], style=muted),
            Text(size, justify="right", style=muted),
            Text(ctx, style=muted),
            Text(word, style=palette.colour(theme, role)),
        ]

    def reload(self, loaded: service.LoadResult | None = None) -> None:
        if loaded is None:
            lab = getattr(self.app, "lab_paths", None)
            loaded = service.load_rows(lab)
        if loaded.notes:
            self.notes = list(loaded.notes)
        elif not loaded.first_run:
            self.notes = []
        self.rows = loaded.rows
        self._loaded = loaded
        self._paint(loaded)
        self._prefetch_headers()

    def _paint(self, loaded: service.LoadResult) -> None:
        table = self.query_one("#models-table", DataTable)
        ready = self.query_one("#models-ready", Static)
        note = self.query_one("#models-note", Static)
        empty = self.query_one("#models-empty", Static)
        empty_note = self.query_one("#models-empty-note", Static)
        detail = self.query_one(DetailPanel)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        note.display = bool(self.scan_summary)
        note.update(self.scan_summary)

        selected_id = ""
        cursor_model = self._model_index_for_table_row(table.cursor_row)
        if cursor_model is not None and 0 <= cursor_model < len(self.order):
            selected_id = self.order[cursor_model]
        scroll_y = int(table.scroll_y)

        if not self.rows:
            self._signature = None
            table.clear(columns=True)
            table.display = False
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
                    "Press O to repair it and scan a folder for model files."
                )
                detail.display = False
                detail.clear()
                self._render_static(ready, "", theme)
                return
            detail.display = False
            detail.clear()
            folders = self._folders()
            note_text = "N adds a launcher; O opens Setup to scan a folder for model files."
            if folders:
                note_text = f"N adds a launcher; O rescans {folders[0]}."
            if self.empty_reason:
                note_text = (
                    f"{self.empty_reason}\n"
                    "N adds a launcher by hand; O opens Setup to scan another folder."
                )
            empty.update("No models yet.")
            empty_note.update(note_text)
            self._render_static(ready, "", theme)
            return

        table.display = True
        detail.display = True
        ready.display = True
        empty.display = False
        empty_note.display = False
        self._render_static(ready, self.scan_line or self._count_line(), theme)
        table.styles.max_height = MAX_TABLE_ROWS
        table.styles.height = self._table_height(len(self.rows))
        names = self._display_names()
        muted = palette.colour(theme, "on-surface-variant")
        self.states = {}
        self.order = []
        rows_cells: list[list[Text]] = []
        quants: list[str] = []
        sizes: list[str] = []
        contexts: list[str] = []
        words: list[str] = []
        for row, name in zip(self.rows, names):
            gguf = str(row.get("gguf") or "")
            header = discovery.cached_header(gguf) if gguf else None
            if gguf and header is None:
                # The UI thread paints what the cache holds; a worker reads
                # the rest and repaints when it is done.  A missing file or a
                # refused arch is already known and keeps its exact word.
                state = service.quick_state(row)
                if state is None:
                    state = service.ModelState("reading", "reading its GGUF header")
            else:
                state = service.model_state(row, header)
            model_id = str(row.get("id") or "")
            self.states[model_id] = state
            self.order.append(model_id)
            quant = str(row.get("quant") or (header.quant_name if header else "") or "").strip()
            size = service.size_text(row)
            ctx = service.context_label(row.get("ctx"))
            word = state_word(state)
            role = state_role(state)
            quants.append(quant)
            sizes.append(size)
            contexts.append(ctx)
            words.append(word)
            rows_cells.append([quant, size, ctx, word, role])
        name_w, quant_w, size_w, ctx_w, state_w = self._column_widths(
            names, quants, sizes, contexts, words
        )
        # Grouped by engine, visibly: rows arrive sorted by engine group
        # (catalog order) and each name cell carries its group tag, so the
        # list reads as engine sections without disturbing cursor math.
        # A group header ROW would desync every cursor->model mapping.
        groups = self._group_labels()
        multi_group = len(set(groups)) > 1
        signature = (tuple(self.order), (name_w, quant_w, size_w, ctx_w, state_w), tuple(groups))
        if signature != self._signature or table.row_count != len(self.rows):
            table.clear(columns=True)
            table.add_column("MODEL", width=name_w)
            table.add_column("QUANT", width=quant_w)
            table.add_column("SIZE", width=size_w)
            table.add_column("CTX", width=ctx_w)
            table.add_column("STATE", width=state_w)
            for index, (row, name, cells) in enumerate(zip(self.rows, names, rows_cells)):
                quant, size, ctx, word, role = cells
                model_id = str(row.get("id") or "")
                table.add_row(
                    *self._rows_cells(
                        name, quant, size, ctx, word, name_w, theme, role, muted,
                        updated=bool(row.get("_updated_once")),
                        group=groups[index] if multi_group else "",
                    ),
                    key=model_id or None,
                )
            self._signature = signature
        else:
            # The same rows in the same order: update the cells in place, so a
            # reload never drops the cursor, the scroll or the row keys.
            for index, cells in enumerate(rows_cells):
                quant, size, ctx, word, role = cells
                fresh = self._rows_cells(
                    names[index], quant, size, ctx, word, name_w, theme, role, muted,
                    updated=bool(self.rows[index].get("_updated_once")),
                    group=groups[index] if multi_group else "",
                )
                for column, cell in enumerate(fresh):
                    table.update_cell_at(Coordinate(index, column), cell)
        index = self.order.index(selected_id) if selected_id in self.order else 0
        table_row = index
        mapping = getattr(self, "_table_index", None)
        if mapping is not None and index in mapping:
            table_row = mapping.index(index)
        table.move_cursor(row=table_row)
        if scroll_y:
            table.scroll_to(y=min(scroll_y, int(table.max_scroll_y)), animate=False)
        self._show_detail(index)
        detail.set_notes(self.notes)

    def _missing_headers(self) -> list[str]:
        """Files whose header is not cached yet; the worker reads these."""
        missing: list[str] = []
        seen: set[str] = set()
        for row in self.rows:
            gguf = str(row.get("gguf") or "")
            key = gguf.lower()
            if not gguf or key in seen:
                continue
            seen.add(key)
            if discovery.cached_header(gguf) is None and Path(gguf).is_file():
                missing.append(gguf)
        return missing

    def _prefetch_headers(self) -> None:
        missing = self._missing_headers()
        if not missing:
            return
        self._reading = len(missing)
        try:
            self.run_worker(
                lambda: self._read_headers(missing),
                thread=True,
                name="models-headers",
                group="models-headers",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - a page before mount still paints
            self._reading = 0

    def _read_headers(self, paths: list[str]) -> None:
        """Read the headers off the UI thread, then repaint the rows once."""
        for path in paths:
            discovery.header_for(path)
        try:
            self.app.call_from_thread(self._headers_ready)
        except Exception:  # noqa: BLE001 - a bare test app has no thread bridge
            pass

    def _headers_ready(self) -> None:
        self._reading = 0
        if self._loaded is not None and self.is_mounted:
            self._paint(self._loaded)

    def _render_static(self, widget: Static, text: str, theme) -> None:
        widget.update(text)

    def _count_line(self) -> str:
        """How many models there are; the window, when not all rows fit."""
        total = len(self.rows)
        line = f"{total} model{'s' if total != 1 else ''}"
        visible = self._visible_rows()
        if visible and visible < total:
            line = f"{line}; showing {visible} of {total} rows"
        if self._reading:
            line = f"{line}; reading {self._reading} header{'s' if self._reading != 1 else ''}"
        return line

    def _visible_rows(self) -> int:
        """The rows the table can paint now, header excluded.

        The region height includes the column header row; the content size
        does not line up with it (borders), so the count line reads the
        region minus that one header row.
        """
        try:
            table = self.query_one("#models-table", DataTable)
        except Exception:  # noqa: BLE001 - not mounted yet
            return 0
        height = int(table.region.height or 0)
        if height <= 1:
            height = self._table_height(len(self.rows)) + 1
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
        # ready 1, the detail's margin, then the detail: the state sentence
        # (only when there is one), the path (it wraps on a narrow terminal) and
        # the note line.
        detail = 6
        extra = 1 if self.scan_summary else 0
        room = max(3, available - (2 + detail + extra))
        return max(3, min(count + 1, room, MAX_TABLE_ROWS))

    def on_resize(self, event: events.Resize) -> None:
        try:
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

    def _group_labels(self) -> list[str]:
        """The engine group each row belongs to (its sorted position's group)."""
        out: list[str] = []
        for row in self.rows:
            label = str(row.get("family") or row.get("arch") or "").strip()
            out.append(label or "unknown")
        return out

    def _model_index_for_table_row(self, table_row: int) -> int | None:
        """Model index under a table row, or None on a group header."""
        mapping = getattr(self, "_table_index", None)
        if mapping is not None and 0 <= table_row < len(mapping):
            return mapping[table_row]
        return table_row if 0 <= table_row < len(self.rows) else None

    def current_row(self) -> dict | None:
        table = self.query_one("#models-table", DataTable)
        index = self._model_index_for_table_row(table.cursor_row)
        if index is None or not self.order or index < 0 or index >= len(self.order):
            return None
        model_id = self.order[index]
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
        index = self._model_index_for_table_row(event.cursor_row)
        if index is None:
            return  # a group header highlights no launcher
        self._show_detail(index)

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
