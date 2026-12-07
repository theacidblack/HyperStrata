"""GGUF picker: one row per file, a family filter and a typed path.

Every row carries the family gate.  A refused file says why and Enter does
nothing, so a launcher can never point at a file the engine will not load.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab.services import archs
from hyperlab.services import models as service

from .screens import PromptScreen


def family_filters() -> tuple[tuple[str, str], ...]:
    """Every filter row from the one family registry, never a hand list.

    A family added to ``archs.ARCH_TABLE`` appears here with its display name
    on the next start, so the picker can never quietly omit a supported family.
    """
    return (("", "all families"),) + tuple(
        (row.family, row.name) for row in archs.ARCH_TABLE
    )


FILTERS: tuple[tuple[str, str], ...] = family_filters()


class GgufPickerScreen(ModalScreen[str | None]):
    DEFAULT_CSS = """
    GgufPickerScreen {
        background: $surface;
    }
    GgufPickerScreen .picker-shell {
        width: 100%;
        height: 100%;
        padding: $space-2 $space-3;
        background: $surface-container-high;
    }
    GgufPickerScreen .picker-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    GgufPickerScreen .picker-note {
        color: $on-surface-variant;
        height: auto;
    }
    GgufPickerScreen #gguf-table {
        height: 1fr;
        min-height: 0;
    }
    GgufPickerScreen .picker-foot {
        color: $on-surface-variant;
        height: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("backspace", "cancel", "Back"),
        Binding("enter", "use", "Add"),
        Binding("m", "typed", "Type a path"),
        Binding("f", "filter", "Family"),
        Binding("w", "cursor_up_local", "Up", show=False),
        Binding("s", "cursor_down_local", "Down", show=False),
        Binding("home", "cursor_first", "First", show=False, priority=True),
        Binding("end", "cursor_last", "Last", show=False, priority=True),
    ]

    def __init__(
        self,
        files: list[service.GgufFile],
        *,
        title: str = "Pick a GGUF",
        note: str = "",
        verb: str = "adds",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.files = list(files)
        self.filter_key = ""
        self.shown: list[service.GgufFile] = list(files)
        self.title_text = str(title)
        self.note_text = str(note)
        self.verb = str(verb)

    # --- composition ---------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="picker-shell"):
            yield Static(self.title_text, classes="picker-title")
            if self.note_text:
                yield Static(self.note_text, id="gguf-note", classes="picker-note")
            yield Static("", id="gguf-count", classes="picker-note")
            yield DataTable(id="gguf-table", zebra_stripes=False, cursor_type="row")
            yield Static("", id="gguf-foot", classes="picker-foot")

    def on_mount(self) -> None:
        table = self.query_one("#gguf-table", DataTable)
        # The shell padding is six cells; a cell pads one cell on each side.
        self._file_width = max(18, min(34, int(self.app.size.width or 80) - 47))
        table.add_column("FILE", width=self._file_width)
        table.add_column("SIZE", width=9)
        table.add_column("FAMILY", width=10)
        table.add_column("ARCH", width=14)
        table.focus()
        self._apply_filter()

    # --- filtering -----------------------------------------------------
    @property
    def filter_label(self) -> str:
        for key, label in FILTERS:
            if key == self.filter_key:
                return label
        return "all families"

    def _apply_filter(self) -> None:
        self.shown = [
            item for item in self.files if not self.filter_key or item.family == self.filter_key
        ]
        table = self.query_one("#gguf-table", DataTable)
        table.clear()
        width = getattr(self, "_file_width", 34)
        for index, item in enumerate(self.shown):
            name = catalog.shorten_middle(item.name, width) if item.ok else item.name
            family_text = item.family_text if item.ok else "refused"
            table.add_row(
                name,
                item.size_text,
                family_text,
                catalog.shorten_middle(item.arch or "--", 14),
                key=str(index),
            )
        count = self.query_one("#gguf-count", Static)
        text = (
            f"Found {len(self.shown)} model files. Enter {self.verb} the file. "
            f"M types a path. {self.filter_label}"
        )
        if self.files and len(self.shown) != len(self.files):
            text = (
                f"Found {len(self.shown)} of {len(self.files)} model files. "
                f"Enter {self.verb} the file. {self.filter_label}."
            )
        count.update(text)
        if self.shown:
            table.move_cursor(row=0)
            self._show(0)
        elif self.files and self.filter_key:
            self._foot("no model file in this family; press f for all families")
        else:
            self._foot(
                "no model file was found; press m to type the path to one"
            )
        self._focus_row()

    def _focus_row(self) -> None:
        table = self.query_one("#gguf-table", DataTable)
        if self.shown and table.row_count:
            table.focus()

    def action_filter(self) -> None:
        keys = [key for key, _label in FILTERS]
        at = keys.index(self.filter_key) if self.filter_key in keys else 0
        self.filter_key = keys[(at + 1) % len(keys)]
        self._apply_filter()

    # --- cursor --------------------------------------------------------
    def _move(self, delta: int) -> None:
        table = self.query_one("#gguf-table", DataTable)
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
        table = self.query_one("#gguf-table", DataTable)
        if table.row_count:
            table.move_cursor(row=0)
            self._show(0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#gguf-table", DataTable)
        if table.row_count:
            row = table.row_count - 1
            table.move_cursor(row=row)
            self._show(row)

    # --- selection -----------------------------------------------------
    def _show(self, index: int) -> None:
        if index < 0 or index >= len(self.shown):
            self._foot("")
            return
        item = self.shown[index]
        if item.ok:
            self._foot(f"enter {self.verb} {item.name}")
        else:
            self._foot(f"refused: {item.reason}")

    def _foot(self, text: str) -> None:
        width = max(20, (self.size.width or 80) - 6)
        self.query_one("#gguf-foot", Static).update(catalog.shorten_middle(text, width))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "gguf-table":
            self._show(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_use()

    def current(self) -> service.GgufFile | None:
        table = self.query_one("#gguf-table", DataTable)
        if not self.shown or table.cursor_row < 0 or table.cursor_row >= len(self.shown):
            return None
        return self.shown[table.cursor_row]

    def action_use(self) -> None:
        item = self.current()
        if item is None:
            self._foot("no file is selected")
            return
        if not item.ok:
            self._foot(f"refused: {item.reason}")
            return
        self.dismiss(item.path)

    def action_typed(self) -> None:
        self.app.push_screen(
            PromptScreen(
                "GGUF path",
                "",
                "Type one model file. Only the four families may be added.",
            ),
            self._typed_answer,
        )

    def _typed_answer(self, path: str | None) -> None:
        if not path:
            return
        item = service.gguf_file(path, launcher=True)
        if item is None:
            self._foot("that file is not there")
            return
        if not item.ok:
            self._foot(f"refused: {item.reason}")
            return
        self.dismiss(item.path)

    def action_cancel(self) -> None:
        self.dismiss(None)
