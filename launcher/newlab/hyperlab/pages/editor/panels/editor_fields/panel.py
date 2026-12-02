"""Editor essentials pane: the left half of the two-category layout.

Only the controls a run needs first are drawn here, in the order
:mod:`hyperlab.pages.editor.layout` fixes.  Every other engine flag lives on
the right, in the advanced pane.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import DataTable
from rich.text import Text

from hyperlab import catalog
from hyperlab.components import Panel
from hyperlab.services import archs
from hyperlab.services import models as service
from hyperlab.tokens.type import tracked
from ...layout import (
    STATE_WIDTH,
    label_width,
    left_notes,
    left_rows,
    value_width,
    vision_state,
)

DEFAULT_LABEL_WIDTH = 24
DEFAULT_VALUE_WIDTH = 34


def kv_formats_for(row: dict) -> tuple[str, ...]:
    """The KV formats this model's family accepts, q4_0 first."""
    family = service.family_of_row(row)
    if family is not None:
        return family.kv_formats
    return archs.kv_formats(str(row.get("arch") or row.get("family") or ""))


def kv_lane_note(row: dict, lab=None) -> str:
    """The lane's advice for this cache format, else ''."""
    try:
        from hyperlab.services import lane_advice
    except Exception:  # noqa: BLE001 - the hint is optional
        return ""
    try:
        build = catalog.load_build(lab)
    except Exception:  # noqa: BLE001 - no build file is not a failure
        return ""
    lane = getattr(build, "lane", "")
    if not lane:
        return ""
    try:
        ctx = int(float(str(row.get("ctx") or 0)))
    except (TypeError, ValueError):
        ctx = 0
    kv = str(row.get("kv") or (kv_formats_for(row) or ("q4_0",))[0])
    try:
        return lane_advice.lane_kv_note(lane, kv, ctx)
    except Exception:  # noqa: BLE001 - a lane hint never stops the page
        return ""


def kv_note_text(row: dict, lab=None) -> str:
    """The formats the family accepts, plus the lane note when it has one."""
    formats = ", ".join(kv_formats_for(row)) or "q4_0"
    note = kv_lane_note(row, lab)
    if note:
        return f"accepts {formats}; {note}"
    return f"accepts {formats}"


def kv_cell(row: dict, lab=None, width: int = 34) -> str:
    value = str(row.get("kv") or (kv_formats_for(row) or ("q4_0",))[0])
    text = f"{value} {kv_note_text(row, lab)}"
    return catalog.shorten_middle(text, max(8, width))


class EditorFieldsPanel(Panel):
    DEFAULT_CSS = """
    EditorFieldsPanel {
        height: 1fr;
        min-height: 0;
    }
    EditorFieldsPanel #editor-fields {
        height: 1fr;
        max-height: 100%;
        min-height: 0;
    }
    """

    def __init__(self) -> None:
        super().__init__("Essentials", "the controls a run needs first")
        self.rows: list[service.EditorRow] = []
        self.keys: list[str | None] = []
        self.notes: dict[str, str] = {}
        self._value_width = 0
        self._label_width = 0

    def set_label_width(self, width: int) -> None:
        """The page hands both panes one label width, so values line up."""
        self._label_width = max(1, int(width or 0))

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        _label, value = self._widths()
        if value != self._value_width and value > 0:
            self.reload()

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="editor-fields", zebra_stripes=False, cursor_type="row")

    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    def _vision(self, row: dict):
        return vision_state(row, self._lab())

    def _widths(self) -> tuple[int, int]:
        table = self.query_one("#editor-fields", DataTable)
        width = table.size.width or max(20, (self.size.width or 60) - 2)
        label = self._label_width or label_width(width)
        label = min(label, max(10, width - STATE_WIDTH - 2))
        return label, value_width(width, label)

    def reload(self) -> None:
        page = self.app.query_one("#page-editor")
        row = getattr(page, "model_row", None)
        table = self.query_one("#editor-fields", DataTable)
        keep = self.current_key()
        label, value = self._widths()
        self._value_width = value
        table.clear(columns=True)
        table.add_column(tracked("FIELD"), width=label)
        table.add_column(tracked("VALUE"), width=value)
        table.add_column(tracked("STATE"), width=STATE_WIDTH)
        self.rows = left_rows(row or {}, self._lab()) if row else []
        self.notes = left_notes(row or {}, self._lab()) if row else {}
        self.keys = []
        for item in self.rows:
            if item.group:
                table.add_row(
                    Text(item.group, style="bold"),
                    Text(self.notes.get(item.group, ""), style="dim"),
                    "",
                    key=None,
                )
                self.keys.append(None)
            if item.key == "kv" and item.ok:
                cell = kv_cell(row or {}, self._lab(), value)
            elif item.key == "vision":
                cell = self._vision(row or {}).value
            else:
                cell = item.value
            table.add_row(
                catalog.shorten_middle(item.label, label),
                catalog.shorten_middle(cell, value),
                "" if item.ok else "n/a",
                key=item.key,
            )
            # An n/a row still keeps its key, so the cursor stays on it, the
            # help line says why, and Enter can refuse with that sentence.
            self.keys.append(item.key)
        self._restore(keep)

    def _restore(self, keep: str | None) -> None:
        """Keep the cursor on the row being edited, else the first real field."""
        table = self.query_one("#editor-fields", DataTable)
        if keep is not None and self.select_key(keep):
            return
        for index, key in enumerate(self.keys):
            if key:
                table.move_cursor(row=index)
                return
        if table.row_count:
            table.move_cursor(row=0)

    def select_key(self, key: str) -> bool:
        table = self.query_one("#editor-fields", DataTable)
        for index, value in enumerate(self.keys):
            if value == key:
                table.move_cursor(row=index)
                return True
        return False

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
