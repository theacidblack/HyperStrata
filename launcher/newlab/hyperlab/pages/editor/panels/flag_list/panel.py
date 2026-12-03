"""One full-width list of every field and flag the editor can change.

The old two panes are gone: this table reads the curated order in
:mod:`hyperlab.pages.editor.layout` and draws one row per control.  A group
header is bold and never selectable; Enter on it does nothing.  Every row
carries one plain sentence from :mod:`hyperlab.services.flag_docs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.coordinate import Coordinate
from textual.widgets import DataTable

from hyperlab.components import Panel
from hyperlab.services import flag_docs
from hyperlab.services import flags as flag_service
from hyperlab.services import models as service
from hyperlab.tokens.type import tracked
from ... import layout as editor_layout
from ...layout import (
    GROUP_ITEMS,
    GROUP_PURPOSE,
    LIST_GROUP_ORDER,
    LIST_GROUP_TITLES,
    FlagRow,
    flag_group,
    left_notes,
    left_rows,
    right_rows,
)

#: The editor field each flag is drawn beside, so a flag edit can reach it.
FIELD_FOR_FLAG: dict[str, str] = {
    "--max-context": "ctx",
    "--kv": "kv",
    "--kv-whole": "kv_whole",
    "--kv-rotate": "kv_rotate",
    "--threads": "threads",
    "--prompt-batch": "batch",
    "--expert-swaps": "swaps",
    "--ram-experts-mib": "ram_experts",
    "--vram-reserve-mib": "vram_reserve",
    "--stage-mib": "stage_mib",
    "--stage-read-mib": "stage_read_mib",
    "--phase-swap": "phase_prefill",
    "--window": "window",
    "--lookup": "lookup",
    "--no-draft": "draft",
    "--draft-model": "draft_model",
    "--draft-vocab": "draft_vocab",
    "--batch-mtp": "batch_mtp",
    "--temperature": "temp",
    "--top-k": "top_k",
    "--top-p": "top_p",
    "--min-p": "min_p",
}


@dataclass(frozen=True)
class ListRow:
    """One selectable row: a field control or a registry flag."""

    key: str
    kind: str
    label: str
    value: str
    description: str
    ok: bool
    reason: str
    group: str
    field: service.EditorRow | None = None
    flag_row: FlagRow | None = None
    #: What the VALUE cell shows, when the stored value is an engine word.
    shown: str = ""
    #: What the status line shows under the cursor (the full path for a file).
    detail: str = ""


def clip_words(text: str, width: int) -> str:
    """Cut to whole words at ``width``; never end in the middle of a word."""
    text = str(text or "")
    if width <= 0 or len(text) <= width:
        return text
    cut = text[: max(0, width - 3)]
    space = cut.rfind(" ")
    if space > 0:
        cut = cut[:space]
    return cut.rstrip() + "..."


class _FlagListPanelBase(Panel):
    DEFAULT_CSS = ""

    def __init__(self) -> None:
        super().__init__("Model settings", "Enter edits, X clears, F finds a flag.")
        self.rows: list[ListRow] = []
        self.keys: list[str | None] = []
        self.kinds: list[str] = []
        self.row: dict | None = None
        self._entries: list[ListRow | None] = []
        self._flag_width = 24
        self._value_width = 26
        self._what_width = 40
        self._with_value = True
        self._width_used = 0

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="editor-flags", zebra_stripes=False, cursor_type="row")

    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    def _layout_columns(self, needed_label: int = 0) -> tuple[int, int, int, bool]:
        """FLAG, VALUE, WHAT and whether the VALUE column still fits.

        ``needed_label`` is the widest label plus the two-cell cursor marker.
        The label column is at least that wide, so a word is never cut.
        """
        table = self.query_one("#editor-flags", DataTable)
        width = table.size.width or self.size.width or 0
        if not width:
            try:
                width = max(60, int(self.app.size.width or 80) - 2)
            except Exception:  # noqa: BLE001 - before the first frame
                width = 80
        width = max(60, int(width))
        wanted = min(24, max(12, int(needed_label)))
        flag = max(min(24, max(12, int(width) // 5)), wanted)
        value = min(26, max(10, int(width) // 4))
        what = int(width) - flag - value - 6
        with_value = what >= 34
        if not with_value:
            value = 0
            flag = max(min(24, max(10, int(width) // 3)), wanted)
            what = int(width) - flag - 6
        return flag, value, max(16, what), with_value

    def reload(self) -> None:
        self.show(self.row)

    def on_resize(self, event: events.Resize) -> None:
        """The page rebuilds on its own schedule; a resize only records width."""
        self._width_used = self.size.width or self._width_used

    def show(self, row: dict | None) -> None:
        """Draw every field and flag for one model, keeping the cursor."""
        keep = self.current_key()
        self.row = row
        table = self.query_one("#editor-flags", DataTable)
        table.clear(columns=True)
        self.rows = []
        self.keys = []
        self.kinds = []
        self._entries = []
        if row is None:
            return
        fields = {item.key: item for item in left_rows(row, self._lab())}
        flags = {entry.flag.name: entry for entry in right_rows(row, self._lab())}
        notes = left_notes(row, self._lab())
        # Every label plus the two-cell marker: the column is never narrower
        # than the longest one, so no word can be cut in half.
        widest = max(
            [len(editor_layout.field_label(key)) for key in fields]
            + [len(editor_layout.flag_label(name)) for name in flags]
            + [0]
        )
        flag_col, value_col, what_col, with_value = self._layout_columns(widest + 2)
        self._flag_width = flag_col
        self._value_width = value_col
        self._what_width = what_col
        self._with_value = with_value
        table.add_column(tracked("FLAG"), width=flag_col)
        if with_value:
            table.add_column(tracked("VALUE"), width=value_col)
        table.add_column(tracked("WHAT IT DOES"), width=what_col)
        self._drawn_fields: set[str] = set()
        self._drawn_flags: set[str] = set()
        first = True
        for group in LIST_GROUP_ORDER:
            group_rows = self._rows_for_group(group, fields, flags)
            if not group_rows:
                continue
            if not first:
                self._add_spacer()
            # The ADVANCED header already says ADVANCED; a divider row would
            # print the same word twice, one line apart.
            self._add_header(group, notes.get(group, ""))
            for item in group_rows:
                self._add_row(item)
            first = False
        self._restore(keep)
        self._paint_marker()
        self._width_used = table.size.width or self._width_used

    def _rows_for_group(
        self,
        group: str,
        fields: dict[str, service.EditorRow],
        flags: dict[str, FlagRow],
    ) -> list[ListRow]:
        """The curated tokens first, then any leftover flag for the group."""
        out: list[ListRow] = []
        for token in GROUP_ITEMS[group]:
            if token.startswith("--"):
                entry = flags.get(token)
                if entry is None or not self._flag_here(entry, group):
                    continue
                if token in self._drawn_flags:
                    continue
                self._drawn_flags.add(token)
                out.append(self._flag_list_row(entry))
                continue
            item = fields.get(token)
            if item is None or token in self._drawn_fields:
                continue
            if not item.ok and flag_service.FIELD_FLAG_MAP.get(token):
                continue
            self._drawn_fields.add(token)
            name = flag_service.FIELD_FLAG_MAP.get(token, "")
            if name:
                self._drawn_flags.add(name)
            out.append(self._field_list_row(item, group))
        for name, entry in flags.items():
            if name in self._drawn_flags:
                continue
            if flag_group(name, entry.ok) != group:
                continue
            self._drawn_flags.add(name)
            out.append(self._flag_list_row(entry))
        return out

    @staticmethod
    def _flag_here(entry: FlagRow, group: str) -> bool:
        return flag_group(entry.flag.name, entry.ok) == group

    @staticmethod
    def _shown_value(value: str, name: str, key: str) -> str:
        """The VALUE cell: the meaning for one knob, or a file name."""
        if key == "gguf":
            return Path(str(value)).name or "no file"
        return editor_layout.value_text(value, name, key)

    def _field_list_row(self, item: service.EditorRow, group: str) -> ListRow:
        flag_name = flag_service.FIELD_FLAG_MAP.get(item.key, "")
        description = flag_docs.describe(flag_name, item.key)
        shown = self._shown_value(item.value, flag_name, item.key)
        return ListRow(
            key=item.key,
            kind="field",
            label=editor_layout.field_label(item.key),
            value=item.value,
            description=description,
            ok=item.ok,
            reason=item.reason,
            group=group,
            field=item,
            shown=shown,
            detail=str(item.value),
        )

    def _flag_list_row(self, entry: FlagRow) -> ListRow:
        name = entry.flag.name
        sentence = flag_docs.describe(name, entry.flag.field)
        return ListRow(
            key=name,
            kind="flag",
            label=editor_layout.flag_label(name),
            value=entry.value,
            # The real flag name is kept here, whole, because the label is a
            # short human word and this line is what the owner copies.
            description=f"{name}: {sentence}",
            ok=entry.ok,
            reason=entry.reason,
            group=flag_group(name, entry.ok),
            flag_row=entry,
            shown=self._shown_value(entry.value, name, ""),
            detail=self._shown_value(entry.value, name, ""),
        )

    def _add_header(self, group: str, note: str) -> None:
        table = self.query_one("#editor-flags", DataTable)
        purpose = GROUP_PURPOSE.get(group, note)
        if self._with_value:
            cells = (Text(LIST_GROUP_TITLES[group], style="bold"), Text(purpose, style="dim"), "")
        else:
            cells = (Text(LIST_GROUP_TITLES[group], style="bold"), Text(purpose, style="dim"))
        table.add_row(*cells, key=None)
        self.keys.append(None)
        self.kinds.append("header")
        self._entries.append(None)

    def _add_spacer(self) -> None:
        table = self.query_one("#editor-flags", DataTable)
        cells = ("", "", "") if self._with_value else ("", "")
        table.add_row(*cells, key=None)
        self.keys.append(None)
        self.kinds.append("spacer")
        self._entries.append(None)

    def _add_row(self, item: ListRow) -> None:
        table = self.query_one("#editor-flags", DataTable)
        what = item.description
        if not item.ok and item.reason:
            what = f"{what} Not available: {item.reason}."
        # A label is never shortened: the column was sized to hold it whole.
        cells = [item.label, clip_words(what, self._what_width)]
        if self._with_value:
            cells.insert(
                1, clip_words(item.shown or item.value, self._value_width)
            )
        table.add_row(*cells, key=item.key)
        self.rows.append(item)
        self.keys.append(item.key)
        self.kinds.append("row")
        self._entries.append(item)

    def _paint_marker(self) -> None:
        """A '>' marker keeps the cursor visible without relying on colour."""
        table = self.query_one("#editor-flags", DataTable)
        current = table.cursor_row
        for index, item in enumerate(self._entries):
            if item is None:
                continue
            marker = "> " if index == current else "  "
            table.update_cell_at(
                Coordinate(index, 0),
                Text(marker + item.label),
            )

    def on_data_table_row_highlighted(self, event: events.Event) -> None:
        if getattr(event.data_table, "id", "") == "editor-flags":
            self._paint_marker()

    def status_text(self) -> str:
        """The selected row's full sentence, plus a cut value.

        This line is the place the whole path or the whole value lives when
        the VALUE cell had to shorten it.
        """
        item = self.current_entry()
        if item is None:
            return ""
        text = str(item.description or "")
        value = str(item.detail or item.value or "")
        cut = bool(value) and value != "-" and (
            not self._with_value or len(value) > self._value_width
        )
        if cut:
            return f"{item.label}: {value} - {text}"
        return text

    def _restore(self, keep: str | None) -> None:
        table = self.query_one("#editor-flags", DataTable)
        if keep and self.select_key(keep):
            return
        for index, key in enumerate(self.keys):
            if key:
                table.move_cursor(row=index)
                return

    def select_key(self, key: str) -> bool:
        table = self.query_one("#editor-flags", DataTable)
        for index, item in enumerate(self._entries):
            if item is None:
                continue
            if item.key == key:
                table.move_cursor(row=index)
                return True
            if item.kind == "flag" and FIELD_FOR_FLAG.get(item.key, "") == key:
                table.move_cursor(row=index)
                return True
            if item.kind == "field" and flag_service.FIELD_FLAG_MAP.get(item.key, "") == key:
                table.move_cursor(row=index)
                return True
        return False

    def select_kind(self, kind: str) -> bool:
        table = self.query_one("#editor-flags", DataTable)
        for index, item in enumerate(self._entries):
            if item is not None and item.kind == kind:
                table.move_cursor(row=index)
                return True
        return False

    def focus_table(self) -> None:
        self.query_one("#editor-flags", DataTable).focus()

    def current_key(self) -> str | None:
        table = self.query_one("#editor-flags", DataTable)
        if table.cursor_row < 0 or table.cursor_row >= len(self.keys):
            return None
        return self.keys[table.cursor_row]

    def current_entry(self) -> ListRow | None:
        table = self.query_one("#editor-flags", DataTable)
        if table.cursor_row < 0 or table.cursor_row >= len(self._entries):
            return None
        return self._entries[table.cursor_row]

    def current_kind(self) -> str | None:
        item = self.current_entry()
        return item.kind if item is not None else None

    def current_field_key(self) -> str:
        item = self.current_entry()
        if item is None:
            return ""
        if item.kind == "field":
            return item.key
        return FIELD_FOR_FLAG.get(item.key, "")

    def selected_flag(self) -> flag_service.Flag | None:
        item = self.current_entry()
        if item is not None and item.kind == "flag" and item.flag_row is not None:
            return item.flag_row.flag
        return None

    def _selectable(self) -> list[int]:
        return [index for index, key in enumerate(self.keys) if key]

    def move_cursor(self, delta: int) -> bool:
        table = self.query_one("#editor-flags", DataTable)
        rows = self._selectable()
        if not rows:
            return False
        current = table.cursor_row
        if current in rows:
            position = rows.index(current)
        else:
            position = 0
        target = max(0, min(position + int(delta), len(rows) - 1))
        table.move_cursor(row=rows[target])
        return True

    def page_move(self, direction: int) -> bool:
        table = self.query_one("#editor-flags", DataTable)
        step = max(1, int(table.size.height or 10) - 2)
        return self.move_cursor(int(direction) * step)

    def cursor_home(self) -> bool:
        rows = self._selectable()
        if not rows:
            return False
        self.query_one("#editor-flags", DataTable).move_cursor(row=rows[0])
        return True

    def cursor_end(self) -> bool:
        rows = self._selectable()
        if not rows:
            return False
        self.query_one("#editor-flags", DataTable).move_cursor(row=rows[-1])
        return True

    def at_first_row(self) -> bool:
        rows = self._selectable()
        if not rows:
            return True
        table = self.query_one("#editor-flags", DataTable)
        return table.cursor_row <= rows[0]

    def drawn_flag_names(self) -> set[str]:
        """Every registry flag covered by a field row or a flag row."""
        names: set[str] = set()
        for item in self.rows:
            if item.kind == "flag":
                names.add(item.key)
            else:
                name = flag_service.FIELD_FLAG_MAP.get(item.key, "")
                if name:
                    names.add(name)
        return names


class _FlagListPanelWidget(_FlagListPanelBase):
    """The table widget; the base holds the behaviour."""

    def compose(self) -> ComposeResult:
        yield from super().compose()


class _MountedPanel(_FlagListPanelWidget):
    """The concrete widget the editor mounts."""

    def compose(self) -> ComposeResult:
        yield from super().compose()


FlagListPanel = _MountedPanel


__all__ = ["FIELD_FOR_FLAG", "FlagListPanel", "ListRow"]
