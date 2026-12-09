"""One full-width list of every field and flag the editor can change.

The old two panes are gone: this table reads the curated order in
:mod:`hyperlab.pages.editor.layout` and draws one row per control.  A group
header is bold and never selectable; Enter on it does nothing.  Every row
carries one plain sentence from :mod:`hyperlab.services.flag_docs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.coordinate import Coordinate
from textual.widgets import DataTable, Static

from hyperlab.components import Panel
from hyperlab import catalog
from hyperlab.services import flag_docs
from hyperlab.services import flags as flag_service
from hyperlab.services import models as service
from hyperlab.tokens import palette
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
#: The service owns the map; this panel never keeps a second copy.
FIELD_FOR_FLAG: dict[str, str] = flag_service.FLAG_FIELD_MAP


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


@dataclass(frozen=True)
class _Entry:
    """One painted line: its stable key, its cells and the row behind it.

    Every line has a key, including a header, a spacer and a note, so a reload
    can match the old table to the new one line by line instead of clearing it.
    """

    kind: str
    key: str
    cells: tuple
    item: ListRow | None = None


def _stamp(value) -> tuple:  # noqa: ANN001 - a DataTable cell
    """A comparable value for one cell, so an unchanged row is not repainted."""
    if isinstance(value, Text):
        return (
            "text",
            value.plain,
            str(value.style),
            tuple(str(span.style) for span in value.spans),
        )
    return ("str", str(value))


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
        # The head names the view and says how to keep the work.  The footer
        # already names every key, so the subtitle carries only the two the
        # owner must not have to look up: save, and save-and-back.
        super().__init__("Model editor", "ctrl+s saves   esc saves and goes back")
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
        self._last_selectable = 0
        # The painted table, line by line, so a reload can diff instead of clear.
        self._layout: tuple[int, int, int, bool] | None = None
        self._column_keys: list = []
        self._row_keys: list[str] = []
        self._cell_stamps: list[tuple] = []

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="editor-flags", zebra_stripes=False, cursor_type="row")

    def header(self) -> Iterator[Static | Horizontal]:
        """The one visible head: the view's name, the edit state, the save keys.

        The state is painted on this row so it is always on screen; it used to
        live in a page head the shell hides inside the page host.
        """
        with Horizontal(classes="panel-head"):
            yield Static(self.title, classes="panel-title")
            yield Static("", id="editor-state", classes="editor-state")
            if self.subtitle:
                yield Static(self.subtitle, classes="panel-hint")

    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    def _colour(self, role: str) -> str:
        """One role from the active theme; never a fixed hex in this panel."""
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        return palette.colour(theme, role)

    def _header_text(self, label: str) -> Text:
        """A column head: tracked, grey, never louder than a row."""
        return Text(tracked(label), style=self._colour("muted"))

    def _label_style(self, item: ListRow | None) -> str:
        """A usable row reads white-grey; a refused row reads disabled."""
        if item is not None and not item.ok:
            return self._colour("disabled")
        return self._colour("text-soft")

    def _value_style(self, item: ListRow) -> str:
        """Values are the answer, so they keep the brightest neutral."""
        if not item.ok:
            return self._colour("disabled")
        return self._colour("text")

    def _layout_columns(self, needed_label: int = 0) -> tuple[int, int, int, bool]:
        """FLAG, VALUE, WHAT and whether the VALUE column still fits.

        ``needed_label`` is the widest label; the label column is at least
        that wide, so a word is never cut.  No cursor prefix is reserved.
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
        # At 80 columns the value is the row's state: keep it unless the
        # description would be squeezed below one short sentence.
        with_value = what >= 30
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
        """Draw every field and flag for one model, keeping the cursor.

        A reload diffs the painted lines by their stable key and only rebuilds
        the table when the column layout changes, so the cursor and the scroll
        position survive an edit (V-MOD-23).
        """
        keep = self.current_key()
        table = self.query_one("#editor-flags", DataTable)
        scroll_y = int(table.scroll_y)
        self.row = row
        if row is None:
            table.clear(columns=True)
            self._layout = None
            self._sync([])
            return
        layout, entries = self._build(row)
        if layout != self._layout or not table.columns:
            self._rebuild(layout, entries)
        else:
            self._diff(entries)
        self._layout = layout
        self._restore(keep)
        if scroll_y:
            table.scroll_to(y=min(scroll_y, int(table.max_scroll_y)), animate=False)
        self._last_selectable = table.cursor_row
        self._width_used = table.size.width or self._width_used

    def _build(self, row: dict) -> tuple[tuple[int, int, int, bool], list[_Entry]]:
        """Every line for one model, with no table write yet."""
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
        flag_col, value_col, what_col, with_value = self._layout_columns(widest)
        self._flag_width = flag_col
        self._value_width = value_col
        self._what_width = what_col
        self._with_value = with_value
        layout = (flag_col, value_col, what_col, with_value)
        self._drawn_fields: set[str] = set()
        self._drawn_flags: set[str] = set()
        entries: list[_Entry] = []
        first = True
        for group in LIST_GROUP_ORDER:
            group_rows = self._rows_for_group(group, fields, flags)
            if not group_rows:
                continue
            if not first:
                entries.append(self._spacer_entry(group, with_value))
            # The ADVANCED header already says ADVANCED; a divider row would
            # print the same word twice, one line apart.
            entries.append(
                self._header_entry(
                    group, editor_layout.group_title(group, row), with_value
                )
            )
            for item in group_rows:
                entries.append(self._row_entry(item))
            note = str(notes.get(group) or "").strip()
            if note and not any(str(item.reason or "") == note for item in group_rows):
                # A capability the family or file cannot offer; only drawn
                # when a row does not already carry the same sentence.
                entries.append(self._note_entry(group, note, with_value))
            first = False
        return layout, entries

    def _rebuild(
        self, layout: tuple[int, int, int, bool], entries: list[_Entry]
    ) -> None:
        """A layout change: new columns, then every line from scratch."""
        flag_col, value_col, what_col, with_value = layout
        table = self.query_one("#editor-flags", DataTable)
        table.clear(columns=True)
        self._column_keys = [table.add_column(self._header_text("FLAG"), width=flag_col)]
        if with_value:
            self._column_keys.append(
                table.add_column(self._header_text("VALUE"), width=value_col)
            )
        self._column_keys.append(
            table.add_column(self._header_text("WHAT IT DOES"), width=what_col)
        )
        for entry in entries:
            table.add_row(*entry.cells, key=entry.key)
        self._sync(entries)

    def _diff(self, entries: list[_Entry]) -> None:
        """Keep the common prefix, update changed cells, touch the tail only."""
        table = self.query_one("#editor-flags", DataTable)
        current = self._row_keys
        desired = [entry.key for entry in entries]
        prefix = 0
        while (
            prefix < len(current)
            and prefix < len(desired)
            and current[prefix] == desired[prefix]
        ):
            prefix += 1
        for index in range(prefix):
            for column, cell in enumerate(entries[index].cells):
                if self._cell_stamps[index][column] != _stamp(cell):
                    table.update_cell_at(Coordinate(index, column), cell)
        for key in reversed(current[prefix:]):
            table.remove_row(key)
        for entry in entries[prefix:]:
            table.add_row(*entry.cells, key=entry.key)
        self._sync(entries)

    def _sync(self, entries: list[_Entry]) -> None:
        """Make the public row books match the lines now in the table."""
        self._row_keys = [entry.key for entry in entries]
        self._cell_stamps = [
            tuple(_stamp(cell) for cell in entry.cells) for entry in entries
        ]
        self._entries = [entry.item for entry in entries]
        self.kinds = [entry.kind for entry in entries]
        self.keys = [entry.key if entry.kind == "row" else None for entry in entries]
        self.rows = [entry.item for entry in entries if entry.item is not None]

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
            # The flag name is the row key, not part of the sentence: the label
            # column already names it, and the prefix pushed the sentence past
            # the cell width.
            description=sentence,
            ok=entry.ok,
            reason=entry.reason,
            group=flag_group(name, entry.ok),
            flag_row=entry,
            shown=self._shown_value(entry.value, name, ""),
            detail=self._shown_value(entry.value, name, ""),
        )

    def _header_entry(self, group: str, title: str, with_value: bool) -> _Entry:
        purpose = GROUP_PURPOSE.get(group, "")
        # The group name is the one bright bold word; its purpose is a caption
        # in the wide column, where it cannot be cut.  The value stays empty.
        # The ARCH group is headed with the selected family's own name.
        label = title or LIST_GROUP_TITLES[group]
        title_text = Text(label, style=f"bold {self._colour('text')}")
        caption = Text(purpose, style=self._colour("muted"))
        cells = (title_text, "", caption) if with_value else (title_text, caption)
        return _Entry("header", f"h:{group}", cells)

    def _note_entry(self, group: str, text: str, with_value: bool) -> _Entry:
        """One muted line under the rows it explains; never selectable."""
        shown = clip_words(str(text), self._what_width)
        note = Text(shown, style=self._colour("muted"))
        cells = ("", "", note) if with_value else ("", note)
        return _Entry("note", f"n:{group}", cells)

    def _spacer_entry(self, group: str, with_value: bool) -> _Entry:
        cells = ("", "", "") if with_value else ("", "")
        return _Entry("spacer", f"s:{group}", cells)

    @staticmethod
    def _reason_cell(text: str) -> str:
        """The first clause of an engine reason, for the one-line cell.

        The shell's hint row still carries the whole sentence, so nothing is
        lost; the cell stays readable instead of ending in a chopped word.
        """
        line = " ".join(str(text or "").split())
        for mark in (" (", "; "):
            if mark in line:
                line = line.split(mark, 1)[0]
        return line.rstrip(" .,;:")

    def _row_entry(self, item: ListRow) -> _Entry:
        # A refused or read-only row says why, not what it would do: the reason
        # is the only fact the owner needs from that line.
        colour = "muted"
        if not item.ok:
            colour = "warn"
        if not item.ok and item.reason:
            what = self._reason_cell(item.reason)
        else:
            what = item.description
        # A label is never shortened: the column was sized to hold it whole.
        # The sentence is the page's quiet voice: grey, so the label and the
        # value keep the eye.
        label = Text(item.label, style=self._label_style(item))
        sentence = Text(
            clip_words(what, self._what_width), style=self._colour(colour)
        )
        cells: list = [label, sentence]
        if self._with_value:
            shown = catalog.shorten_middle(item.shown or item.value, self._value_width)
            cells.insert(
                1,
                Text(shown, style=self._value_style(item)),
            )
        return _Entry("row", item.key, tuple(cells), item)

    def on_data_table_row_highlighted(self, event: events.Event) -> None:
        if getattr(event.data_table, "id", "") != "editor-flags":
            return
        table = self.query_one("#editor-flags", DataTable)
        row = int(table.cursor_row)
        if 0 <= row < len(self.keys) and self.keys[row]:
            self._last_selectable = row
            return
        # A group head, a spacer or a note is not an item.  Arrow keys and the
        # table's own Home/End move onto them; put the cursor on the nearest
        # real row in the direction of travel, so no key ever rests on a blank.
        rows = self._selectable()
        if not rows:
            return
        anchor = int(getattr(self, "_last_selectable", rows[0]))
        after = [index for index in rows if index > row]
        before = [index for index in rows if index < row]
        if row > anchor and after:
            target = after[0]
        elif before:
            target = before[-1]
        else:
            target = after[0] if after else rows[0]
        if target != row:
            table.move_cursor(row=target)

    def current_value_cut(self) -> bool:
        """True when the row holds a value the VALUE cell cannot show whole."""
        item = self.current_entry()
        if item is None:
            return False
        value = str(item.detail or item.value or "")
        if not value or value == "-":
            return False
        return not self._with_value or len(value) > self._value_width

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
