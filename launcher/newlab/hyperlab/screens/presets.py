"""Preset and context pickers used by the Models page.

The preset list is the family's tuning: name, note and the values it would
write.  Applying asks first, then writes the preset into the row and its args
map.  The context picker offers the presets this engine is tested with.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab.components import Dialog
from hyperlab.services import models as service
from hyperlab.services import presets as preset_service

PRESET_DETAIL: tuple[tuple[str, str], ...] = (
    ("context", "ctx"),
    ("KV cache", "kv"),
    ("KV rotate", "kv_rotate"),
    ("temperature", "temp"),
    ("top_p", "top_p"),
    ("top_k", "top_k"),
    ("min_p", "min_p"),
    ("presence", "presence"),
    ("prompt batch", "batch"),
    ("window", "window"),
    ("expert swaps", "swaps"),
    ("tail skip", "tail_skip"),
    ("threads", "threads"),
    ("RAM experts", "ram_experts"),
    ("VRAM reserve", "vram_reserve"),
    ("extra", "extra"),
)


def detail_rows(row: dict | None, preset: dict | None) -> list[tuple[str, str]]:
    """The values a preset would write, a blank field falling back to the row."""
    fields = (preset or {}).get("fields") or {}
    if not isinstance(fields, dict):
        fields = {}
    kv = str(fields.get("kv") or (row or {}).get("kv") or "q4_0")
    out: list[tuple[str, str]] = []
    for label, key in PRESET_DETAIL:
        if key == "kv":
            out.append((label, kv))
            continue
        value = fields.get(key)
        if value in (None, ""):
            value = (row or {}).get(key)
        if value in (None, ""):
            value = "-"
        if isinstance(value, bool):
            value = "on" if value else "off"
        out.append((label, str(value)))
    return out


class PresetPickerScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    PresetPickerScreen {
        background: $surface;
    }
    PresetPickerScreen .preset-shell {
        width: 100%;
        height: 100%;
        padding: $space-2 $space-3;
        background: $surface-container-high;
    }
    PresetPickerScreen .preset-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    PresetPickerScreen .preset-note {
        color: $on-surface-variant;
        height: 1;
    }
    PresetPickerScreen #preset-table {
        height: 2fr;
        min-height: 0;
    }
    PresetPickerScreen #preset-values {
        height: 1fr;
        min-height: 0;
        color: $on-surface;
    }
    PresetPickerScreen .preset-foot {
        color: $on-surface-variant;
        height: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("backspace", "cancel", "Back"),
        Binding("enter", "apply", "Apply"),
        Binding("e", "edit", "Edit"),
        Binding("n", "save_as", "Save as preset"),
        Binding("w", "cursor_up_local", "Up", show=False),
        Binding("s", "cursor_down_local", "Down", show=False),
        Binding("home", "cursor_first", "First", show=False, priority=True),
        Binding("end", "cursor_last", "Last", show=False, priority=True),
    ]

    def __init__(self, row: dict, lab, **kwargs) -> None:
        super().__init__(**kwargs)
        self.row = row
        self.lab = lab
        self.presets: list[dict] = []
        self.changed = False
        self.family = service.family_of_row(row)
        self.family_key = self.family.key if self.family else str(row.get("family") or "")

    def compose(self) -> ComposeResult:
        with Vertical(classes="preset-shell"):
            yield Static("Presets", classes="preset-title")
            yield Static("", id="preset-note", classes="preset-note")
            yield DataTable(id="preset-table", zebra_stripes=False, cursor_type="row")
            yield Static("", id="preset-values")
            yield Static(
                "enter applies (asks)   e edits   n saves this launcher as a preset   esc back",
                classes="preset-foot",
            )

    def on_mount(self) -> None:
        table = self.query_one("#preset-table", DataTable)
        # Six cells of shell padding, two cells of padding per column.
        inner = max(40, int(self.app.size.width or 80) - 6)
        room = max(28, inner - 8)
        self._name_width = min(24, max(16, room - 2 - 9 - 20))
        self._note_width = max(10, room - 2 - self._name_width - 9)
        table.add_column("", width=2)
        table.add_column("NAME", width=self._name_width)
        table.add_column("CONTEXT", width=9)
        table.add_column("NOTE", width=self._note_width)
        table.focus()
        self.refresh_presets()

    def refresh_presets(self) -> None:
        self.presets = preset_service.list_presets(self.lab, self.family_key)
        table = self.query_one("#preset-table", DataTable)
        table.clear()
        current = str(self.row.get("preset") or "")
        for index, preset in enumerate(self.presets):
            mark = "*" if str(preset.get("name") or "") == current else ""
            fields = preset.get("fields") or {}
            ctx = fields.get("ctx") if isinstance(fields, dict) else ""
            table.add_row(
                mark,
                catalog.shorten_middle(
                    str(preset.get("name") or "--"),
                    getattr(self, "_name_width", 24),
                ),
                str(ctx or "--"),
                catalog.shorten_middle(
                    str(preset.get("note") or ""),
                    getattr(self, "_note_width", 34),
                ),
                key=str(index),
            )
        self.query_one("#preset-note", Static).update(
            f"{self.family.display if self.family else 'no family'}   "
            f"{len(self.presets)} preset(s). * is the one this launcher carries."
        )
        if self.presets:
            table.move_cursor(row=self._current_index())
            self._show(self._current_index())
        else:
            self.query_one("#preset-values", Static).update(
                "No preset is defined for this family."
            )

    def _current_index(self) -> int:
        current = str(self.row.get("preset") or "")
        for index, preset in enumerate(self.presets):
            if str(preset.get("name") or "") == current:
                return index
        return 0

    def selected(self) -> dict | None:
        table = self.query_one("#preset-table", DataTable)
        if not self.presets or table.cursor_row < 0 or table.cursor_row >= len(self.presets):
            return None
        return self.presets[table.cursor_row]

    def _show(self, index: int) -> None:
        body = self.query_one("#preset-values", Static)
        if index < 0 or index >= len(self.presets):
            body.update("")
            return
        preset = self.presets[index]
        entries = detail_rows(self.row, preset)
        # The value list is the whole tuning, not a glimpse: pack it into as
        # many columns as the pane holds so it never runs under the footer.
        width = max(40, int(self.app.size.width or 80) - 6)
        label_width = max((len(label) for label, _value in entries), default=8)
        col_width = label_width + 2 + 8
        gap = 2
        columns = max(1, (width + gap) // (col_width + gap))
        rows = (len(entries) + columns - 1) // columns
        lines = ["VALUES"]
        for row in range(rows):
            cells: list[str] = []
            for column in range(columns):
                at = column * rows + row
                if at >= len(entries):
                    continue
                label, value = entries[at]
                cell = f"{label:<{label_width}}  {catalog.shorten_middle(value, 8)}"
                cells.append(f"{cell:<{col_width}}")
            lines.append(f"{' ' * gap}".join(cells).rstrip())
        body.update("\n".join(lines))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "preset-table":
            self._show(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "preset-table":
            self.action_apply()

    # --- cursor --------------------------------------------------------
    def _move(self, delta: int) -> None:
        table = self.query_one("#preset-table", DataTable)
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
        table = self.query_one("#preset-table", DataTable)
        if table.row_count:
            table.move_cursor(row=0)
            self._show(0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#preset-table", DataTable)
        if table.row_count:
            row = table.row_count - 1
            table.move_cursor(row=row)
            self._show(row)

    # --- actions -------------------------------------------------------
    def action_apply(self) -> None:
        preset = self.selected()
        if preset is None:
            return
        name = str(preset.get("name") or "")
        self.app.push_screen(
            Dialog(
                f"Apply preset {name}?",
                "This replaces the launcher's current tuning. The file, name and port stay.",
                confirm="Apply",
                cancel="Keep",
            ),
            lambda answer: self._apply_answer(preset, answer),
        )

    def _apply_answer(self, preset: dict, answer: bool | None) -> None:
        if not answer:
            return
        preset_service.apply_preset(self.row, preset)
        try:
            result = service.store_row(self.lab, self.row)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self.notify(str(exc))
            return
        error = service.write_failed(result)
        if error:
            self.notify(error)
            return
        self.changed = True
        self.refresh_presets()
        self.notify(f"preset {preset.get('name')} applied")
        self.dismiss(True)

    def action_edit(self) -> None:
        """E: edit the selected preset in the preset editor."""
        preset = self.selected()
        if preset is None:
            self.notify("no preset is selected")
            return
        from hyperlab.pages.editor.presets import PresetEditorScreen

        self.app.push_screen(
            PresetEditorScreen(preset, self.family_key, self.lab),
            self._after_edit,
        )

    def _after_edit(self, answer: bool | None) -> None:
        if answer:
            self.changed = True
            self.refresh_presets()

    def action_save_as(self) -> None:
        self.app.push_screen(
            _NamePrompt("Save this launcher as a preset", self._suggested_name()),
            self._save_answer,
        )

    def _suggested_name(self) -> str:
        base = str(self.row.get("name") or "preset")
        return f"{base} copy"

    def _save_answer(self, name: str | None) -> None:
        if not name:
            return
        ok = preset_service.save_user_preset(
            self.lab,
            self.family_key,
            name,
            preset_service.preset_fields_from_model(self.row),
        )
        if not ok:
            self.notify("the preset was not saved")
            return
        self.changed = True
        self.refresh_presets()
        self.notify(f"saved preset {name}")

    def action_cancel(self) -> None:
        self.dismiss(self.changed)


class ContextScreen(ModalScreen[int | None]):
    DEFAULT_CSS = """
    ContextScreen {
        background: $surface;
    }
    ContextScreen .context-shell {
        width: 100%;
        height: 100%;
        padding: $space-2 $space-3;
        background: $surface-container-high;
    }
    ContextScreen .context-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    ContextScreen .context-note {
        color: $on-surface-variant;
        height: 1;
    }
    ContextScreen #context-table {
        height: 1fr;
        min-height: 0;
    }
    ContextScreen .context-foot {
        color: $on-surface-variant;
        height: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("backspace", "cancel", "Back"),
        Binding("enter", "use", "Save"),
        Binding("w", "cursor_up_local", "Up", show=False),
        Binding("s", "cursor_down_local", "Down", show=False),
        Binding("home", "cursor_first", "First", show=False, priority=True),
        Binding("end", "cursor_last", "Last", show=False, priority=True),
    ]

    def __init__(self, row: dict, **kwargs) -> None:
        super().__init__(**kwargs)
        self.row = row

    def compose(self) -> ComposeResult:
        with Vertical(classes="context-shell"):
            yield Static("Context", classes="context-title")
            yield Static(
                f"{self.row.get('name') or '--'}   now {self.row.get('ctx') or '--'} tokens",
                classes="context-note",
            )
            yield DataTable(id="context-table", zebra_stripes=False, cursor_type="row")
            yield Static(
                "enter saves for the next start   esc cancels", classes="context-foot"
            )

    def on_mount(self) -> None:
        table = self.query_one("#context-table", DataTable)
        table.add_column("", width=2)
        table.add_column("SIZE", width=8)
        table.add_column("TOKENS", width=9)
        table.add_column("NOTE", width=36)
        try:
            now = int(float(str(self.row.get("ctx") or 0)))
        except (TypeError, ValueError):
            now = 0
        for index, (value, label) in enumerate(service.CONTEXT_PRESETS):
            note = "tokens"
            if value == 131072:
                note = "tokens, the floor for this engine"
            elif value == 262144:
                note = "tokens, the most KV memory"
            table.add_row(
                "*" if value == now else "",
                label,
                str(value),
                note,
                key=str(index),
            )
        table.focus()
        at = 0
        for index, (value, _label) in enumerate(service.CONTEXT_PRESETS):
            if value == now:
                at = index
        table.move_cursor(row=at)

    def current(self) -> int:
        table = self.query_one("#context-table", DataTable)
        index = max(0, min(table.cursor_row, len(service.CONTEXT_PRESETS) - 1))
        return service.CONTEXT_PRESETS[index][0]

    def action_use(self) -> None:
        self.dismiss(self.current())

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "context-table":
            self.action_use()

    def _move(self, delta: int) -> None:
        table = self.query_one("#context-table", DataTable)
        if table.row_count <= 0:
            return
        row = max(0, min(table.cursor_row + int(delta), table.row_count - 1))
        table.move_cursor(row=row)

    def action_cursor_up_local(self) -> None:
        self._move(-1)

    def action_cursor_down_local(self) -> None:
        self._move(1)

    def action_cursor_first(self) -> None:
        table = self.query_one("#context-table", DataTable)
        if table.row_count:
            table.move_cursor(row=0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#context-table", DataTable)
        if table.row_count:
            table.move_cursor(row=table.row_count - 1)

    def action_cancel(self) -> None:
        self.dismiss(None)


class _NamePrompt(ModalScreen[str | None]):
    """One typed line, used to name a preset."""

    DEFAULT_CSS = """
    _NamePrompt {
        align: center middle;
        background: $surface 80%;
    }
    _NamePrompt .name-box {
        width: 60;
        max-width: 90%;
        height: auto;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    _NamePrompt .name-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, value: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._value = value

    def compose(self) -> ComposeResult:
        from textual.widgets import Input

        with Vertical(classes="name-box"):
            yield Static(self._title, classes="name-title")
            yield Input(value=self._value, id="name-input")

    def on_mount(self) -> None:
        from textual.widgets import Input

        self.query_one("#name-input", Input).focus()

    def on_input_submitted(self, event) -> None:  # noqa: ANN001 - Textual event
        from textual.widgets import Input

        event.stop()
        self.dismiss(self.query_one("#name-input", Input).value.strip() or None)

    def action_cancel(self) -> None:
        self.dismiss(None)
