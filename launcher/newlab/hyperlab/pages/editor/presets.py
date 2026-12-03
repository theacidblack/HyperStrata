"""Preset screens: the family list (PR01) and the preset editor (PR02).

The shipped ``dev/launcher/presets.json`` is read only.  Ctrl+S writes the
user's own file beside the runtime catalog, so a shipped preset is overridden
by name and never rewritten.
"""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab.components import Dialog
from hyperlab.services import archs
from hyperlab.services import models as service
from hyperlab.services import presets as preset_service

# The 15 fields the legacy preset editor drew, in its order.
PRESET_FIELDS: tuple[tuple[str, str, str, float], ...] = (
    ("ctx", "context", "int", 4096),
    ("kv", "KV cache", "kv", 0),
    ("kv_whole", "KV whole", "switch", 0),
    ("kv_rotate", "KV rotate", "switch", 0),
    ("batch", "prefill batch", "int", 128),
    ("window", "window", "int", 1),
    ("tail_skip", "tail skip", "int", 1),
    ("swaps", "expert swaps", "int", 8),
    ("vram_reserve", "VRAM reserve MiB", "int", 64),
    ("temp", "temperature", "float", 0.05),
    ("top_p", "top p", "float", 0.05),
    ("top_k", "top k", "int", 1),
    ("min_p", "min p", "float", 0.01),
    ("presence", "presence", "float", 0.1),
    ("preserve_thinking", "preserve thinking", "switch", 0),
)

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


def canonical_family(family: str) -> str:
    row = archs.arch_row(family)
    return row.preset_family if row else str(family or "")


def shipped_values(lab, family: str, name: str) -> dict[str, Any]:
    """The shipped preset with this name, else the family's first shipped one."""
    rows, _status = preset_service.read_presets(preset_service.preset_file(lab))
    fam = canonical_family(family)
    same = [row for row in rows if str(row.get("family") or "") == fam]
    chosen = next((row for row in same if str(row.get("name") or "") == name), None)
    if chosen is None and same:
        chosen = same[0]
    fields = (chosen or {}).get("fields") or {}
    if not isinstance(fields, dict):
        fields = {}
    return {key: fields.get(key, "") for key, _label, _kind, _step in PRESET_FIELDS}


def preset_detail(row: dict | None, preset: dict | None) -> list[tuple[str, str]]:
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


class PresetScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    PresetScreen {
        background: $surface;
    }
    PresetScreen .preset-shell {
        width: 100%;
        height: 100%;
        padding: $space-2 $space-3;
        background: $surface-container-high;
    }
    PresetScreen .preset-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    PresetScreen .preset-note {
        color: $on-surface-variant;
        height: 1;
    }
    PresetScreen #preset-list {
        height: 2fr;
        min-height: 0;
    }
    PresetScreen #preset-values {
        height: 1fr;
        min-height: 0;
    }
    PresetScreen .preset-foot {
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
        family = service.family_of_row(row)
        self.family_key = family.key if family else str(row.get("family") or "")
        self.family_name = family.display if family else self.family_key or "--"

    def compose(self) -> ComposeResult:
        with Vertical(classes="preset-shell"):
            yield Static("Presets", classes="preset-title")
            yield Static("", id="preset-note", classes="preset-note")
            yield DataTable(id="preset-list", zebra_stripes=False, cursor_type="row")
            yield Static("", id="preset-values")
            yield Static(
                "enter applies (asks)   e edits   n saves as a preset   esc back",
                classes="preset-foot",
            )

    def on_mount(self) -> None:
        table = self.query_one("#preset-list", DataTable)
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
        table = self.query_one("#preset-list", DataTable)
        table.clear()
        current = str(self.row.get("preset") or "")
        for index, preset in enumerate(self.presets):
            fields = preset.get("fields") or {}
            ctx = fields.get("ctx") if isinstance(fields, dict) else ""
            table.add_row(
                "*" if str(preset.get("name") or "") == current else "",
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
            f"TUNING   {self.family_name}   {len(self.presets)} preset(s). "
            "Tuning only: file, name and port stay."
        )
        if self.presets:
            at = self._current_index()
            table.move_cursor(row=at)
            self._show(at)
        else:
            self.query_one("#preset-values", Static).update(
                f"No preset is defined for {self.family_name}."
            )

    def _current_index(self) -> int:
        current = str(self.row.get("preset") or "")
        for index, preset in enumerate(self.presets):
            if str(preset.get("name") or "") == current:
                return index
        return 0

    def selected(self) -> dict | None:
        table = self.query_one("#preset-list", DataTable)
        if not self.presets or table.cursor_row < 0 or table.cursor_row >= len(self.presets):
            return None
        return self.presets[table.cursor_row]

    def _show(self, index: int) -> None:
        body = self.query_one("#preset-values", Static)
        if index < 0 or index >= len(self.presets):
            body.update("")
            return
        preset = self.presets[index]
        entries = preset_detail(self.row, preset)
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
        if event.data_table.id == "preset-list":
            self._show(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "preset-list":
            self.action_apply()

    def _move(self, delta: int) -> None:
        table = self.query_one("#preset-list", DataTable)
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
        table = self.query_one("#preset-list", DataTable)
        if table.row_count:
            table.move_cursor(row=0)
            self._show(0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#preset-list", DataTable)
        if table.row_count:
            row = table.row_count - 1
            table.move_cursor(row=row)
            self._show(row)

    # --- actions -------------------------------------------------------
    def action_apply(self) -> None:
        preset = self.selected()
        if preset is None:
            return
        self.app.push_screen(
            Dialog(
                f"Apply preset {preset.get('name')}?",
                "This replaces the launcher's current tuning. The file, name and port stay.",
                confirm="Apply",
                cancel="Keep",
            ),
            lambda answer: self.apply_answer(preset, answer),
        )

    def apply_answer(self, preset: dict, answer: bool | None) -> None:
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
        preset = self.selected()
        if preset is None:
            self.notify("no preset is selected")
            return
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
            _NamePrompt("New preset name", f"{self.row.get('name') or 'preset'} copy"),
            self.save_current,
        )

    def save_current(self, name: str | None) -> bool:
        """N: save the launcher's tuning as a user preset under a typed name."""
        if not name:
            return False
        ok = preset_service.save_user_preset(
            self.lab,
            self.family_key,
            name,
            preset_service.preset_fields_from_model(self.row),
        )
        if not ok:
            self.notify("the preset was not saved")
            return False
        self.changed = True
        self.refresh_presets()
        self.notify(f"saved preset {name}")
        return True

    def action_cancel(self) -> None:
        self.dismiss(self.changed)


class PresetEditorScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    PresetEditorScreen {
        background: $surface;
    }
    PresetEditorScreen .p-edit-shell {
        width: 100%;
        height: 100%;
        padding: $space-2 $space-3;
        background: $surface-container-high;
    }
    PresetEditorScreen .p-edit-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    PresetEditorScreen .p-edit-note {
        color: $on-surface-variant;
        height: 1;
    }
    PresetEditorScreen #p-edit-table {
        height: 1fr;
        min-height: 0;
    }
    PresetEditorScreen .p-edit-foot {
        color: $on-surface-variant;
        height: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Back"),
        Binding("backspace", "cancel", "Back"),
        Binding("ctrl+s", "save", "Save preset"),
        Binding("g", "reset_ask", "Reset"),
        Binding("enter", "edit", "Edit"),
        Binding("space", "edit", "Edit"),
        Binding("minus", "step(-1)", "Step down"),
        Binding("plus", "step(1)", "Step up"),
        Binding("h", "step(-1)", "Step down"),
        Binding("l", "step(1)", "Step up"),
        Binding("w", "cursor_up_local", "Up", show=False),
        Binding("s", "cursor_down_local", "Down", show=False),
        Binding("home", "cursor_first", "First", show=False, priority=True),
        Binding("end", "cursor_last", "Last", show=False, priority=True),
    ]

    def __init__(self, preset: dict, family: str, lab, **kwargs) -> None:
        super().__init__(**kwargs)
        self.preset = preset
        self.family = canonical_family(family)
        self.lab = lab
        self.preset_name = str(preset.get("name") or "preset")
        fields = preset.get("fields") or {}
        if not isinstance(fields, dict):
            fields = {}
        self.fields: dict[str, Any] = {
            key: fields.get(key, "") for key, _label, _kind, _step in PRESET_FIELDS
        }
        self.dirty = False
        self.saved = False

    # --- composition ---------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="p-edit-shell"):
            yield Static(f"Edit preset {self.preset_name}", classes="p-edit-title")
            yield Static(
                "blank keeps the arch or launcher value; ctrl+s writes it to your presets",
                classes="p-edit-note",
            )
            yield DataTable(id="p-edit-table", zebra_stripes=False, cursor_type="row")
            yield Static(
                "enter edits or toggles   +/- steps   g resets to the shipped   ctrl+s saves",
                classes="p-edit-foot",
            )

    def on_mount(self) -> None:
        table = self.query_one("#p-edit-table", DataTable)
        table.add_column("FIELD", width=22)
        table.add_column("VALUE", width=18)
        table.add_column("KIND", width=7)
        table.focus()
        self.refresh_fields()

    def shown(self) -> list[tuple[str, str, str, float]]:
        family_row = archs.arch_row(self.family)
        can_think = bool(family_row and family_row.preserve_thinking)
        return [
            item
            for item in PRESET_FIELDS
            if item[0] != "preserve_thinking" or can_think
        ]

    def refresh_fields(self) -> None:
        table = self.query_one("#p-edit-table", DataTable)
        table.clear()
        for key, label, kind, _step in self.shown():
            table.add_row(
                catalog.shorten_middle(label, 22),
                catalog.shorten_middle(self.display(key), 18),
                kind,
                key=key,
            )
        if table.row_count:
            table.move_cursor(row=min(table.cursor_row, table.row_count - 1))

    def display(self, key: str) -> str:
        value = self.fields.get(key)
        kind = _kind_of(key)
        if kind == "switch":
            return "on" if _truthy(value) else "off"
        if value in (None, ""):
            return "-"
        return str(value)

    def current_key(self) -> str | None:
        table = self.query_one("#p-edit-table", DataTable)
        keys = [item[0] for item in self.shown()]
        if not keys or table.cursor_row < 0 or table.cursor_row >= len(keys):
            return None
        return keys[table.cursor_row]

    # --- edits ---------------------------------------------------------
    def set_value(self, key: str, value: Any) -> None:
        if key == "ctx" and value not in (None, ""):
            try:
                number = int(float(str(value)))
            except (TypeError, ValueError):
                self.notify("context must be a whole number")
                return
            if number < service.CTX_MIN:
                self.notify(
                    f"context {number} refused: {service.CTX_MIN} is the floor"
                )
                return
            if number > service.CTX_MAX:
                self.notify(f"context {number} refused: the most is {service.CTX_MAX}")
                return
            value = number
        self.fields[key] = value
        self.dirty = True
        self.refresh_fields()

    def step(self, key: str, delta: int) -> None:
        kind = _kind_of(key)
        current = self.fields.get(key)
        if kind == "switch":
            self.set_value(key, not _truthy(current))
            return
        if kind == "kv":
            values = archs.kv_formats(self.family)
            text = str(current or values[0])
            at = values.index(text) if text in values else 0
            self.set_value(key, values[(at + delta) % len(values)])
            return
        if kind == "int":
            try:
                number = int(float(str(current or 0)))
            except (TypeError, ValueError):
                number = 0
            steps = {"ctx": 4096, "batch": 128, "vram_reserve": 64}
            number += steps.get(key, 1) * delta
            if key == "ctx":
                number = max(service.CTX_MIN, min(number, service.CTX_MAX))
            else:
                number = max(0, number)
            self.set_value(key, number)
            return
        try:
            number_f = float(str(current or 0))
        except (TypeError, ValueError):
            number_f = 0.0
        number_f = round(number_f + 0.05 * delta, 2)
        number_f = max(0.0, number_f)
        if key == "top_p":
            number_f = min(1.0, number_f)
        self.set_value(key, number_f)

    def action_step(self, delta: int) -> None:
        key = self.current_key()
        if key:
            self.step(key, delta)

    def action_edit(self) -> None:
        key = self.current_key()
        if key is None:
            return
        kind = _kind_of(key)
        if kind in ("switch", "kv"):
            self.step(key, 1)
            return
        from .prompt import PromptScreen

        value = "" if self.fields.get(key) in (None, "") else str(self.fields.get(key))
        label = next(label for item_key, label, _kind, _step in PRESET_FIELDS if item_key == key)
        self.app.push_screen(
            PromptScreen(label, value, "Blank keeps the arch or launcher value."),
            lambda text: self._typed(key, text),
        )

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "p-edit-table":
            self.action_edit()

    def _move(self, delta: int) -> None:
        table = self.query_one("#p-edit-table", DataTable)
        if table.row_count <= 0:
            return
        row = max(0, min(table.cursor_row + int(delta), table.row_count - 1))
        table.move_cursor(row=row)

    def action_cursor_up_local(self) -> None:
        self._move(-1)

    def action_cursor_down_local(self) -> None:
        self._move(1)

    def action_cursor_first(self) -> None:
        table = self.query_one("#p-edit-table", DataTable)
        if table.row_count:
            table.move_cursor(row=0)

    def action_cursor_last(self) -> None:
        table = self.query_one("#p-edit-table", DataTable)
        if table.row_count:
            table.move_cursor(row=table.row_count - 1)

    def _typed(self, key: str, text: str | None) -> None:
        if text is None:
            return
        kind = _kind_of(key)
        if kind == "int":
            try:
                self.set_value(key, int(float(text)) if text else "")
            except (TypeError, ValueError):
                self.notify("enter a whole number")
            return
        if kind == "float":
            try:
                self.set_value(key, float(text) if text else "")
            except (TypeError, ValueError):
                self.notify("enter a number")
            return
        self.set_value(key, text)

    # --- reset and save ------------------------------------------------
    def reset(self) -> bool:
        """G: the values of the shipped template for this family."""
        values = shipped_values(self.lab, self.family, self.preset_name)
        if not values:
            self.notify("no shipped preset is defined for this family")
            return False
        self.fields.update({key: values[key] for key, _l, _k, _s in PRESET_FIELDS})
        self.dirty = True
        self.refresh_fields()
        self.notify("reset to the standard values; ctrl+s saves")
        return True

    def action_reset_ask(self) -> None:
        self.app.push_screen(
            Dialog(
                f"Reset {self.preset_name} to the shipped values?",
                "Ctrl+S still writes your own file; the shipped preset is never edited.",
                confirm="Reset",
                cancel="Keep",
            ),
            lambda answer: self.reset() if answer else None,
        )

    def action_save(self) -> bool:
        return self.save()

    def save(self) -> bool:
        ok = preset_service.save_user_preset(self.lab, self.family, self.preset_name, self.fields)
        if not ok:
            self.notify("the preset was not saved")
            return False
        self.dirty = False
        self.saved = True
        self.notify(f"saved preset {self.preset_name} to {preset_service.user_preset_file(self.lab).name}")
        return True

    def action_cancel(self) -> None:
        self.dismiss(self.saved)


def _kind_of(key: str) -> str:
    for item_key, _label, kind, _step in PRESET_FIELDS:
        if item_key == key:
            return kind
    return "text"


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("on", "true", "1", "yes")


class _NamePrompt(ModalScreen[str | None]):
    """One typed name."""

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
