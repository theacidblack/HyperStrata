"""Editor page: one model row, fields by family, save to catalog and run config."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import DataTable, Static

from hyperlab import catalog
from hyperlab import keymap
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog
from hyperlab.pages.base import LabPage
from hyperlab.services import models as service
from . import layout as editor_layout
from .panels.editor_fields.panel import EditorFieldsPanel
from .panels.flag_reference.panel import FIELD_FOR_FLAG as _FIELD_FOR_FLAG
from .panels.flag_reference.panel import FlagReferencePanel
from .picker import CandidateScreen

KEEP_ON_RESET = (
    "gguf",
    "arch",
    "quant",
    "nextn",
    "name",
    "title",
    "id",
    "variant",
    "family",
    "preset",
    "size",
    "source",
    "stage_ahead",
    "cpu_share",
    "args",
    "port",
    "mmproj",
    "vision",
    "draft_model",
)


class EditorPage(LabPage):
    PAGE_NAME = "Editor"
    # The shell owns w/s as movement on every page.  The editor's own key table
    # still lists s as save, which would shadow that; Ctrl+S and Esc are the
    # save keys here, so s stays Down like the footer says.
    BINDINGS = [
        Binding("s", "cursor_down_local", "Down", show=False)
        if str(binding.key) == "s"
        else binding
        for binding in keymap.page_bindings("editor")
    ]

    DEFAULT_CSS = """
    EditorPage .editor-summary {
        color: $on-surface-variant;
        height: auto;
        max-height: 5;
    }
    EditorPage .editor-help {
        color: $on-surface-variant;
        height: auto;
        max-height: 2;
    }
    EditorPage #editor-body {
        height: 1fr;
        min-height: 0;
        padding: 0;
    }
    EditorPage #editor-grid {
        layout: grid;
        grid-size: 2 1;
        grid-columns: 1fr 1fr;
        grid-rows: 1fr;
        grid-gutter: 0 $space-2;
        height: 1fr;
        min-height: 0;
    }
    EditorPage EditorFieldsPanel {
        height: 1fr;
        min-height: 0;
    }
    EditorPage FlagReferencePanel {
        height: 1fr;
        min-height: 0;
    }
    """

    def __init__(self, model_id: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_id = model_id
        self.model_row: dict | None = None
        self._focus = "fields"
        self._ref_for: int | None = None
        self._label_width = 0
        self._saved_fp = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Model editor", classes="title")
            yield Static("", id="editor-state", classes="subtitle")
        yield Static("", id="editor-summary", classes="editor-summary")
        with Vertical(id="editor-body"):
            with Container(id="editor-grid"):
                yield EditorFieldsPanel()
                yield FlagReferencePanel()
        yield Static("", id="editor-help", classes="editor-help")

    #: Two panes side by side from this width; below it they stack, left first.
    WIDE_COLUMNS = 120

    def _fit(self) -> None:
        """Two bounded panes: side by side when wide, stacked when narrow."""
        try:
            grid = self.query_one("#editor-grid")
            fields = self.query_one(EditorFieldsPanel)
            reference = self.query_one(FlagReferencePanel)
            fields_table = self.query_one("#editor-fields", DataTable)
            flags_table = self.query_one("#editor-reference", DataTable)
            summary = self.query_one("#editor-summary", Static)
            help_line = self.query_one("#editor-help", Static)
        except Exception:  # noqa: BLE001 - not composed yet
            return
        width = self.app.size.width or 120
        wide = width >= self.WIDE_COLUMNS
        grid.styles.layout = "grid"
        grid.styles.height = "1fr"
        grid.styles.min_height = 0
        grid.styles.grid_size_columns = 2 if wide else 1
        grid.styles.grid_size_rows = 1 if wide else 2
        grid.styles.grid_columns = "1fr 1fr" if wide else "1fr"
        grid.styles.grid_rows = "1fr" if wide else "1fr 1fr"
        panel_width = (width - 4) // 2 if wide else width - 2
        self._label_width = editor_layout.label_width(panel_width)
        for panel in (fields, reference):
            panel.set_label_width(self._label_width)
            panel.styles.height = "1fr"
            panel.styles.min_height = 0
        for table in (fields_table, flags_table):
            table.styles.height = "1fr"
            table.styles.min_height = 0
            table.styles.max_height = "100%"
        # The essentials pane keeps the room it needs on a narrow window; the
        # summary is the first thing to go, not a control.
        summary.styles.display = "block" if wide else "none"
        help_line.styles.max_height = 2

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self._fit()

    def load(self, model_id: str) -> None:
        self.model_id = model_id
        self.model_row = service.find_row(getattr(self.app, "lab_paths", None), model_id)
        self._saved_fp = self._fingerprint(self.model_row)
        self.reload()
        # Opening a model is an explicit move into this view; the shell must
        # sit on the page level so the footer names this view's keys and the
        # row cursor is live.  A plain reload never calls this.
        setter = getattr(self.app, "set_level", None)
        if callable(setter):
            try:
                setter("page")
            except Exception:  # noqa: BLE001 - a page built without the shell
                pass
        try:
            self.query_one("#editor-fields", DataTable).focus()
        except Exception:  # noqa: BLE001 - the table mounts after the first frame
            pass

    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    @staticmethod
    def _fingerprint(row: dict | None) -> str:
        """A stable snapshot of the row, so the page can say it is dirty."""
        import json

        if row is None:
            return ""
        return json.dumps(row, sort_keys=True, default=str)

    def _dirty(self) -> bool:
        return bool(self.model_row) and self._fingerprint(self.model_row) != self._saved_fp

    def reload(self) -> None:
        self._fit()
        if self.model_row is None and self.model_id:
            self.model_row = service.find_row(self._lab(), self.model_id)
        row = self.model_row
        state = self.query_one("#editor-state", Static)
        summary = self.query_one("#editor-summary", Static)
        if row is None:
            state.update("no model")
            summary.update("Open a row from the Models page.")
            return
        model_state = service.model_state(row)
        if self._dirty():
            state.update(
                f"{row.get('name') or '--'}   UNSAVED CHANGES   Ctrl+S or Esc saves"
            )
        else:
            state.update(f"{row.get('name') or '--'}   saved {row.get('saved') or 'not yet'}")
        family = service.family_of_row(row)
        family_name = family.display if family else "--"
        build = catalog.load_build(self._lab())
        lane = catalog.lane_text(build.lane)
        header = service.header_for(str(row.get("gguf") or ""))
        if header.readable and header.nextn > 0:
            mtp = (
                f"draft block (MTP, {header.nextn} heads): window {row.get('window')}, "
                f"lookup {row.get('lookup')}, guesses the first {row.get('draft_vocab')} ids"
            )
        else:
            draft = row.get("draft_model") or "none"
            mtp = f"no draft block; draft model {draft}"
        gguf = str(row.get("gguf") or "")
        file_name = catalog.shorten_middle(Path(gguf).name, 52) if gguf else "no file"
        lines = [
            f"{row.get('name') or '--'}   family {family_name}   arch {row.get('arch') or '--'}",
            f"file {file_name}   {model_state.word}"
            + (f"   {model_state.reason}" if model_state.reason else ""),
            mtp,
        ]
        kv = str(row.get("kv") or "q4_0")
        if row.get("preset"):
            lines.insert(
                1,
                f"preset {row.get('preset')}: {row.get('ctx') or '--'} ctx, KV {kv}, "
                f"batch {row.get('batch') or '--'}, port {row.get('port') or '--'}",
            )
        hint = self._lane_hint(kv, row.get("ctx"))
        if hint:
            lines.append(f"lane {hint}")
        elif lane:
            lines.append(f"lane {lane}: {kv} KV at {row.get('ctx')} ctx")
        summary.update("\n".join(lines))
        self._ref_for = None
        self.query_one(EditorFieldsPanel).reload()
        self._show_reference()

    def _lane_hint(self, kv: str, ctx) -> str:
        """The card's lane sentence, else '' when no lane is known."""
        try:
            from hyperlab.services import lane_advice
        except Exception:  # noqa: BLE001 - an optional hint
            return ""
        build = catalog.load_build(self._lab())
        lane = getattr(build, "lane", "")
        if not lane:
            return ""
        try:
            number = int(float(str(ctx or 0)))
        except (TypeError, ValueError):
            number = 0
        try:
            return lane_advice.lane_hint(lane, kv, number)
        except Exception:  # noqa: BLE001 - a hint never stops the editor
            return ""

    # --- reference and help -------------------------------------------
    def on_data_table_row_highlighted(self, event) -> None:  # noqa: ANN001
        if event.data_table.id == "editor-fields":
            self._focus = "fields"
            self._show_reference()
        elif event.data_table.id == "editor-reference":
            self.query_one("#editor-help", Static).update(
                self.query_one(FlagReferencePanel).help_text()
            )

    def on_data_table_row_selected(self, event) -> None:  # noqa: ANN001
        """A focused table owns Enter; route it to the pane the page draws."""
        if event.data_table.id == "editor-reference":
            self._focus = "flags"
            self._flag_action()
        elif event.data_table.id == "editor-fields":
            self._focus = "fields"
            item = self.query_one(EditorFieldsPanel).current_row()
            if item is not None:
                self._edit_key(item.key)

    def _show_reference(self) -> None:
        panel = self.query_one(EditorFieldsPanel)
        reference = self.query_one(FlagReferencePanel)
        item = panel.current_row()
        self._pane()
        if self.model_row is not None and self._ref_for != id(self.model_row):
            reference.show(self.model_row)
            self._ref_for = id(self.model_row)
        if self._focus == "fields" and item is not None:
            reference.select_for_field(item.key)
        help_line = self.query_one("#editor-help", Static)
        if self._focus == "flags":
            help_line.update(reference.help_text())
        elif item is None:
            help_line.update("")
        elif item.ok:
            help_line.update(item.help)
        else:
            help_line.update(f"n/a: {item.reason}")
        try:
            setter = getattr(self.app, "set_selection_hint", None)
        except Exception:  # noqa: BLE001 - a page built without an app
            setter = None
        if callable(setter):
            try:
                setter(self.selection_hint())
            except Exception:  # noqa: BLE001 - a hint never stops an edit
                pass

    # --- cursor hooks ---------------------------------------------------
    def _pane(self) -> str:
        """The pane the keyboard is really in: the focused table, not a flag."""
        try:
            focused = self.app.focused
        except Exception:  # noqa: BLE001 - before the first frame
            focused = None
        if getattr(focused, "id", "") == "editor-reference":
            self._focus = "flags"
        elif getattr(focused, "id", "") == "editor-fields":
            self._focus = "fields"
        return self._focus

    def _table(self):
        pane = self._pane()
        table_id = "#editor-reference" if pane == "flags" else "#editor-fields"
        try:
            return self.query_one(table_id, DataTable)
        except Exception:  # noqa: BLE001 - not composed yet
            return None

    def _select_row(self, index: int) -> bool:
        table = self._table()
        if table is None or table.row_count <= 0:
            return False
        row = max(0, min(int(index), table.row_count - 1))
        table.move_cursor(row=row)
        self._show_reference()
        return True

    def at_first_row(self) -> bool:
        table = self._table()
        return table is None or table.row_count <= 0 or table.cursor_row <= 0

    def move_cursor(self, delta: int) -> bool:
        table = self._table()
        if table is None or table.row_count <= 0:
            return False
        return self._select_row(table.cursor_row + int(delta))

    def page_move(self, direction: int) -> bool:
        table = self._table()
        if table is None:
            return False
        step = max(1, int(table.size.height or 10) - 2)
        return self.move_cursor(int(direction) * step)

    def cursor_home(self) -> bool:
        if self._pane() == "fields":
            panel = self.query_one(EditorFieldsPanel)
            for index, key in enumerate(getattr(panel, "keys", [])):
                if key:
                    return self._select_row(index)
        return self._select_row(0)

    def cursor_end(self) -> bool:
        if self._pane() == "fields":
            panel = self.query_one(EditorFieldsPanel)
            keys = list(getattr(panel, "keys", []))
            for index in range(len(keys) - 1, -1, -1):
                if keys[index]:
                    return self._select_row(index)
        table = self._table()
        if table is None:
            return False
        return self._select_row(table.row_count - 1)

    def selection_hint(self) -> str:
        """The field or flag under the cursor, with its plain help line."""
        if self.model_row is None:
            return ""
        try:
            panel = self.query_one(EditorFieldsPanel)
            item = panel.current_row()
        except Exception:  # noqa: BLE001 - not composed yet
            return ""
        if item is None:
            return ""
        value = str(getattr(item, "value", "") or "").strip()
        line = f"{item.label}: {value}" if value else str(item.label)
        help_text = str(getattr(item, "help", "") or "").strip()
        if not getattr(item, "ok", True):
            help_text = str(getattr(item, "reason", "") or "not available here")
        return f"{line}\n{help_text}" if help_text else line

    def action_cursor_up_local(self) -> None:
        self.move_cursor(-1)

    def action_cursor_down_local(self) -> None:
        self.move_cursor(1)

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """Home/End belong to the editor pane, never the hidden Models table.

        The focused row table would otherwise take the key first (or, worse,
        the shell would send it to the Models tab behind this view).
        """
        if event.key in ("home", "end") and self.model_id:
            focused = self.app.focused
            if focused is not None and focused.__class__.__name__ == "Input":
                return
            event.stop()
            event.prevent_default()
            if event.key == "home":
                self.cursor_home()
            else:
                self.cursor_end()
            return
        # The shell's w/s movement must reach the editor's own table, not the
        # hidden Models table behind it and not the save binding the key table
        # still names.  Ctrl+S and Esc are the save keys.
        if event.key in ("w", "s") and self.model_id:
            focused = self.app.focused
            if focused is not None and focused.__class__.__name__ == "Input":
                return
            if getattr(focused, "id", "") in ("editor-fields", "editor-reference"):
                event.stop()
                event.prevent_default()
                self.move_cursor(-1 if event.key == "w" else 1)

    def action_toggle_focus(self) -> None:
        """F: the fields pane and the flag pane take turns."""
        self._focus = "flags" if self._pane() == "fields" else "fields"
        if self._focus == "flags":
            self.query_one(FlagReferencePanel).focus_table()
        else:
            self.query_one("#editor-fields", DataTable).focus()
        self._show_reference()

    # --- edits ---------------------------------------------------------
    def _not_saved(self, message: str) -> None:
        """One sentence on screen and in the toast; the values stay as typed."""
        text = "not saved: " + message
        self.notify(message)
        try:
            self.query_one("#editor-help", Static).update(text)
        except Exception:  # noqa: BLE001 - the first frame may not be there
            pass

    @staticmethod
    def _range_note(key: str) -> str:
        """The allowed range for one numeric field, else ''."""
        spec = service.field_spec(key) if key else None
        if spec is None or spec.kind not in ("int", "float"):
            return ""
        low, high = spec.minimum, spec.maximum
        if low is not None and high is not None:
            return f"allowed {low:g} to {high:g}"
        if low is not None:
            return f"allowed at least {low:g}"
        if high is not None:
            return f"allowed at most {high:g}"
        return ""

    def _store(self) -> bool:
        if self.model_row is None:
            return False
        from hyperlab.services import args as args_service

        # The field twins and the args map are written together, so the flag
        # pane never keeps showing the value a field just replaced.
        try:
            args_service.sync_fields_to_args(self.model_row)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self._not_saved(str(exc))
            return False
        try:
            result = service.store_row(self._lab(), self.model_row)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self._not_saved(str(exc))
            return False
        error = service.write_failed(result)
        if error:
            self._not_saved(error)
            return False
        return True

    def _changed(self, ok: bool, reason: str = "", key: str = "") -> None:
        if not ok:
            range_note = self._range_note(key)
            self._not_saved(f"{reason} ({range_note})" if range_note else reason)
            return
        pane = self._pane()
        keep = self.query_one(EditorFieldsPanel).current_key() if pane == "fields" else ""
        if not self._store():
            # A failed write keeps the screen and the value the user just typed.
            return
        self.reload()
        if keep:
            try:
                self.query_one(EditorFieldsPanel).select_key(keep)
            except Exception:  # noqa: BLE001 - the cursor is a nicety
                pass
            self._show_reference()

    def action_step(self, delta: int) -> None:
        if self._focus == "flags":
            self._step_flag(delta)
            return
        item = self.query_one(EditorFieldsPanel).current_row()
        if item is None or self.model_row is None:
            return
        ok, reason = service.adjust_field(self.model_row, item.key, delta)
        self._changed(ok, reason, item.key)

    def _step_flag(self, delta: int) -> None:
        from hyperlab.services import flags as flag_service

        if self.model_row is None:
            return
        flag_row = self.query_one(FlagReferencePanel).selected()
        if flag_row is None:
            self.notify("no flag is selected")
            return
        ok = flag_service.step_flag(self.model_row, flag_row, delta)
        if not ok:
            self.notify("this flag does not step here")
            return
        self._changed(True)

    def action_edit(self) -> None:
        if self.model_row is None:
            return
        if self._focus == "flags":
            self._flag_action()
            return
        item = self.query_one(EditorFieldsPanel).current_row()
        if item is None:
            return
        self._edit_key(item.key)

    def _edit_key(self, key: str) -> None:
        """The one edit path a field uses; the flag pane calls the same one."""
        if self.model_row is None:
            return
        item = next(
            (entry for entry in service.editor_rows(self.model_row) if entry.key == key),
            None,
        )
        if item is None:
            return
        if item.key == "draft_model" and editor_layout.draft_file_allowed(self.model_row):
            # With the native MTP block off, the file is the draft path even
            # when the service still sees the block in the file.
            self._open_picker("draft")
            return
        if item.key == "vision":
            state = editor_layout.vision_state(self.model_row, self._lab())
            if not state.available:
                self.notify(state.note)
                return
        if not item.ok:
            self.notify(f"n/a: {item.reason}")
            return
        if item.kind == "switch":
            ok, reason = service.set_field(
                self.model_row, item.key, not service.is_on(self.model_row, item.key)
            )
            self._changed(ok, reason)
            return
        if item.key == "mmproj":
            self._open_picker("mmproj")
            return
        body = item.help
        range_note = self._range_note(item.key)
        if range_note:
            body = f"{body}  ({range_note})"
        if item.kind == "choice" and item.key == "kv":
            family = service.family_of_row(self.model_row)
            choices = ", ".join(family.kv_formats) if family else "q4_0"
            body = f"{item.help}  ({choices})"
        elif item.kind == "choice" and item.key == "family":
            body = "qwen36, flint or inkling2"
        self.app.push_screen(
            _prompt(item.label, item.value if item.value != "-" else "", body),
            lambda value: self._apply(item.key, value),
        )

    def _flag_action(self) -> None:
        """Enter on a reference row: switch, closed set, a field, else the flag box."""
        from hyperlab.services import flags as flag_service

        if self.model_row is None:
            return
        flag_row = self.query_one(FlagReferencePanel).selected()
        if flag_row is None:
            self.notify("no flag is selected")
            return
        ok, why = flag_service.availability(self.model_row, flag_row)
        if not ok:
            self.notify(why)
            return
        values = flag_service.flag_values(flag_service.arch_for_row(self.model_row), flag_row)
        if flag_row.kind == "switch" or values:
            self._step_flag(1)
            return
        key = _FIELD_FOR_FLAG.get(flag_row.name, "")
        if key:
            self._edit_key(key)
            return
        current = flag_service.flag_value(self.model_row, flag_row)
        self.app.push_screen(
            _prompt(
                flag_row.name,
                "" if current == "-" else current,
                flag_service.help_line(flag_row),
            ),
            lambda value: self._apply_flag(flag_row, value),
        )

    def _apply_flag(self, flag_row, value: str | None) -> None:
        from hyperlab.services import flags as flag_service

        if value is None or self.model_row is None:
            return
        ok, reason = flag_service.set_flag_value(self.model_row, flag_row, value)
        self._changed(ok, reason, _FIELD_FOR_FLAG.get(flag_row.name, ""))

    def action_clear_flag(self) -> None:
        """X: back to the engine default; a switch goes off."""
        from hyperlab.services import flags as flag_service

        if self.model_row is None:
            return
        if self._focus != "flags":
            self.notify("F opens the flag pane first")
            return
        flag_row = self.query_one(FlagReferencePanel).selected()
        if flag_row is None:
            self.notify("no flag is selected")
            return
        if flag_row.env or flag_row.test or flag_row.src:
            self.notify("this row is read only")
            return
        ok, why = flag_service.availability(self.model_row, flag_row)
        if not ok:
            self.notify(why)
            return
        from hyperlab.services import args as args_service

        if flag_row.name in args_service.ARG_FIELD_PAIRS or flag_row.name == flag_service.NO_DRAFT:
            self.notify(
                f"{flag_row.name} always carries a value; Enter sets a new one"
            )
            return
        value = "off" if flag_row.kind == "switch" else ""
        ok, reason = flag_service.set_flag_value(self.model_row, flag_row, value)
        if ok:
            self.notify(f"{flag_row.name} cleared")
        self._changed(ok, reason, _FIELD_FOR_FLAG.get(flag_row.name, ""))

    def action_presets(self) -> None:
        if self.model_row is None:
            return
        from .presets import PresetScreen

        self.app.push_screen(
            PresetScreen(self.model_row, self._lab()),
            self._after_presets,
        )

    def _after_presets(self, answer: bool | None) -> None:
        if answer and self.model_row is not None:
            self.model_row = service.find_row(self._lab(), self.model_id) or self.model_row
            self.reload()

    def _apply(self, key: str, value: str | None) -> None:
        if value is None or self.model_row is None:
            return
        ok, reason = service.set_field(self.model_row, key, value)
        self._changed(ok, reason, key)

    def _open_picker(self, kind: str) -> None:
        if self.model_row is None:
            return
        lab = self._lab()
        if kind == "draft":
            candidates = service.draft_candidates(lab, self.model_row)
            if not candidates:
                ok, reason = service.field_availability(self.model_row, "draft_model")
                self.notify(reason if not ok else "no draft file is near this model")
                return
            title = "draft"
        else:
            candidates = service.projector_candidates(lab, self.model_row)
            if not candidates:
                ok, reason = service.field_availability(self.model_row, "mmproj")
                self.notify(reason if not ok else "no projector is near this model")
                return
            title = "mmproj"
        self.app.push_screen(
            CandidateScreen(title, candidates),
            lambda path: self._use_candidate(kind, path),
        )

    def _use_candidate(self, kind: str, path: str | None) -> None:
        if path is None or self.model_row is None:
            return
        if kind == "draft":
            ok, reason = service.use_draft(self.model_row, path)
        else:
            ok, reason = service.use_projector(self.model_row, path)
        self._changed(ok, reason)

    def action_pictures(self) -> None:
        if self.model_row is None:
            return
        state = editor_layout.vision_state(self.model_row, self._lab())
        if not state.available:
            self.notify(state.note)
            return
        if service.is_on(self.model_row, "vision"):
            ok, reason = service.use_projector(self.model_row, "")
            word = "off"
        else:
            gguf = str(self.model_row.get("gguf") or "")
            projector = service.find_projector(gguf)
            if not projector:
                self.notify("no picture projector (mmproj) is paired with this file")
                return
            ok, reason = service.use_projector(self.model_row, projector)
            word = "on"
        self._changed(ok, reason)
        if ok:
            self.notify(f"pictures {word} for {self.model_row.get('name')}")

    def action_standard(self) -> None:
        if self.model_row is None:
            return
        self.app.push_screen(
            Dialog(
                "Reset to the standard preset?",
                "Context, sampling and the tuning fields return to the family "
                "defaults. The file, family, name, preset, port, pictures and the "
                "flags this editor does not show stay as they are.",
                confirm="Reset",
                cancel="Keep",
            ),
            self._reset_answer,
        )

    def _reset_answer(self, answer: bool | None) -> None:
        if not answer or self.model_row is None:
            return
        family = service.family_of_row(self.model_row)
        if family is None:
            self.notify("this row has no family, so there is no standard to return to")
            return
        keep = {key: self.model_row.get(key) for key in KEEP_ON_RESET}
        defaults = service.family_defaults(family)
        self.model_row.clear()
        self.model_row.update(defaults)
        self.model_row.update(keep)
        if keep.get("mmproj"):
            self.model_row["mmproj"] = keep["mmproj"]
            self.model_row["vision"] = bool(keep.get("vision"))
        pane = self._pane()
        keep_key = self.query_one(EditorFieldsPanel).current_key() if pane == "fields" else ""
        if not self._store():
            # Keep the reset values on screen; the sentence already names why.
            return
        self.reload()
        if keep_key:
            try:
                self.query_one(EditorFieldsPanel).select_key(keep_key)
            except Exception:  # noqa: BLE001 - the cursor is a nicety
                pass
        self.notify("standard values restored; the file, family and port stay")

    def _save(self, message: str | None = None) -> bool:
        if self.model_row is None:
            return False
        result = service.save_editor(self._lab(), self.model_row)
        if not result.ok:
            self.notify(result.errors[0])
            self.query_one("#editor-help", Static).update(
                "not saved: " + "; ".join(result.errors[:3])
            )
            return False
        self.model_row = service.find_row(self._lab(), str(self.model_row.get("id") or ""))
        self._saved_fp = self._fingerprint(self.model_row)
        self.notify(message or result.message)
        self.reload()
        return True

    def action_save(self) -> ActionResult:
        ok = self._save()
        return ActionResult(ok, "saved" if ok else "not saved")

    def action_save_back(self) -> None:
        if not self._save():
            return
        self.app.action_show_page("models")

    def action_save_run(self) -> None:
        if not self._save():
            return
        row = self.model_row or {}
        self.app.push_screen(
            Dialog(
                f"Run {row.get('name') or 'this model'}?",
                "Save the launcher, then start it through the server service on its port.",
                confirm="Run",
                cancel="Cancel",
            ),
            self._run_answer,
        )

    def _run_answer(self, answer: bool | None) -> None:
        if answer:
            self.run_model()

    def run_model(self) -> ActionResult:
        if self.model_row is None:
            return ActionResult(False, "no model is open")
        from hyperlab.services import server as server_service

        service_ = server_service.get_service(self._lab())
        try:
            if service_.is_alive():
                message = "a server is already running; stop it first"
                self.notify(message)
                return ActionResult(False, message)
            result = service_.start(self.model_row)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            message = f"the model did not start: {exc}"
            self.notify(message)
            return ActionResult(False, message)
        self.notify(result.message)
        return result

    def action_copy(self) -> None:
        if self.model_row is None:
            return
        from hyperlab.pages.models.page import ModelsPage

        try:
            page = self.app.query_one("#page-models", ModelsPage)
        except Exception:  # noqa: BLE001 - the editor needs the Models page
            page = None
        if page is not None and page.is_running(self.model_row):
            self.notify(f"stop {self.model_row.get('name')} first: it is running")
            return
        name = f"{self.model_row.get('name') or 'Model'} copy"
        self.app.push_screen(
            _prompt(
                "Copy name",
                name,
                "The copy keeps every field and its flags. The file stays shared.",
            ),
            self._copy_answer,
        )

    def _copy_answer(self, name: str | None) -> None:
        if not name or self.model_row is None:
            return
        from hyperlab.pages.models.page import ModelsPage

        page = self.app.query_one("#page-models", ModelsPage)
        result = page.copy(self.model_row, name)
        if not result.ok:
            self.notify(result.message)
            return
        copy = result.data
        if isinstance(copy, dict):
            self.model_id = str(copy.get("id") or "")
            self.model_row = copy
            self.reload()
        self.notify(result.message)

    def action_remove(self) -> None:
        if self.model_row is None:
            return
        self.app.push_screen(
            Dialog(
                f"Remove {self.model_row.get('name')}?",
                "The model file stays on disk. The launcher row is removed.",
                confirm="Remove",
                cancel="Keep",
            ),
            self._remove_answer,
        )

    def _remove_answer(self, answer: bool | None) -> None:
        if not answer or self.model_row is None:
            return
        model_id = str(self.model_row.get("id") or "")
        from hyperlab.pages.models.page import ModelsPage

        page = self.app.query_one("#page-models", ModelsPage)
        if page.is_running(self.model_row):
            self.notify(f"stop {self.model_row.get('name')} first: it is running")
            return
        service.remove_row(self._lab(), model_id)
        self.model_row = None
        self.app.action_show_page("models")


def _prompt(title: str, value: str, body: str):
    from .prompt import PromptScreen

    return PromptScreen(title, value, body)
