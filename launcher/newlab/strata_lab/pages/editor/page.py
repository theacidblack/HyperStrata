"""Editor page: one model row, fields by family, save to catalog and run config."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from strata_lab import catalog
from strata_lab.actions import ActionResult
from strata_lab.components import Dialog
from strata_lab.pages.base import LabPage
from strata_lab.services import models as service
from .panels.editor_fields.panel import EditorFieldsPanel
from .panels.flag_reference.panel import FlagReferencePanel
from .picker import CandidateScreen

KEEP_ON_RESET = ("gguf", "arch", "quant", "nextn", "name", "title", "id", "port", "mmproj", "vision")


class EditorPage(LabPage):
    PAGE_NAME = "Editor"
    BINDINGS = [
        Binding("escape", "save_back", "Save and back"),
        Binding("ctrl+s", "save", "Save"),
        Binding("enter", "edit", "Edit"),
        Binding("space", "edit", "Edit"),
        Binding("minus", "step(-1)", "Step down"),
        Binding("plus", "step(1)", "Step up"),
        Binding("h", "step(-1)", "Step down"),
        Binding("l", "step(1)", "Step up"),
        Binding("v", "pictures", "Pictures"),
        Binding("g", "standard", "Standard"),
        Binding("r", "save_run", "Save and make run config"),
        Binding("c", "copy", "Copy"),
        Binding("delete", "remove", "Remove"),
    ]

    DEFAULT_CSS = """
    EditorPage .editor-summary {
        color: $on-surface-variant;
        height: auto;
    }
    EditorPage .editor-help {
        color: $on-surface-variant;
        height: auto;
    }
    """

    def __init__(self, model_id: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_id = model_id
        self.model_row: dict | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Model editor", classes="title")
            yield Static("", id="editor-state", classes="subtitle")
        yield Static("", id="editor-summary", classes="editor-summary")
        with Horizontal(classes="panel-grid"):
            yield EditorFieldsPanel()
            yield FlagReferencePanel()
        yield Static("", id="editor-help", classes="editor-help")

    def load(self, model_id: str) -> None:
        self.model_id = model_id
        self.model_row = service.find_row(getattr(self.app, "lab_paths", None), model_id)
        self.reload()

    def _lab(self):
        return getattr(self.app, "lab_paths", None)

    def reload(self) -> None:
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
        state.update(f"{row.get('name') or '--'}   saved {row.get('saved') or 'not yet'}")
        family = service.family_of_row(row)
        family_name = family.display if family else "--"
        build = catalog.load_build(self._lab())
        lane = catalog.lane_text(build.lane)
        header = service.header_for(str(row.get("gguf") or ""))
        if header.readable and header.nextn > 0:
            mtp = (
                f"mtp MTP block ({header.nextn} nextn): window {row.get('window')}, "
                f"lookup {row.get('lookup')}, guesses the first {row.get('draft_vocab')} ids"
            )
        else:
            draft = row.get("draft_model") or "none"
            mtp = f"mtp no block; draft head {draft}"
        lines = [
            f"{row.get('name') or '--'}   {row.get('family') or '--'} / {row.get('arch') or '--'}",
            f"file {model_state.word}" + (f"   {model_state.reason}" if model_state.reason else ""),
            mtp,
        ]
        if lane:
            lines.append(f"lane {lane}: {row.get('kv') or 'q4_0'} KV at {row.get('ctx')} ctx")
        summary.update("\n".join(lines))
        self.query_one(EditorFieldsPanel).reload()
        self._show_reference()

    # --- reference and help -------------------------------------------
    def on_data_table_row_highlighted(self, event) -> None:  # noqa: ANN001
        if event.data_table.id == "editor-fields":
            self._show_reference()

    def _show_reference(self) -> None:
        panel = self.query_one(EditorFieldsPanel)
        self.query_one(FlagReferencePanel).show(panel.current_row())
        item = panel.current_row()
        help_line = self.query_one("#editor-help", Static)
        if item is None:
            help_line.update("")
        elif item.ok:
            help_line.update(item.help)
        else:
            help_line.update(f"n/a: {item.reason}")

    # --- edits ---------------------------------------------------------
    def _store(self) -> None:
        if self.model_row is None:
            return
        try:
            service.store_row(self._lab(), self.model_row)
        except OSError as exc:
            self.notify(f"not saved: {exc}")

    def _changed(self, ok: bool, reason: str = "") -> None:
        if not ok:
            self.notify(reason)
            return
        self._store()
        self.reload()

    def action_step(self, delta: int) -> None:
        item = self.query_one(EditorFieldsPanel).current_row()
        if item is None or self.model_row is None:
            return
        ok, reason = service.adjust_field(self.model_row, item.key, delta)
        self._changed(ok, reason)

    def action_edit(self) -> None:
        if self.model_row is None:
            return
        panel = self.query_one(EditorFieldsPanel)
        item = panel.current_row()
        if item is None:
            return
        if item.kind == "switch":
            ok, reason = service.set_field(
                self.model_row, item.key, not service.is_on(self.model_row, item.key)
            )
            self._changed(ok, reason)
            return
        if item.key == "draft_model":
            self._open_picker("draft")
            return
        if item.key == "mmproj":
            self._open_picker("mmproj")
            return
        body = item.help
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

    def _apply(self, key: str, value: str | None) -> None:
        if value is None or self.model_row is None:
            return
        ok, reason = service.set_field(self.model_row, key, value)
        self._changed(ok, reason)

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
        if service.is_on(self.model_row, "vision"):
            ok, reason = service.use_projector(self.model_row, "")
        else:
            gguf = str(self.model_row.get("gguf") or "")
            projector = service.find_projector(gguf)
            if not projector:
                self.notify("no picture projector (mmproj) is paired with this file")
                return
            ok, reason = service.use_projector(self.model_row, projector)
        self._changed(ok, reason)

    def action_standard(self) -> None:
        if self.model_row is None:
            return
        self.app.push_screen(
            Dialog(
                "Reset to the standard preset?",
                "The file, port and pictures stay. The other values return to the family defaults.",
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
            return
        keep = {key: self.model_row.get(key) for key in KEEP_ON_RESET}
        defaults = service.family_defaults(family)
        self.model_row.clear()
        self.model_row.update(keep)
        self.model_row.update(defaults)
        if keep.get("mmproj"):
            self.model_row["mmproj"] = keep["mmproj"]
            self.model_row["vision"] = bool(keep.get("vision"))
        self._store()
        self.reload()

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
        self.notify(message or result.message)
        self.reload()
        return True

    def action_save(self) -> ActionResult:
        ok = self._save()
        return ActionResult(ok, "saved" if ok else "not saved")

    def action_save_back(self) -> None:
        self._save()
        self.app.action_show_page("models")

    def action_save_run(self) -> None:
        if self._save():
            path = service.run_config_path(self._lab(), self.model_row or {})
            self.notify(f"run config written: {path.name}. Start it from the Server page.")

    def action_copy(self) -> None:
        if self.model_row is None:
            return
        lab = self._lab()
        rows = service.load_rows(lab).rows
        taken = [str(row.get("id") or "") for row in rows]
        copy = dict(self.model_row)
        copy["id"] = service.unique_id("copy", f"{copy.get('gguf')}:{len(taken)}", taken)
        copy["name"] = f"{copy.get('name') or 'Model'} copy"
        copy["title"] = f"{copy.get('title') or copy['name']} copy"
        service.add_row(lab, copy)
        self.model_id = copy["id"]
        self.model_row = copy
        self.reload()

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
        service.remove_row(self._lab(), str(self.model_row.get("id") or ""))
        self.model_row = None
        self.app.action_show_page("models")


def _prompt(title: str, value: str, body: str):
    from .prompt import PromptScreen

    return PromptScreen(title, value, body)
