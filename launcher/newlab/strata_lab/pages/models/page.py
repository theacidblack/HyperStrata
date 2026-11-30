"""Models page: list, folder scan, new, remove, select, open the editor."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.timer import Timer
from textual.widgets import ContentSwitcher, Static

from strata_lab.actions import ActionResult
from strata_lab.components import Dialog
from strata_lab.pages.base import LabPage
from strata_lab.services import models as service
from strata_lab.tokens import breakpoints, motion
from .panels.model_table.panel import ModelTablePanel
from .screens import PromptScreen


class ModelsPage(LabPage):
    PAGE_NAME = "Models"
    BINDINGS = [
        Binding("o", "scan", "Scan folder"),
        Binding("n", "new", "New model"),
        Binding("enter", "edit", "Edit"),
        Binding("e", "edit", "Edit"),
        Binding("delete", "remove", "Remove"),
    ]
    DEFAULT_CSS = """
    ModelsPage .panel-grid {
        height: 1fr;
        grid-rows: 1fr;
    }
    ModelsPage ModelTablePanel {
        height: 1fr;
        min-height: 0;
    }
    ModelsPage #models-table {
        min-height: 0;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._resize_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Models", classes="title")
            yield Static("", id="models-status", classes="subtitle")
        with Vertical(classes="panel-grid", id="models-grid"):
            yield ModelTablePanel()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        if self._resize_timer is not None:
            self._resize_timer.stop()
        self._resize_timer = self.set_timer(motion.RESIZE_DEBOUNCE_SECONDS, self.reload)

    def _fit_width(self) -> None:
        try:
            panel = self.query_one(ModelTablePanel)
            grid = self.query_one("#models-grid")
        except Exception:  # noqa: BLE001 - not composed yet
            return
        width = self.app.size.width or 120
        panel.styles.column_span = breakpoints.panel_columns(width)
        # The shared grid rule is auto height; this page owns the full body.
        grid.styles.height = "1fr"
        grid.styles.grid_rows = "1fr"

    @property
    def status(self) -> str:
        loaded = service.load_rows(getattr(self.app, "lab_paths", None))
        ready = 0
        for row in loaded.rows:
            if service.model_state(row).word == "ready":
                ready += 1
        return f"MODELS {ready}/{len(loaded.rows)} READY"

    def reload(self) -> None:
        self._fit_width()
        loaded = service.load_rows(getattr(self.app, "lab_paths", None))
        ready = sum(1 for row in loaded.rows if service.model_state(row).word == "ready")
        self.query_one("#models-status", Static).update(
            f"ready {ready} of {len(loaded.rows)}"
        )
        super().reload()

    # --- actions -------------------------------------------------------
    def action_scan(self) -> None:
        self.app.push_screen(
            PromptScreen(
                "Model folder",
                "",
                "Type a folder. The scan reads GGUF headers only, three levels deep.",
            ),
            self._scan_answer,
        )

    def _scan_answer(self, folder: str | None) -> None:
        if folder:
            result = self.scan(folder)
            self.notify(result.message)

    def scan(self, path: str) -> ActionResult:
        result = service.scan_folder(getattr(self.app, "lab_paths", None), path)
        self.reload()
        skipped = "; ".join(f"{name}: {why}" for name, why in result.skipped[:3])
        message = result.text
        if skipped:
            message = f"{message}. {skipped}"
        return ActionResult(bool(result.added), message, result)

    def action_new(self) -> None:
        row = service.new_row(getattr(self.app, "lab_paths", None))
        service.add_row(getattr(self.app, "lab_paths", None), row)
        self.reload()
        self.notify("one blank model added; press Enter to edit it")

    def action_select(self) -> None:
        panel = self.query_one(ModelTablePanel)
        row = panel.current_row()
        if row is not None:
            self.select(str(row.get("id") or ""))

    def select(self, id: str) -> ActionResult:  # noqa: A002 - the contract names it id
        panel = self.query_one(ModelTablePanel)
        for index, row in enumerate(panel.rows):
            if str(row.get("id") or "") == id:
                panel.query_one("#models-table").move_cursor(row=index)
                panel._show_detail(index)
                return ActionResult(True, f"selected {row.get('name') or id}", row)
        return ActionResult(False, f"no model with id {id}")

    def action_remove(self) -> None:
        panel = self.query_one(ModelTablePanel)
        row = panel.current_row()
        if row is None:
            self.notify("no model is selected")
            return
        self.app.push_screen(
            Dialog(
                f"Remove {row.get('name')}?",
                "The model file stays on disk. The launcher row is removed.",
                confirm="Remove",
                cancel="Keep",
            ),
            lambda answer: self._remove_answer(row, answer),
        )

    def _remove_answer(self, row: dict, answer: bool | None) -> None:
        if answer:
            self.remove(str(row.get("id") or ""))

    def remove(self, id: str) -> ActionResult:  # noqa: A002 - the contract names it id
        removed = service.remove_row(getattr(self.app, "lab_paths", None), id)
        self.reload()
        return ActionResult(removed, "removed" if removed else f"no model with id {id}")

    def action_edit(self) -> None:
        panel = self.query_one(ModelTablePanel)
        row = panel.current_row()
        if row is None:
            self.notify("no model is selected")
            return
        self.open_editor(str(row.get("id") or ""))

    def open_editor(self, model_id: str) -> None:
        host = self.app.query_one("#page-host", ContentSwitcher)
        try:
            editor = host.query_one("#page-editor")
        except Exception:  # noqa: BLE001 - the editor mounts on first use
            from strata_lab.pages.editor.page import EditorPage

            self.run_worker(self._mount_editor(EditorPage(model_id, id="page-editor"), model_id))
            return
        load = getattr(editor, "load", None)
        if callable(load):
            load(model_id)
        host.current = "page-editor"

    async def _mount_editor(self, editor, model_id: str) -> None:
        host = self.app.query_one("#page-host", ContentSwitcher)
        await host.mount(editor)
        editor.load(model_id)
        host.current = "page-editor"
