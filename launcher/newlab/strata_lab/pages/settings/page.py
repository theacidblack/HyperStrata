"""Settings page: lab paths, engine file, update, probe and restore."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from strata_lab.actions import ActionResult
from strata_lab.pages.base import LabPage
from strata_lab.services.server import get_service
from .editor import PathsEditor, SourcePrompt
from .install import EngineUpdater, UpdateResult
from .panels.engine.panel import EnginePanel
from .panels.paths.panel import PathsPanel
from .store import SettingsStore


class SettingsPage(LabPage):
    PAGE_NAME = "Settings"
    BINDINGS = [
        Binding("e", "edit_paths", "Edit paths"),
        Binding("u", "update_engine", "Update"),
        Binding("p", "probe_engine", "Probe"),
        Binding("r", "restore_engine", "Restore"),
        Binding("s", "save", "Save"),
        Binding("1", "restore_index(1)", "Restore 1"),
        Binding("2", "restore_index(2)", "Restore 2"),
        Binding("3", "restore_index(3)", "Restore 3"),
        Binding("4", "restore_index(4)", "Restore 4"),
        Binding("5", "restore_index(5)", "Restore 5"),
    ]

    def __init__(self, store: SettingsStore | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.store = store or SettingsStore()
        self.updater = EngineUpdater(
            self.store.paths(), is_running=lambda: get_service().is_alive()
        )
        self.paths_panel = PathsPanel(self.store)
        self.engine_panel = EnginePanel(self.updater)
        self.last_message = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Settings", classes="title")
            yield Static("", id="settings-note", classes="subtitle")
        with Vertical(classes="panel-grid"):
            yield self.paths_panel
            yield self.engine_panel

    @property
    def status(self) -> str:
        return "SETTINGS UNSAVED" if self.store.dirty else "SETTINGS"

    def reload(self) -> None:
        super().reload()
        try:
            self.query_one("#settings-note", Static).update(self.last_message or self.status)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def _record(self, result: ActionResult) -> ActionResult:
        self.last_message = result.message
        self.reload()
        return result

    # --- paths ---------------------------------------------------------
    def action_edit_paths(self) -> None:
        self.app.push_screen(PathsEditor(self.store.values), self._paths_answer)

    def _paths_answer(self, values: dict[str, str] | None) -> None:
        if values is None:
            return
        self.edit_paths(values)

    def action_save(self) -> None:
        self.save()

    def edit_paths(self, values: dict[str, str]) -> ActionResult:
        reason = self.store.set_many(values)
        if reason:
            return ActionResult(False, reason)
        return self.save()

    def save(self) -> ActionResult:
        reason = self.store.save()
        if reason:
            return ActionResult(False, reason)
        lab = self.store.paths()
        self.updater.lab = lab
        applied = get_service().update_paths(lab)
        message = f"settings saved to {self.store.config_file.name}"
        if not applied:
            message += "; the running server keeps the old paths until it stops"
        return self._record(ActionResult(True, message))

    # --- engine --------------------------------------------------------
    def action_probe_engine(self) -> None:
        self.probe()

    def probe(self) -> ActionResult:
        probe = self.updater.probe(self.updater.lab.engine_file)
        self.engine_panel.probe = probe
        self.reload()
        if not probe.ok:
            return ActionResult(False, probe.reason or "the probe failed")
        return ActionResult(True, probe.label or probe.version or "engine answered")

    def action_update_engine(self) -> None:
        self.app.push_screen(SourcePrompt(), self._source_answer)

    def _source_answer(self, value: str | None) -> None:
        if value:
            self.update_from(value)

    def update_from(self, path: str) -> ActionResult:
        result = self.updater.update(path)
        self.engine_panel.probe = None
        return self._engine_result(result)

    def action_restore_engine(self) -> None:
        self.restore(1)

    def action_restore_index(self, index: int) -> None:
        self.restore(index)

    def restore(self, index: int = 1) -> ActionResult:
        return self._engine_result(self.updater.restore(index))

    def _engine_result(self, result: UpdateResult) -> ActionResult:
        self.engine_panel.message = result.message
        self.reload()
        return ActionResult(result.ok, result.message, data=result)

    def backups(self):
        return self.updater.backups()
