"""MODEL LIBRARY section: what the catalog holds, and the way to change it.

The folders themselves are edited on the Models tab.  This section is the
read-only count and one row that opens the tab, so Settings never pretends to
own a list that lives somewhere else.
"""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab import catalog
from ...report import KvRow, Section
from ...store import SettingsStore

CATEGORY = "files"


class ModelsPanel(Section):
    def __init__(self, store: SettingsStore) -> None:
        super().__init__("Model library", category=CATEGORY)
        self.store = store

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("folders", "-", value_id="settings-models-folders")
        yield KvRow("ready", "-", value_id="settings-models-ready")
        yield KvRow(
            "edit",
            "-",
            value_id="settings-models-open",
            kind="action",
        )
        yield Static("", id="settings-models-note", classes="note", markup=False)

    def folders(self) -> tuple[str, ...]:
        lab = self.store.paths()
        info = catalog.load_settings(lab)
        from ..lab.ops import model_folders

        return model_folders(info.raw, lab)

    def counts(self) -> tuple[int, int]:
        models, _status = catalog.load_models(self.store.paths())
        ready = 0
        for model in models:
            try:
                if model.family and model.gguf and Path(model.gguf).is_file():
                    ready += 1
            except OSError:
                continue
        return ready, len(models)

    def row_texts(self) -> dict[str, tuple[str, str]]:
        folders = self.folders()
        ready, total = self.counts()
        return {
            "settings-models-folders": (
                f"{len(folders)} model folder{'s' if len(folders) != 1 else ''}",
                "from the model folders list; edit it on the Models tab",
            ),
            "settings-models-ready": (
                f"{ready} of {total} models",
                "a model is ready when its file is present",
            ),
            "settings-models-open": (
                "open the Models tab",
                "scan a folder, add a model or edit one",
            ),
        }

    def section_note(self) -> str:
        return "the counts above come from the catalog, not from this page"

    def reload(self) -> None:
        for row_id, (value, note) in self.row_texts().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                row.set_value(value, note)
        try:
            self.query_one("#settings-models-note", Static).update(self.section_note())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["CATEGORY", "ModelsPanel"]
