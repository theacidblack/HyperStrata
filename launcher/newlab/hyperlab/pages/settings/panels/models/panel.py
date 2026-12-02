"""MODELS section: the folder count and the ready count, as the old page."""

from __future__ import annotations

from pathlib import Path

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab import catalog
from ...report import KvRow, Section
from ...store import SettingsStore


class ModelsPanel(Section):
    def __init__(self, store: SettingsStore) -> None:
        super().__init__("Models")
        self.store = store

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow("folders", "-", value_id="settings-models-folders")
        yield KvRow("ready", "-", value_id="settings-models-ready")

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

    def reload(self) -> None:
        folders = self.folders()
        ready, total = self.counts()
        try:
            self.query_one("#settings-models-folders", Static).update(
                f"{len(folders)} model folder(s)"
            )
            self.query_one("#settings-models-ready", Static).update(
                f"{ready} of {total} models"
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["ModelsPanel"]
