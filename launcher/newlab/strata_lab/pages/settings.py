"""Settings page: read-only path rows.  Editing comes later."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from .. import catalog
from ..theme import tracked

ROWS = (
    ("LAB_HOME", "settings-lab-home"),
    ("MODELS FILE", "settings-models"),
    ("BUILD FILE", "settings-build"),
    ("ENGINE FILE", "settings-engine"),
)


class SettingsPage(Vertical):
    PAGE_NAME = "Settings"

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Settings", classes="title")
            yield Static("Paths in use. Editing comes later.", classes="subtitle")
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                with Horizontal(classes="form-row"):
                    yield Static(tracked(label), classes="row-label")
                    yield Static("--", id=row_id, classes="row-value")
        yield Static("Values are read from disk and never written.", classes="caption note")

    def reload(self) -> None:
        lab = catalog.paths()
        values = {
            "settings-lab-home": lab.lab_home,
            "settings-models": lab.runtime_models_file if lab.runtime_models_file.is_file() else lab.models_file,
            "settings-build": lab.build_file,
            "settings-engine": lab.engine_file,
        }
        for row_id, value in values.items():
            self.query_one(f"#{row_id}", Static).update(str(value))
