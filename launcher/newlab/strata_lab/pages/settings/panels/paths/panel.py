"""Paths panel: the lab home and the five folders the wired pages read."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab import catalog
from strata_lab.components import FormRow, Panel
from ...store import SettingsStore

ROWS = (
    ("LAB_HOME", "settings-lab-home"),
    ("MODELS FILE", "settings-models"),
    ("BUILD FILE", "settings-build"),
    ("ENGINE FILE", "settings-engine"),
    ("LOGS", "settings-logs"),
    ("RUNS", "settings-runs"),
    ("BACKUPS", "settings-backups"),
)


class PathsPanel(Panel):
    def __init__(self, store: SettingsStore) -> None:
        super().__init__("Paths", "E edits, Ctrl+S saves.")
        self.store = store

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                yield FormRow(label, "--", value_id=row_id)
        yield Static("", id="settings-state", classes="caption")

    def reload(self) -> None:
        values = self.store.values.as_dict()
        lab = self.store.paths()
        mapping = {
            "settings-lab-home": values["lab_home"],
            "settings-models": values["models_file"],
            "settings-build": values["build_file"],
            "settings-engine": values["engine_file"],
            "settings-logs": str(lab.logs_dir),
            "settings-runs": str(lab.run_dir),
            "settings-backups": values["backup_dir"],
        }
        for row_id, value in mapping.items():
            self.query_one(f"#{row_id}", Static).update(catalog.shorten_middle(value, 52))
        self.query_one("#settings-state", Static).update(self.store.file_state())
