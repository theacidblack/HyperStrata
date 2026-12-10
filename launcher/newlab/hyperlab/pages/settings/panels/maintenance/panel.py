"""MAINTENANCE section: the choices that change or import stored data.

Both resets ask first and keep a dated copy under ``<lab home>/backup``; the
migrate row asks for an old folder first and names every current file it would
replace.  None is a toggle or a value, so the resets carry the danger marker.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from ...report import KvRow, Section

CATEGORY = "maintenance"


class MaintenancePanel(Section):
    def __init__(self) -> None:
        super().__init__("Maintenance", category=CATEGORY)

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield KvRow(
            "defaults",
            "-",
            value_id="settings-lab-defaults",
            kind="danger",
        )
        yield KvRow(
            "reset data",
            "-",
            value_id="settings-reset-data",
            kind="danger",
        )
        yield KvRow(
            "migrate old lab",
            "-",
            value_id="settings-migrate",
            kind="action",
        )
        yield Static("", id="settings-maintenance-note", classes="note", markup=False)

    def row_texts(self) -> dict[str, tuple[str, str]]:
        return {
            "settings-lab-defaults": (
                "restore shipped settings",
                "asks first - copies settings and build to backup, then resets them "
                "and the theme; keeps models, logs and engine backups",
            ),
            "settings-reset-data": (
                "clear model list, runs and logs",
                "asks first - copies them to backup/reset-<stamp>, then clears them; "
                "keeps model files, launchers, engine and settings",
            ),
            "settings-migrate": (
                "import an older lab's data",
                "asks for the old folder - imports settings, models, presets, run "
                "configs, packs and logs; names any current file it replaces; "
                "never copies an engine",
            ),
        }

    def section_note(self) -> str:
        return "each choice keeps a dated copy under the backup folder"

    def reload(self) -> None:
        for row_id, (value, note) in self.row_texts().items():
            try:
                row = self.query_one(f"#{row_id}", Static).parent
            except Exception:  # noqa: BLE001 - not mounted yet
                continue
            if isinstance(row, KvRow):
                if row_id != "settings-migrate":
                    row.set_kind("danger")
                row.set_value(value, note)
        try:
            self.query_one("#settings-maintenance-note", Static).update(
                self.section_note()
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["CATEGORY", "MaintenancePanel"]
