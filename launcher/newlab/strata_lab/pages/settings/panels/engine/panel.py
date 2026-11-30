"""Engine panel: installed file, probe, backups, update and restore."""

from __future__ import annotations

from datetime import datetime

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab import catalog
from strata_lab.components import FormRow, Panel
from ...install import EngineUpdater, Probe

ROWS = (
    ("PATH", "settings-engine-path"),
    ("VERSION", "settings-engine-version"),
    ("BUILT", "settings-engine-built"),
    ("SIZE", "settings-engine-size"),
    ("BACKUPS", "settings-engine-backups"),
    ("RESTORE", "settings-engine-restore"),
)


class EnginePanel(Panel):
    def __init__(self, updater: EngineUpdater) -> None:
        super().__init__("Engine", "U updates, P probes, R restores the newest backup.")
        self.updater = updater
        self.probe: Probe | None = None
        self.message = ""

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                yield FormRow(label, "--", value_id=row_id)
        yield Static("", id="settings-engine-note", classes="caption")

    def reload(self) -> None:
        engine = self.updater.lab.engine_file
        self.query_one("#settings-engine-path", Static).update(
            catalog.shorten_middle(str(engine), 52)
        )
        built = ""
        size = ""
        if engine.is_file():
            stat = engine.stat()
            built = datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %H:%M")
            size = f"{stat.st_size / (1024 * 1024):.1f} MB"
        self.query_one("#settings-engine-built", Static).update(built or "--")
        self.query_one("#settings-engine-size", Static).update(size or "--")
        if self.probe is not None:
            version = self.probe.version or ("probe failed" if not self.probe.ok else "no version")
        else:
            version = "not probed (P)"
        self.query_one("#settings-engine-version", Static).update(version)
        backups = self.updater.backups()
        self.query_one("#settings-engine-backups", Static).update(str(len(backups)))
        listed = ", ".join(entry.name for entry in backups[:3])
        self.query_one("#settings-engine-restore", Static).update(listed or "none saved")
        note = self.message or self._probe_note()
        self.query_one("#settings-engine-note", Static).update(note)

    def _probe_note(self) -> str:
        if self.probe is None:
            return ""
        if not self.probe.ok:
            return f"probe: {self.probe.reason}"
        return self.probe.label
