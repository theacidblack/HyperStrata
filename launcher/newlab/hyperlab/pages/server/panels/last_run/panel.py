"""LAST RUN section: the newest real run config, its log, the port and holder."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import KvRow, Section

from ...runfiles import run_log_path, shown_run_file

ROWS = (
    ("run", "server-last-run"),
    ("written", "server-last-written"),
    ("log", "server-last-log"),
    ("port", "server-last-port"),
)


class LastRunPanel(Section):
    def __init__(self, service) -> None:
        super().__init__("Last run")
        self.service = service
        self._note_row: KvRow | None = None

    def compose(self) -> ComposeResult:
        yield self.header()
        for label, row_id in ROWS:
            yield KvRow(label, "", value_id=row_id)
        self._note_row = KvRow("note", "", value_id="server-holder")
        yield self._note_row

    def reload(self) -> None:
        snap = self.service.snapshot()
        lab = getattr(self.app, "lab_paths", None) or getattr(self.service, "lab", None)
        run = shown_run_file(lab, snap) if lab is not None else snap.run_file
        log = run_log_path(lab, run, snap) if lab is not None else snap.log_path
        written = ""
        if run is not None:
            try:
                from datetime import datetime

                written = datetime.fromtimestamp(run.stat().st_mtime).strftime("%d %b %H:%M:%S")
            except OSError:
                written = ""
        values = {
            "server-last-run": str(run) if run is not None else "",
            "server-last-written": written,
            "server-last-log": str(log) if log else "",
            "server-last-port": str(snap.port),
        }
        for row_id, value in values.items():
            try:
                self.query_one(f"#{row_id}", Static).update(value)
            except Exception:  # noqa: BLE001 - first frame may precede the row
                pass
        holder = snap.holder
        note = ""
        if holder is not None:
            note = holder.sentence()
        elif snap.state == "failed" and snap.detail:
            note = snap.detail
        if self._note_row is not None:
            self._note_row.set_value(note)
            self._note_row.display = bool(note)


__all__ = ["LastRunPanel", "ROWS"]
