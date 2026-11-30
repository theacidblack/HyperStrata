"""Last run panel: the newest run file, its log, and where the last refusal went."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab import catalog
from strata_lab.components import FormRow, Panel
from strata_lab.services.server import ServerService

ROWS = (
    ("RUN", "server-last-run"),
    ("WRITTEN", "server-last-written"),
    ("LOG", "server-last-log"),
    ("PORT", "server-last-port"),
)


class LastRunPanel(Panel):
    def __init__(self, service: ServerService) -> None:
        super().__init__("Last run", "The newest file in the run folder.")
        self.service = service

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                yield FormRow(label, "--", value_id=row_id)
        yield Static("", id="server-holder", classes="caption")

    def reload(self) -> None:
        snap = self.service.snapshot()
        run = snap.run_file
        self.query_one("#server-last-run", Static).update(
            catalog.shorten_middle(str(run), 44) if run else "--"
        )
        written = ""
        if run is not None:
            try:
                from datetime import datetime

                written = datetime.fromtimestamp(run.stat().st_mtime).strftime("%d %b %H:%M:%S")
            except OSError:
                written = ""
        self.query_one("#server-last-written", Static).update(written or "--")
        self.query_one("#server-last-log", Static).update(
            catalog.shorten_middle(str(snap.log_path), 44) if snap.log_path else "--"
        )
        self.query_one("#server-last-port", Static).update(str(snap.port))
        holder = snap.holder
        note = ""
        if holder is not None:
            note = holder.sentence()
        elif snap.state == "failed" and snap.detail:
            note = snap.detail
        self.query_one("#server-holder", Static).update(note)
