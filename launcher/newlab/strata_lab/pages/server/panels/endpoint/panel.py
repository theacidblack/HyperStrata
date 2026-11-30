"""Endpoint panel: the address, the port, the pid and the log path."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab import catalog
from strata_lab.components import FormRow, Panel
from strata_lab.services.server import ServerService

ROWS = (
    ("PORT", "server-port"),
    ("PID", "server-pid"),
    ("MODEL", "server-model"),
    ("LOG", "server-log"),
    ("STARTED", "server-started"),
    ("RUN FILE", "server-runfile"),
)


class EndpointPanel(Panel):
    def __init__(self, service: ServerService) -> None:
        super().__init__("Endpoint", "One port, one server.")
        self.service = service

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Vertical(classes="form"):
            yield Static("http://127.0.0.1:8080", id="server-url", classes="stat-hero")
            yield Static("API  http://127.0.0.1:8080/v1", id="server-api", classes="caption")
            yield Static("CHAT  http://127.0.0.1:8080/", id="server-chat", classes="caption")
            for label, row_id in ROWS:
                yield FormRow(label, "--", value_id=row_id)

    def reload(self) -> None:
        snap = self.service.snapshot()
        url = f"http://127.0.0.1:{snap.port}"
        self.query_one("#server-url", Static).update(url)
        self.query_one("#server-api", Static).update(f"API   {url}/v1")
        self.query_one("#server-chat", Static).update(f"CHAT  {url}/")
        values = {
            "server-port": str(snap.port),
            "server-pid": str(snap.pid) if snap.pid else "--",
            "server-model": snap.model or "--",
            "server-log": str(snap.log_path) if snap.log_path else "--",
            "server-started": self.service.started_text(),
            "server-runfile": catalog.shorten_middle(str(snap.run_file), 48) if snap.run_file else "--",
        }
        for row_id, value in values.items():
            self.query_one(f"#{row_id}", Static).update(value)
