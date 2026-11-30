"""Server page: endpoint, health chip, port and PID.  No requests."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from .. import catalog
from ..theme import tracked


class ServerPage(Vertical):
    PAGE_NAME = "Server"

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Server", classes="title")
            yield Static("Local endpoint. Nothing is contacted.", classes="subtitle")
        with Horizontal(classes="card-grid"):
            with Vertical(classes="card"):
                yield Static(tracked("ENDPOINT"), classes="card-title")
                yield Static("http://127.0.0.1:8080", id="server-url", classes="stat-hero")
                yield Static("OpenAI and Anthropic compatible", classes="caption")
            with Vertical(classes="card"):
                yield Static(tracked("HEALTH"), classes="card-title")
                yield Static("NOT CHECKED", id="server-health", classes="chip -off")
                yield Static("No health request is sent.", classes="caption")
        with Horizontal(classes="strips"):
            yield Static("PORT 8080", classes="caption")
            yield Static("PID --", id="server-pid", classes="caption")
        with Vertical(classes="card"):
            yield Static(tracked("LAST RUN"), classes="card-title")
            yield Static("--", id="server-run", classes="row-value")

    def reload(self) -> None:
        run = catalog.newest_run()
        self.query_one("#server-run", Static).update(str(run) if run else "--")
        self.query_one("#server-pid", Static).update("PID --")
