"""Server page: the endpoint, the health word, the last run.

Every action goes through ``ServerService``.  The page never builds an argv,
never finds a pid and never stops a process it did not start.
"""

from __future__ import annotations

import webbrowser

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from strata_lab.actions import ActionResult
from strata_lab.components import Dialog
from strata_lab.pages.base import LabPage
from strata_lab.services.server import ServerService, get_service
from .panels.endpoint.panel import EndpointPanel
from .panels.health.panel import HealthPanel
from .panels.last_run.panel import LastRunPanel


class ServerPage(LabPage):
    PAGE_NAME = "Server"
    BINDINGS = [
        Binding("s", "start", "Start"),
        Binding("x", "stop", "Stop"),
        Binding("r", "restart", "Restart"),
        Binding("h", "check_health", "Health"),
        Binding("b", "open_endpoint", "Open"),
        Binding("l", "open_logs", "Logs"),
    ]

    def __init__(self, service: ServerService | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.service = service or get_service()
        self.endpoint_panel = EndpointPanel(self.service)
        self.health_panel = HealthPanel(self.service)
        self.last_run_panel = LastRunPanel(self.service)
        self.last_message = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Server", classes="title")
            yield Static("", id="server-note", classes="subtitle")
        with Vertical(classes="panel-grid"):
            yield self.endpoint_panel
            yield self.health_panel
            yield self.last_run_panel

    # --- status --------------------------------------------------------
    @property
    def status(self) -> str:
        return f"SERVER {self.service.status_word()}"

    def reload(self) -> None:
        super().reload()
        note = self.last_message or self.service.snapshot().detail
        try:
            self.query_one("#server-note", Static).update(note)
        except Exception:  # noqa: BLE001 - the page may not be mounted yet
            pass

    def _record(self, result: ActionResult) -> ActionResult:
        self.last_message = result.message
        self.reload()
        return result

    # --- actions -------------------------------------------------------
    def action_start(self) -> None:
        self.start()

    def action_stop(self) -> None:
        self.app.push_screen(
            Dialog(
                "Stop the server?",
                "The engine and the server on this PC stop. The model stays on disk.",
                confirm="Stop",
                cancel="Cancel",
            ),
            self._stop_answer,
        )

    def _stop_answer(self, answer: bool | None) -> None:
        if answer:
            self.stop()

    def action_restart(self) -> None:
        self.restart()

    def action_check_health(self) -> None:
        self.check_health()

    def action_open_endpoint(self) -> None:
        self.open_endpoint()

    def action_open_logs(self) -> None:
        self.app.action_show_page("logs")

    def start(self, model=None) -> ActionResult:
        return self._record(self.service.start(model))

    def stop(self) -> ActionResult:
        return self._record(self.service.stop())

    def restart(self) -> ActionResult:
        return self._record(self.service.restart())

    def check_health(self) -> ActionResult:
        health = self.service.check_health()
        self.last_message = f"/health: {health.detail}"
        self.reload()
        return ActionResult(health.ok, health.detail, data=health)

    def open_endpoint(self) -> ActionResult:
        url = f"http://127.0.0.1:{self.service.port}/"
        try:
            opened = webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"the browser did not open: {exc}")
        if not opened:
            return ActionResult(False, f"no browser answered for {url}")
        return ActionResult(True, f"opened {url}")
