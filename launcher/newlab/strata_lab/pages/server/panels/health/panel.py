"""Health panel: a state word, the last /health answer and the request facts.

The page checks health on demand (``h``); this panel only renders what the
service last saw, so opening the page never sends a request by itself.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab.components import FormRow, Panel, StatusChip
from strata_lab.services.server import ServerService

ROWS = (
    ("/health", "server-health-line"),
    ("LOADED", "server-loaded"),
    ("CONTEXT", "server-ctx"),
    ("MODEL", "server-health-model"),
)


class HealthPanel(Panel):
    def __init__(self, service: ServerService) -> None:
        super().__init__("Health", "Checked on demand, 1.5 s budget.")
        self.service = service

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield StatusChip("NOT CHECKED", "neutral", id="server-health")
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                yield FormRow(label, "--", value_id=row_id)

    def reload(self) -> None:
        snap = self.service.snapshot()
        health = snap.health
        state = snap.state
        chip_state = {
            "ready": "ok",
            "loading": "warn",
            "starting": "warn",
            "failed": "error",
        }.get(state, "neutral")
        word = {
            "ready": "READY",
            "loading": "LOADING",
            "starting": "STARTING",
            "failed": "FAILED",
            "stopped": "STOPPED",
        }.get(state, state.upper())
        self.query_one("#server-health", StatusChip).set_text(word, chip_state)
        line = health.detail or snap.detail or "no health request has been sent"
        if health.checked_at is not None:
            line = f"{line}   {self.service.health_age_text()}"
        self.query_one("#server-health-line", Static).update(line)
        loaded = health.loaded
        self.query_one("#server-loaded", Static).update(
            "true" if loaded is True else "false" if loaded is False else "--"
        )
        self.query_one("#server-ctx", Static).update(
            f"{health.ctx:,}" if health.ctx else "--"
        )
        self.query_one("#server-health-model", Static).update(
            health.model or snap.model or "--"
        )
