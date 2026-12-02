"""HEALTH section: the state word, the last /health answer and its facts.

A fact the service has not read yet is left blank, not ``--``.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import KvRow, Section, StatusChip

ROWS = (
    ("/health", "server-health-line"),
    ("phase", "server-phase"),
    ("loaded", "server-loaded"),
    ("context", "server-ctx"),
    ("model", "server-health-model"),
)

_CHIP = {
    "ready": "ok",
    "done": "ok",
    "loading": "warn",
    "prefill": "warn",
    "answering": "warn",
    "failed": "error",
    "stopped": "neutral",
}


class HealthPanel(Section):
    DEFAULT_CSS = """
    HealthPanel StatusChip {
        height: 1;
        width: auto;
    }
    """

    def __init__(self, service) -> None:
        super().__init__("Health")
        self.service = service

    def compose(self) -> ComposeResult:
        yield self.header()
        yield StatusChip("NOT CHECKED", "neutral", id="server-health")
        for label, row_id in ROWS:
            yield KvRow(label, "", value_id=row_id)

    def reload(self) -> None:
        snap = self.service.snapshot()
        health = snap.health
        phase = snap.phase or snap.state
        chip_state = _CHIP.get(phase, "neutral")
        self.query_one("#server-health", StatusChip).set_text(phase.upper(), chip_state)
        line = health.detail or snap.detail or "no health request has been sent"
        if health.checked_at is not None:
            line = f"{line}   {self.service.health_age_text()}"
        loaded = health.loaded
        values = {
            "server-health-line": line,
            "server-phase": phase,
            "server-loaded": "true" if loaded is True else "false" if loaded is False else "",
            "server-ctx": f"{health.ctx:,}" if health.ctx else "",
            "server-health-model": health.model or snap.model or "",
        }
        for row_id, value in values.items():
            try:
                self.query_one(f"#{row_id}", Static).update(value)
            except Exception:  # noqa: BLE001 - first frame may precede the row
                pass


__all__ = ["HealthPanel", "ROWS"]
