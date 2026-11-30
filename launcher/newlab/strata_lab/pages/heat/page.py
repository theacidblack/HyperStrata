"""Heat page: sensors one second at a time, only while the page is visible."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.timer import Timer
from textual.widgets import Static

from strata_lab.pages.base import LabPage
from strata_lab.services.sensors import SAMPLE_SECONDS, HeatSampler, get_sampler
from .panels.gauges.panel import GaugesPanel
from .panels.history.panel import HistoryPanel


class HeatPage(LabPage):
    PAGE_NAME = "Heat"
    BINDINGS = [
        Binding("r", "reset_history", "Reset"),
        Binding("s", "refresh_now", "Sample"),
    ]

    def __init__(self, sampler: HeatSampler | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.sampler = sampler or get_sampler()
        self.gauges = GaugesPanel(self.sampler)
        self.history = HistoryPanel(self.sampler)
        self._timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Heat", classes="title")
            yield Static("", id="heat-note", classes="subtitle")
        with Vertical(classes="panel-grid"):
            yield self.gauges
            yield self.history

    @property
    def status(self) -> str:
        snap = self.sampler.snapshot
        if snap.reason:
            return "HEAT N/A"
        return "HEAT LIVE" if snap.taken_at else "HEAT IDLE"

    # --- visibility ----------------------------------------------------
    def on_mount(self) -> None:
        if getattr(self.app, "current_page", "") == "heat":
            self._start_timer()

    def on_show(self, event: events.Show) -> None:
        self._start_timer()

    def on_hide(self, event: events.Hide) -> None:
        self._stop_timer()

    def _start_timer(self) -> None:
        if self._timer is None:
            self._timer = self.set_interval(SAMPLE_SECONDS, self._tick, name="heat-sample")
        self._tick()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        if getattr(self.app, "current_page", "") != "heat":
            return
        self.sampler.sample()
        self.reload()

    # --- data ----------------------------------------------------------
    def reload(self) -> None:
        super().reload()
        snap = self.sampler.snapshot
        if snap.taken_at:
            note = f"sampled 1 s   {'nvidia-smi' if not snap.gpu.reason else snap.gpu.reason}"
        else:
            note = "no run yet - sensors read while this page is open"
        try:
            self.query_one("#heat-note", Static).update(note)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def action_reset_history(self) -> None:
        self.reset_history()

    def action_refresh_now(self) -> None:
        self._tick()

    def reset_history(self) -> None:
        self.sampler.reset_history()
        self.reload()
