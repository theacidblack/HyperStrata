"""Last-minute history: two sparklines and the peaks of the window."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from strata_lab.components import FormRow, Panel
from strata_lab.services.sensors import HeatSampler, peaks, sparkline

ROWS = (
    ("BUSY", "heat-hist-busy"),
    ("TEMP", "heat-hist-temp"),
    ("PEAK", "heat-hist-peak"),
)


class HistoryPanel(Panel):
    def __init__(self, sampler: HeatSampler) -> None:
        super().__init__("Last minute", "One sample a second while this page is open.")
        self.sampler = sampler

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Vertical(classes="form"):
            for label, row_id in ROWS:
                yield FormRow(label, "", value_id=row_id)
        yield Static("", id="heat-hist-note", classes="caption")

    def reload(self) -> None:
        history = self.sampler.history()
        busy = [item[0] for item in history]
        temp = [item[1] for item in history]
        self.query_one("#heat-hist-busy", Static).update(sparkline(busy, 40, 100) or "-")
        self.query_one("#heat-hist-temp", Static).update(sparkline(temp, 40, 100) or "-")
        peak_busy, peak_temp, low_temp = peaks(history)
        parts = []
        if peak_busy is not None:
            parts.append(f"busy {peak_busy:.0f}%")
        if peak_temp is not None:
            parts.append(f"temp {peak_temp:.0f} C")
        if low_temp is not None:
            parts.append(f"low {low_temp:.0f} C")
        self.query_one("#heat-hist-peak", Static).update("   ".join(parts) or "no samples yet")
        self.query_one("#heat-hist-note", Static).update(
            f"{len(history)} of 60 samples   {self.sampler.snapshot.reason}"
        )
