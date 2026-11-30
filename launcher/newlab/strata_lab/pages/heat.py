"""Heat page: 20-cell placeholder gauges from settings or the newest log."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from .. import catalog
from ..theme import ERROR, OUTLINE, OUTLINE_VARIANT, PRIMARY, tracked

TRACK_CELLS = 20
ROLES = (("gpu", "GPU"), ("vram", "VRAM"), ("cpu", "CPU"))


def bar_text(value: float | None) -> Text:
    if value is None:
        text = Text("\u2591" * (TRACK_CELLS - 1), style=OUTLINE_VARIANT)
        text.append("\u2590", style=OUTLINE)
        return text
    filled = max(0, min(TRACK_CELLS - 1, round(value / 100 * (TRACK_CELLS - 1))))
    colour = ERROR if value >= 85 else PRIMARY
    text = Text()
    text.append("\u2588" * filled, style=colour)
    text.append("\u2591" * (TRACK_CELLS - 1 - filled), style=OUTLINE_VARIANT)
    text.append("\u2590", style=OUTLINE)
    return text


def readout(value: float | None) -> str:
    return "--" if value is None else f"{value:.0f}%"


class HeatPage(Vertical):
    PAGE_NAME = "Heat"

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Heat", classes="title")
            yield Static("Placeholder gauges. No sensor is read.", classes="subtitle")
        with Vertical(classes="card"):
            yield Static(tracked("UTILISATION"), classes="card-title")
            for role, label in ROLES:
                with Vertical(classes="gauge"):
                    with Horizontal(classes="gauge-head"):
                        yield Static(tracked(label), classes="gauge-label")
                        yield Static("--", id=f"heat-value-{role}", classes="gauge-readout")
                    yield Static("", id=f"heat-bar-{role}", classes="gauge-track")

    def reload(self) -> None:
        values = catalog.read_heat()
        for role, _label in ROLES:
            value = values.get(role)
            self.query_one(f"#heat-value-{role}", Static).update(readout(value))
            bar = self.query_one(f"#heat-bar-{role}", Static)
            bar.update(bar_text(value))
            bar.set_class(value is not None and value >= 85, "gauge-hot")
