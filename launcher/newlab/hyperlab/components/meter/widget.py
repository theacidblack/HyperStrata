"""A 20-cell track. The bar is plain text; the readout carries the number."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from ...tokens.type import tracked

TRACK_CELLS = 20


def bar_text(value: float | None) -> str:
    track = TRACK_CELLS - 1
    if value is None:
        return "\u2591" * track + "\u2590"
    filled = max(0, min(track, round(value / 100 * track)))
    return "\u2588" * filled + "\u2591" * (track - filled) + "\u2590"


def readout(value: float | None) -> str:
    return "--" if value is None else f"{value:.0f}%"


class Meter(Vertical):
    DEFAULT_CSS = """
    Meter {
        height: auto;
        margin-bottom: $space-1;
    }
    Meter .meter-head {
        height: 1;
    }
    Meter .meter-label {
        width: 1fr;
        color: $on-surface-variant;
    }
    Meter .meter-readout {
        width: auto;
        text-align: right;
        color: $on-surface;
        text-style: bold;
    }
    Meter .meter-track {
        width: 20;
        height: 1;
        color: $text-soft;
    }
    Meter.-warn .meter-track {
        color: $warning;
    }
    Meter.-error .meter-track {
        color: $error;
    }
    """

    def __init__(self, label: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.label = label
        self.add_class("-meter")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="meter-head"):
            yield Static(tracked(self.label), classes="meter-label")
            yield Static("--", classes="meter-readout")
        yield Static("", classes="meter-track")

    def set_value(self, value: float | None) -> None:
        self.query_one(".meter-readout", Static).update(readout(value))
        self.query_one(".meter-track", Static).update(bar_text(value))
        self.set_class(value is not None and value >= 85, "-error")
        self.set_class(value is not None and 70 <= value < 85, "-warn")
