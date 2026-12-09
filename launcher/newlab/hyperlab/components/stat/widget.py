"""One labelled number with an optional unit."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from ...tokens.type import tracked


class Stat(Vertical):
    DEFAULT_CSS = """
    Stat {
        height: auto;
    }
    Stat .stat-label {
        color: $on-surface-variant;
    }
    Stat .stat-value {
        text-style: bold;
        color: $on-surface;
    }
    Stat .stat-unit {
        color: $on-surface-variant;
    }
    """

    def __init__(self, label: str, value: str = "--", unit: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.label = label
        self._value = value
        self._unit = unit
        self.add_class("-stat")

    def compose(self) -> ComposeResult:
        yield Static(tracked(self.label), classes="stat-label type-kicker")
        yield Static(self._value, classes="stat-value type-numeric")
        if self._unit:
            yield Static(self._unit, classes="stat-unit type-caption")

    def set_value(self, value: str, unit: str | None = None) -> None:
        self.query_one(".stat-value", Static).update(value)
        if unit is not None:
            self.query_one(".stat-unit", Static).update(unit)
