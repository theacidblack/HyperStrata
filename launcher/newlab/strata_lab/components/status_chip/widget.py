"""A state word, colour second. Every state also says its word."""

from __future__ import annotations

from textual.widgets import Static

STATES = ("ok", "warn", "error", "neutral")


class StatusChip(Static):
    DEFAULT_CSS = """
    StatusChip {
        width: auto;
        height: 1;
        padding: 0 $space-1;
        background: $primary-container;
        color: $on-primary-container;
        text-style: bold;
    }
    StatusChip.-ok {
        background: $primary-container;
        color: $on-primary-container;
    }
    StatusChip.-warn {
        background: $surface-container-high;
        color: $warning;
    }
    StatusChip.-error {
        background: $error;
        color: $on-error;
    }
    StatusChip.-neutral {
        background: $surface-container-high;
        color: $on-surface-variant;
    }
    """

    def __init__(self, text: str = "", state: str = "neutral", **kwargs) -> None:
        super().__init__(text, **kwargs)
        self.state = ""
        self.set_state(state)

    def set_state(self, state: str) -> None:
        self.state = state if state in STATES else "neutral"
        for name in STATES:
            self.set_class(name == self.state, f"-{name}")

    def set_text(self, text: str, state: str | None = None) -> None:
        self.update(text)
        if state is not None:
            self.set_state(state)
