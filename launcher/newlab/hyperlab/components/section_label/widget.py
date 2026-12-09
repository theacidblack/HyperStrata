"""A tracked label above a group of values."""

from __future__ import annotations

from textual.widgets import Static

from ...tokens.type import tracked


class SectionLabel(Static):
    DEFAULT_CSS = """
    SectionLabel {
        height: 1;
        color: $on-surface-variant;
    }
    """

    def __init__(self, text: str = "", **kwargs) -> None:
        super().__init__(tracked(text), **kwargs)
        self.add_class("-label")
        self.add_class("type-kicker")

    def set_text(self, text: str) -> None:
        self.update(tracked(text))
