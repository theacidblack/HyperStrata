"""One sentence and one action word when there is nothing to show."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static


class EmptyState(Static):
    DEFAULT_CSS = """
    EmptyState {
        width: 1fr;
        max-width: 60;
        height: auto;
        min-height: 3;
        padding: $space-1 $space-2;
        background: $surface-container;
        color: $on-surface-variant;
        text-align: center;
    }
    EmptyState .empty-action {
        color: $on-surface;
        text-style: bold;
    }
    """

    def __init__(self, sentence: str = "", action: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_class("-empty")
        self._sentence = sentence
        self._action = action
        self.update(Text(self._text()))

    def _text(self) -> str:
        if self._action:
            return f"{self._action} {self._sentence}"
        return self._sentence

    def set_text(self, sentence: str, action: str = "") -> None:
        self._sentence = sentence
        self._action = action
        self.update(Text(self._text()))
