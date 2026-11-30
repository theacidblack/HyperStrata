"""A titled surface for one small group of values."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from ...tokens.type import tracked


class Card(Vertical):
    DEFAULT_CSS = """
    Card {
        background: $surface-container;
        border: $shape-soft $outline-variant;
        padding: $space-1 $space-2;
        height: auto;
    }
    Card.-fill {
        height: 1fr;
    }
    Card .card-title {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    """

    def __init__(self, title: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.title = title
        self.add_class("-card")

    def compose(self) -> ComposeResult:
        if self.title:
            yield Static(tracked(self.title), classes="card-title")

    def set_title(self, title: str) -> None:
        self.title = title
        try:
            self.query_one(".card-title", Static).update(tracked(title))
        except Exception:  # noqa: BLE001 - an empty card has no label yet
            pass
