"""The category strip under the Settings title: one chip per real group.

A chip is a mouse target and a label.  The keyboard reaches the same groups
with ``[`` and ``]``; the strip only shows where the reader is.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Static


class CategoryChip(Static):
    """One group name; a click asks the page to show that group."""

    can_focus = False

    class Chosen(Message):
        def __init__(self, key: str) -> None:
            super().__init__()
            self.key = key

    def __init__(self, key: str, label: str, **kwargs) -> None:
        super().__init__(label, **kwargs)
        self.key = key
        self.add_class("category-chip")

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual click event
        event.stop()
        self.post_message(self.Chosen(self.key))

    def set_active(self, on: bool) -> None:
        self.set_class(bool(on), "-active")


class CategoryStrip(Horizontal):
    """A one-line index of the Settings groups."""

    DEFAULT_CSS = """
    CategoryStrip {
        height: 1;
        width: 1fr;
        padding-left: $space-2;
        background: transparent;
    }
    CategoryStrip .category-chip {
        width: auto;
        height: 1;
        padding: 0 $space-1;
        color: $on-surface-variant;
    }
    CategoryStrip .category-chip.-active {
        color: $primary;
        text-style: bold;
    }
    """

    def __init__(
        self, categories: tuple[tuple[str, str], ...], current: str = "all", **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.categories = categories
        self.current = current
        self.chips: dict[str, CategoryChip] = {}

    def compose(self) -> ComposeResult:
        for key, label in self.categories:
            chip = CategoryChip(key, label, id=f"cat-{key}")
            self.chips[key] = chip
            yield chip

    def on_mount(self) -> None:
        self.set_current(self.current)

    def set_current(self, key: str) -> None:
        self.current = key
        for chip_key, chip in self.chips.items():
            chip.set_active(chip_key == key)


__all__ = ["CategoryChip", "CategoryStrip"]
