"""One rail row. Keys stay the primary route; click is a convenience."""

from __future__ import annotations

from textual.binding import Binding
from textual.message import Message
from textual.widgets import Static


class NavItem(Static):
    DEFAULT_CSS = """
    NavItem {
        height: 1;
        width: 1fr;
        margin: 0 $space-1;
        padding: 0;
        content-align: left middle;
        color: $on-surface-variant;
    }
    NavItem:hover {
        background: $surface-container-high;
    }
    NavItem:focus {
        background: $surface-container-high;
    }
    NavItem.-active {
        background: $primary-container;
        color: $on-primary-container;
        text-style: bold;
    }
    NavItem.-active:focus {
        background: $primary-container;
    }
    NavItem.-compact {
        content-align: center middle;
        margin: 0;
    }
    """

    can_focus = True

    class Selected(Message):
        def __init__(self, page: str) -> None:
            self.page = page
            super().__init__()

    def __init__(self, glyph: str, label: str, page: str, **kwargs) -> None:
        super().__init__(self._text(glyph, label), **kwargs)
        self.glyph = glyph
        self.label = label
        self.page = page
        self._compact = False
        self.add_class("-nav-item")

    @staticmethod
    def _text(glyph: str, label: str) -> str:
        return f"{glyph}  {label}"

    def set_compact(self, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        self.set_class(compact, "-compact")
        self.update(self.glyph if compact else self._text(self.glyph, self.label))

    def on_click(self) -> None:
        self.focus()
        self.post_message(self.Selected(self.page))

    def action_select(self) -> None:
        self.post_message(self.Selected(self.page))
