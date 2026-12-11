"""The one block every page is made of: title, subtitle, body."""

from __future__ import annotations

from typing import Iterator

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static


class Panel(Vertical):
    DEFAULT_CSS = """
    Panel {
        background: transparent;
        border: none;
        border-top: solid $surface-line-dim;
        padding: 0 1;
        height: auto;
        width: 1fr;
    }
    Panel.-fill {
        height: 1fr;
    }
    Panel .panel-head {
        height: 1;
        margin-bottom: 0;
    }
    Panel .panel-title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
        color: $on-surface;
    }
    Panel .panel-subtitle {
        width: 1fr;
        color: $on-surface-variant;
    }
    Panel .panel-body {
        height: auto;
    }
    Panel.-secondary {
        display: none;
    }
    """

    def __init__(self, title: str, subtitle: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.title = title
        self.subtitle = subtitle
        self.add_class("-panel")

    def header(self) -> Iterator[Static | Horizontal]:
        """The head row, also usable by a panel that composes its own body."""
        with Horizontal(classes="panel-head"):
            yield Static(self.title, classes="panel-title")
            if self.subtitle:
                yield Static(self.subtitle, classes="panel-subtitle")

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Vertical(classes="panel-body")

    def reload(self) -> None:
        """Panels that read data override this; static panels do nothing."""
