"""One-line search prompt for the log page."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static


class SearchPrompt(ModalScreen[str]):
    """Type a term; Enter applies, Escape cancels."""

    DEFAULT_CSS = """
    SearchPrompt {
        align: center middle;
        background: $surface 80%;
    }
    SearchPrompt .search-box {
        width: 60;
        height: auto;
        padding: $space-2 $space-3;
        background: $surface-container-high;
        border: $shape-hard $primary;
    }
    SearchPrompt .search-title {
        color: $primary;
        text-style: bold;
        margin-bottom: $space-1;
    }
    SearchPrompt Input {
        background: $surface-container;
        color: $on-surface;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, value: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.value = value

    def compose(self) -> ComposeResult:
        with Vertical(classes="search-box"):
            yield Static("Search the log", classes="search-title")
            yield Input(value=self.value, placeholder="text to find", id="search-input")

    def on_mount(self) -> None:
        self.query_one("#search-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)
