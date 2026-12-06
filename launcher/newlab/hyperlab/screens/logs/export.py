"""A one-line folder prompt for the log export. No page knowledge."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from hyperlab.components import ActionChip


class FolderPrompt(ModalScreen[str | None]):
    """Type a folder; Enter accepts, Escape cancels."""

    DEFAULT_CSS = """
    FolderPrompt {
        align: center middle;
        background: $surface 80%;
    }
    FolderPrompt .folder-box {
        width: 70;
        height: auto;
        padding: $space-2 $space-3;
        background: $surface-container-high;
        border: $shape-hard $primary;
    }
    FolderPrompt .folder-title {
        color: $primary;
        text-style: bold;
        margin-bottom: $space-1;
    }
    FolderPrompt .folder-body {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    FolderPrompt .folder-actions {
        height: 3;
        margin-top: $space-2;
    }
    FolderPrompt Input {
        background: $surface-container;
        color: $on-surface;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, value: str = "", body: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._value = value
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(classes="folder-box"):
            yield Static(self._title, classes="folder-title")
            if self._body:
                yield Static(self._body, classes="folder-body")
            yield Input(value=self._value, placeholder="folder path", id="folder-input")
            with Horizontal(classes="folder-actions"):
                yield ActionChip("Export", "filled", id="folder-use")
                yield ActionChip("Cancel", "outlined", id="folder-cancel")

    def on_mount(self) -> None:
        self.query_one("#folder-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_accept()

    def on_action_chip_pressed(self, message: ActionChip.Pressed) -> None:
        if message.chip.id == "folder-use":
            self.action_accept()
        else:
            self.action_cancel()

    def action_accept(self) -> None:
        self.dismiss(self.query_one("#folder-input", Input).value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["FolderPrompt"]
