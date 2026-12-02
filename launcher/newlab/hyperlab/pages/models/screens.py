"""One input line, used for a folder path or one editor value."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from hyperlab.components import ActionChip


class PromptScreen(ModalScreen[str | None]):
    DEFAULT_CSS = """
    PromptScreen {
        align: center middle;
        background: $surface 80%;
    }
    PromptScreen .prompt {
        width: 70;
        height: auto;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    PromptScreen .prompt-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    PromptScreen .prompt-body {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    PromptScreen .prompt-actions {
        height: 3;
        margin-top: $space-2;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "accept", "Use"),
    ]

    def __init__(
        self,
        title: str,
        value: str = "",
        body: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._value = value
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(classes="prompt"):
            yield Static(self._title, classes="prompt-title")
            if self._body:
                yield Static(self._body, classes="prompt-body")
            yield Input(value=self._value, id="prompt-input")
            with Horizontal(classes="prompt-actions"):
                yield ActionChip("Use", "filled", id="prompt-use")
                yield ActionChip("Cancel", "outlined", id="prompt-cancel")

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_accept()

    def on_action_chip_pressed(self, message: ActionChip.Pressed) -> None:
        if message.chip.id == "prompt-use":
            self.action_accept()
        else:
            self.action_cancel()

    def action_accept(self) -> None:
        self.dismiss(self.query_one("#prompt-input", Input).value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)
