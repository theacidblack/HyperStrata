"""One input line for one value: the only prompt modal in the lab.

The editor, the Models page and the preset screens all ask for a typed value
with this widget.  It owns one key contract (Esc cancels, Ctrl+S or Enter
accepts), an optional validator, and one visible error line, so a refusal is
never only a toast that scrolls away.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from ..action_chip import ActionChip
from .modal import modal_css


class PromptScreen(ModalScreen[str | None]):
    """Ask for one line of text; dismiss with the value or None.

    ``validator`` receives the stripped text and returns one sentence when the
    value is refused, or "" when it is acceptable.  A refused value stays in
    the box with the sentence under it.
    """

    DEFAULT_CSS = modal_css("PromptScreen", ".prompt") + """
    PromptScreen .prompt-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    PromptScreen .prompt-body,
    PromptScreen .prompt-error {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    PromptScreen .prompt-error {
        color: $error;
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
        *,
        confirm: str = "Use",
        validator=None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._value = value
        self._body = body
        self._confirm = confirm
        self._validator = validator

    def compose(self) -> ComposeResult:
        with Vertical(classes="prompt"):
            yield Static(self._title, classes="prompt-title")
            if self._body:
                yield Static(self._body, classes="prompt-body")
            yield Input(value=self._value, id="prompt-input")
            yield Static("", classes="prompt-error", id="prompt-error")
            with Horizontal(classes="prompt-actions"):
                yield ActionChip(self._confirm, "filled", id="prompt-use")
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
        value = self.query_one("#prompt-input", Input).value.strip()
        if self._validator is not None:
            error = str(self._validator(value) or "")
            if error:
                self.query_one("#prompt-error", Static).update(error)
                return
        self.dismiss(value)

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["PromptScreen"]
