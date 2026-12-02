"""One text question, on its own modal screen.

Used for a path and for a small number; the page keeps the validation and
shows a refusal sentence here instead of letting a bad value through.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static


class AskScreen(ModalScreen[str | None]):
    DEFAULT_CSS = """
    AskScreen {
        align: center middle;
        background: $surface 80%;
    }
    AskScreen #ask-box {
        width: 64;
        max-width: 90%;
        height: auto;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    AskScreen .ask-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    AskScreen .ask-question {
        color: $on-surface;
        margin-bottom: $space-1;
    }
    AskScreen .ask-error {
        color: $error;
        height: auto;
    }
    AskScreen .ask-hint {
        color: $on-surface-variant;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        title: str,
        question: str,
        value: str = "",
        hint: str = "Enter accepts. Esc cancels.",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._question = question
        self._value = value
        self._hint = hint

    def compose(self) -> ComposeResult:
        with Vertical(id="ask-box"):
            yield Static(self._title, classes="ask-title")
            yield Static(self._question, classes="ask-question")
            yield Input(value=self._value, id="ask-input")
            yield Static("", id="ask-error", classes="ask-error")
            yield Static(self._hint, classes="ask-hint")

    def on_mount(self) -> None:
        self.query_one("#ask-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.submit()

    def submit(self) -> None:
        text = self.query_one("#ask-input", Input).value.strip()
        if not text:
            self.query_one("#ask-error", Static).update("a value is needed")
            return
        self.dismiss(text)

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["AskScreen"]
