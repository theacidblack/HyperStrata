"""One text input in a modal, with the lab's one input behaviour.

Enter and Ctrl+S apply the typed value; Esc cancels and changes nothing;
Backspace edits; the box opens with the old value selected, so the first
keystroke replaces it instead of appending to it (legacy ``Handle-InputKey``).
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from ..action_chip import ActionChip


class TextDialog(ModalScreen[str | None]):
    DEFAULT_CSS = """
    TextDialog {
        align: center middle;
        background: $surface 80%;
    }
    TextDialog .text-dialog {
        width: 90%;
        max-width: 70;
        height: auto;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    TextDialog .text-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    TextDialog .text-body {
        color: $on-surface-variant;
        margin-bottom: $space-1;
    }
    TextDialog .text-actions {
        height: 3;
        margin-top: $space-2;
    }
    TextDialog Input {
        background: $surface-container;
        color: $on-surface;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+s", "accept", "Apply"),
    ]

    def __init__(
        self,
        title: str,
        value: str = "",
        body: str = "",
        confirm: str = "Apply",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._value = value
        self._body = body
        self._confirm = confirm

    def compose(self) -> ComposeResult:
        with Vertical(classes="text-dialog"):
            yield Static(self._title, classes="text-title")
            if self._body:
                yield Static(self._body, classes="text-body")
            yield Input(value=self._value, id="text-dialog-input")
            with Horizontal(classes="text-actions"):
                yield ActionChip(self._confirm, "filled", id="text-apply")
                yield ActionChip("Cancel", "outlined", id="text-cancel")

    def on_mount(self) -> None:
        field = self.query_one("#text-dialog-input", Input)
        field.focus()
        try:
            field.select_all()
        except Exception:  # noqa: BLE001 - older Textual keeps the cursor
            pass

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.action_accept()

    def on_action_chip_pressed(self, message: ActionChip.Pressed) -> None:
        if message.chip.id == "text-apply":
            self.action_accept()
        else:
            self.action_cancel()

    def value(self) -> str:
        return self.query_one("#text-dialog-input", Input).value.strip()

    def action_accept(self) -> None:
        self.dismiss(self.value())

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["TextDialog"]
