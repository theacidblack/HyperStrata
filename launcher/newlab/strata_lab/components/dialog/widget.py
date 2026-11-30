"""Modal confirmation. A destructive action defaults to Cancel."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from ..action_chip import ActionChip


class Dialog(ModalScreen[bool]):
    DEFAULT_CSS = """
    Dialog {
        align: center middle;
        background: $surface 80%;
    }
    Dialog .dialog {
        width: 60;
        height: auto;
        max-height: 24;
        background: $surface-container-high;
        border: $shape-hard $primary;
        padding: $space-2 $space-3;
    }
    Dialog .dialog-title {
        color: $primary;
        text-style: bold;
        margin-bottom: $space-1;
    }
    Dialog .dialog-body {
        color: $on-surface;
    }
    Dialog .dialog-actions {
        height: 3;
        margin-top: $space-2;
    }
    """

    BINDINGS = [
        Binding("y", "confirm", "Confirm"),
        Binding("enter", "confirm", "Confirm"),
        Binding("n", "cancel", "Cancel"),
        Binding("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self,
        title: str,
        body: str = "",
        confirm: str = "Confirm",
        cancel: str = "Cancel",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._body = body
        self._confirm = confirm
        self._cancel = cancel

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static(self._title, classes="dialog-title")
            if self._body:
                yield Static(self._body, classes="dialog-body")
            with Horizontal(classes="dialog-actions"):
                yield ActionChip(self._confirm, "filled", id="dialog-confirm")
                if self._cancel:
                    yield ActionChip(self._cancel, "outlined", id="dialog-cancel")

    def on_action_chip_pressed(self, message: ActionChip.Pressed) -> None:
        self.dismiss(message.chip.id == "dialog-confirm")

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)
