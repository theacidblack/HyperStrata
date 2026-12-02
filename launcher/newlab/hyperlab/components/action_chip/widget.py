"""A verb that a later pass wires to a real action."""

from __future__ import annotations

from textual.binding import Binding
from textual.message import Message
from textual.widgets import Static

VARIANTS = ("filled", "outlined", "disabled")


class ActionChip(Static):
    DEFAULT_CSS = """
    ActionChip {
        width: auto;
        height: 3;
        padding: 0 $space-2;
        margin-right: $space-1;
        text-style: bold;
        content-align: center middle;
        transition: background $motion-highlight, color $motion-highlight;
    }
    ActionChip.-filled {
        background: $sel-bg;
        color: $on-surface;
        border: $shape-soft $outline;
    }
    ActionChip.-outlined {
        background: $surface;
        border: $shape-soft $outline;
        color: $on-surface;
    }
    ActionChip:hover {
        background: $hover-bg;
    }
    ActionChip.-disabled {
        background: $surface-container-high;
        color: $disabled;
        border: $shape-soft $outline-variant;
    }
    ActionChip.-disabled:hover {
        background: $surface-container-high;
    }
    ActionChip:focus {
        border: $shape-hard $primary;
    }
    ActionChip.-disabled:focus {
        border: $shape-soft $outline-variant;
    }
    """

    can_focus = True
    BINDINGS = [
        Binding("enter", "press", "Run"),
        Binding("space", "press", "Run"),
    ]

    class Pressed(Message):
        def __init__(self, chip: "ActionChip") -> None:
            self.chip = chip
            super().__init__()

    def __init__(self, verb: str, variant: str = "filled", **kwargs) -> None:
        super().__init__(verb, **kwargs)
        self.verb = verb
        self.variant = ""
        self.add_class("-action")
        self.set_variant(variant)

    def set_variant(self, variant: str) -> None:
        self.variant = variant if variant in VARIANTS else "filled"
        for name in VARIANTS:
            self.set_class(name == self.variant, f"-{name}")
        self.set_class(self.variant == "disabled", "-disabled")

    def action_press(self) -> None:
        if self.variant != "disabled":
            self.post_message(self.Pressed(self))

    def on_click(self) -> None:
        self.action_press()
