"""The two Build pickers: GPU lanes and the CPU instruction set.

Both are the same widget with different rows.  The old lab's rule is kept:
space ticks, backspace unticks, enter applies, esc leaves without a change.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static


class MultiPick(ModalScreen[list[str] | None]):
    """Tick several rows, then Enter.  Values, not labels, come back."""

    DEFAULT_CSS = """
    MultiPick {
        align: center middle;
        background: transparent;
    }
    MultiPick .pick-box {
        width: 78;
        max-width: 96%;
        height: auto;
        padding: $space-1 $space-2;
        background: transparent;
        border: none;
    }
    MultiPick .pick-title {
        text-style: bold;
        color: $on-surface;
        height: 1;
    }
    MultiPick .pick-row {
        height: 1;
        width: 1fr;
    }
    MultiPick .pick-row.on {
        background: $sel-bg;
        color: $accent;
    }
    MultiPick .pick-row.cursor {
        background: $sel-bg;
    }
    MultiPick .pick-hint {
        height: 1;
        color: $on-surface-variant;
    }
    """

    BINDINGS = [
        Binding("space", "toggle", "Tick", show=False),
        Binding("backspace", "untick", "Untick", show=False),
        Binding("enter", "apply", "Apply", show=False, priority=True),
        Binding("w", "up", "Up", show=False),
        Binding("s", "down", "Down", show=False),
        Binding("up", "up", "Up", show=False),
        Binding("down", "down", "Down", show=False),
        Binding("escape", "cancel", "Leave", show=False, priority=True),
    ]

    def __init__(
        self,
        title: str,
        rows: list[tuple[str, str, str]],
        selected: list[str],
        *,
        exclusive: bool = False,
    ) -> None:
        super().__init__()
        self.title_text = title
        self.rows = rows
        self.selected = {str(value) for value in selected}
        self.index = 0
        # The CPU list's first row is "auto": it cannot be combined with a tick.
        self.exclusive = exclusive

    def compose(self) -> ComposeResult:
        with Vertical(classes="pick-box"):
            yield Static(self.title_text, classes="pick-title")
            for position, _row in enumerate(self.rows):
                yield Static("", classes="pick-row", id=f"pick-{position}")
            yield Static(
                "space ticks   backspace unticks   enter applies   esc leaves",
                classes="pick-hint",
            )

    def on_mount(self) -> None:
        self._paint()

    def _paint(self) -> None:
        for position, (label, value, note) in enumerate(self.rows):
            try:
                widget = self.query_one(f"#pick-{position}", Static)
            except Exception:  # noqa: BLE001 - first frame
                return
            tick = "x" if value in self.selected else " "
            mark = ">" if position == self.index else " "
            text = f"{mark} [{tick}] {label}"
            if note:
                text += f"   {note}"
            widget.update(text)
            widget.set_class(value in self.selected, "on")
            widget.set_class(position == self.index, "cursor")

    def _move(self, delta: int) -> None:
        if not self.rows:
            return
        self.index = (self.index + delta) % len(self.rows)
        self._paint()

    def action_up(self) -> None:
        self._move(-1)

    def action_down(self) -> None:
        self._move(1)

    def action_toggle(self) -> None:
        if not self.rows:
            return
        value = self.rows[self.index][1]
        if value in self.selected:
            self.selected.discard(value)
        else:
            if self.exclusive:
                # The first row is "none/auto": it stands alone, and any other
                # tick clears it.
                first = self.rows[0][1]
                if value == first:
                    self.selected.clear()
                else:
                    self.selected.discard(first)
            self.selected.add(value)
        self._paint()

    def action_untick(self) -> None:
        if self.rows:
            self.selected.discard(self.rows[self.index][1])
            self._paint()

    def action_apply(self) -> None:
        order = [value for _label, value, _note in self.rows if value in self.selected]
        self.dismiss(order)

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["MultiPick"]
