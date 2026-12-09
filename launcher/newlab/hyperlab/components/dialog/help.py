"""Scrollable key help: one section per screen plus the global law.

The list scrolls by whole rows.  Esc, Backspace and ? close it; W/S and the
arrows move one row, PgUp/PgDn one page, Home/End to an end.  Every key is
listed once here because the rows come from ``hyperlab.keymap``; the digit
rows are built from the real tab bar, so they can never disagree with it.
"""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from hyperlab import keymap

from .modal import modal_css


class HelpScreen(ModalScreen[None]):
    DEFAULT_CSS = modal_css("HelpScreen", ".help-box", fill_height=True) + """
    /* The body is a list that scrolls: one row of vertical padding instead of
       two buys two more visible rows at 80x24, so a page's whole key set (and
       the shell keys under it) is on the first screen, not scrolled away. */
    HelpScreen .help-box {
        padding: $space-1 $space-3;
    }
    HelpScreen .help-title {
        color: $on-surface;
        text-style: bold;
        height: 1;
    }
    HelpScreen .help-body {
        height: 1fr;
        color: $on-surface;
    }
    HelpScreen .help-hint {
        height: 1;
        color: $on-surface-variant;
    }
    """

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("backspace", "close", "Close", show=False),
        Binding("question_mark", "close", "Close", show=False),
        Binding("w", "scroll(-1)", "Up", show=False),
        Binding("s", "scroll(1)", "Down", show=False),
        Binding("up", "scroll(-1)", "Up", show=False),
        Binding("down", "scroll(1)", "Down", show=False),
        Binding("pageup", "page(-1)", "Page up", show=False),
        Binding("pagedown", "page(1)", "Page down", show=False),
        Binding("home", "go_home", "Top", show=False),
        Binding("end", "go_end", "Bottom", show=False),
    ]

    def __init__(
        self,
        screens: list[str] | None = None,
        tabs: list[tuple[int, str]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._lab_screens = list(screens or [])
        self._lab_tabs = list(tabs or [])
        self._lab_lines: list[str] = []
        self._lab_top = 0
        self._lab_width = 0
        self._refresh_lines()

    # --- view -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="help-box"):
            yield Static("Keys", classes="help-title")
            yield Static("", id="help-body", classes="help-body")
            yield Static("", id="help-hint", classes="help-hint")

    def on_mount(self) -> None:
        self._refresh_lines()
        self._paint()

    def on_resize(self, event: events.Resize) -> None:
        self._refresh_lines()
        self._paint()

    def _active_screen(self) -> str:
        """The screen the reader is looking at; its section leads the list."""
        try:
            return str(self.app.active_screen_key() or "")
        except Exception:  # noqa: BLE001 - before the screen is attached
            return ""

    def _body_width(self) -> int:
        """The room a help row has, measured once the box is laid out."""
        try:
            width = self.query_one("#help-body", Static).size.width
        except Exception:  # noqa: BLE001 - before the first frame
            width = 0
        if width > 0:
            return int(width)
        try:
            screen_width = int(self.size.width)
        except Exception:  # noqa: BLE001 - before the first frame
            screen_width = 80
        box = min(78, max(20, int(screen_width * 0.9)))
        return max(20, box - 6)  # border 2, padding 2, title and hint 2

    def _refresh_lines(self) -> None:
        """Wrap the rows to the box; a resize rewraps, it never clips."""
        width = self._body_width()
        if width == self._lab_width and self._lab_lines:
            return
        self._lab_width = width
        self._lab_lines = keymap.help_lines(
            self._lab_screens,
            width,
            first=self._active_screen(),
            tabs=self._lab_tabs,
        )

    def room(self) -> int:
        """Rows the body really shows; the box's own height is the measure."""
        try:
            height = self.query_one("#help-body", Static).size.height
        except Exception:  # noqa: BLE001 - before the first frame
            height = 0
        if height > 0:
            return max(1, int(height))
        try:
            screen_height = int(self.size.height)
        except Exception:  # noqa: BLE001 - before the first frame
            screen_height = 24
        return max(1, int(screen_height * 0.9) - 6)

    def max_offset(self) -> int:
        return max(0, len(self._lab_lines) - self.room())

    def visible_lines(self) -> list[str]:
        end = self._lab_top + self.room()
        return self._lab_lines[self._lab_top : end]

    def _paint(self) -> None:
        self._refresh_lines()
        self._lab_top = max(0, min(self._lab_top, self.max_offset()))
        end = min(len(self._lab_lines), self._lab_top + self.room())
        try:
            self.query_one("#help-body", Static).update("\n".join(self.visible_lines()))
            self.query_one("#help-hint", Static).update(
                "esc close   ? close   w/s scroll   "
                f"{self._lab_top + 1}-{end} of {len(self._lab_lines)}"
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    # --- movement -------------------------------------------------------
    def action_scroll(self, delta: int) -> None:
        self._lab_top = max(0, min(self._lab_top + int(delta), self.max_offset()))
        self._paint()

    def action_page(self, direction: int) -> None:
        self.action_scroll(int(direction) * self.room())

    def action_go_home(self) -> None:
        self._lab_top = 0
        self._paint()

    def action_go_end(self) -> None:
        self._lab_top = self.max_offset()
        self._paint()

    def action_close(self) -> None:
        self.dismiss(None)


__all__ = ["HelpScreen"]
