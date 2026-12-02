"""A scrollable list of one page's verbs, so no action needs a letter.

The shell opens it with Space on a page.  W/S and the arrows move the marked
row, Enter or Space runs it, Esc or Backspace closes it without doing
anything.  The list is plain text, so it keeps every verb visible even when a
narrow footer has to wrap.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static


class MenuScreen(ModalScreen[object]):
    """One action list: label, the letter it also has, and its value."""

    DEFAULT_CSS = """
    MenuScreen {
        align: center middle;
        background: $surface 80%;
    }
    MenuScreen .menu-box {
        width: 90%;
        max-width: 64;
        height: auto;
        max-height: 80%;
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }
    MenuScreen .menu-title {
        color: $on-surface;
        text-style: bold;
        margin-bottom: $space-1;
    }
    MenuScreen .menu-scroll {
        height: auto;
        max-height: 20;
    }
    MenuScreen .menu-row {
        height: 1;
        color: $on-surface;
    }
    MenuScreen .menu-row.-cursor {
        background: $primary-container;
        color: $on-primary-container;
        text-style: bold;
    }
    MenuScreen .menu-hint {
        color: $on-surface-variant;
        margin-top: $space-1;
    }
    """

    BINDINGS = [
        Binding("w", "move(-1)", "Up", show=False),
        Binding("up", "move(-1)", "Up", show=False),
        Binding("s", "move(1)", "Down", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("pageup", "page(-1)", "Page up", show=False),
        Binding("pagedown", "page(1)", "Page down", show=False),
        Binding("home", "first", "First", show=False),
        Binding("end", "last", "Last", show=False),
        Binding("enter", "choose", "Run"),
        Binding("space", "choose", "Run"),
        Binding("escape", "cancel", "Close"),
        Binding("backspace", "cancel", "Close", show=False),
    ]

    def __init__(
        self,
        title: str,
        rows: list[tuple[str, str, object]],
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._rows = list(rows)
        self._cursor = 0

    # --- view -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Vertical(classes="menu-box"):
            yield Static(self._title, classes="menu-title")
            with VerticalScroll(classes="menu-scroll"):
                yield Static("", id="menu-list", classes="menu-body")
            yield Static("", id="menu-hint", classes="menu-hint")

    def on_mount(self) -> None:
        self._paint()

    def _line(self, index: int, label: str, key: str) -> str:
        marker = "> " if index == self._cursor else "  "
        key_text = f"{key:<8}" if key else " " * 8
        return f"{marker}{key_text}{label}"

    def _paint(self) -> None:
        if not self._rows:
            body = "this page has no other action"
        else:
            body = "\n".join(
                self._line(index, label, key)
                for index, (label, key, _value) in enumerate(self._rows)
            )
        try:
            self.query_one("#menu-list", Static).update(body)
            self.query_one("#menu-hint", Static).update(
                "w/s move   enter run   esc close"
            )
        except Exception:  # noqa: BLE001 - before the first frame
            pass
        self._scroll_cursor()

    def _scroll_cursor(self) -> None:
        try:
            scroll = self.query_one(".menu-scroll", VerticalScroll)
            scroll.scroll_to(y=max(0, self._cursor - 2), animate=False)
        except Exception:  # noqa: BLE001 - the list may not be mounted
            pass

    # --- movement -------------------------------------------------------
    def action_move(self, delta: int) -> None:
        if not self._rows:
            return
        self._cursor = max(0, min(len(self._rows) - 1, self._cursor + int(delta)))
        self._paint()

    def page_rows(self) -> int:
        try:
            return max(1, int(self.size.height or 20) - 6)
        except Exception:  # noqa: BLE001 - before the first frame
            return 10

    def action_page(self, direction: int) -> None:
        self.action_move(int(direction) * self.page_rows())

    def action_first(self) -> None:
        self.action_move(-len(self._rows))

    def action_last(self) -> None:
        self.action_move(len(self._rows))

    # --- answers --------------------------------------------------------
    def action_choose(self) -> None:
        if not self._rows:
            self.dismiss(None)
            return
        self.dismiss(self._rows[self._cursor][2])

    def action_cancel(self) -> None:
        self.dismiss(None)

    def rows(self) -> list[tuple[str, str, object]]:
        return list(self._rows)

    def cursor(self) -> int:
        return self._cursor


__all__ = ["MenuScreen"]
