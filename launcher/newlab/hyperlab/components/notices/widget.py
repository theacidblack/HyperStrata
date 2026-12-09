"""The notices ring: the last results, with severity, time and copyable text.

The toast is for the moment; this ring is for the session.  Every result the
shell shows is kept here (50 at most), reachable with ``!``, so a message that
scrolled away can still be read, copied and acted on.  Failures are handed to
the server's runtime-record hook when that hook exists.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

LIMIT = 50


@dataclass(frozen=True)
class Notice:
    """One result: what happened, how bad, and when."""

    text: str
    severity: str = "information"
    at: datetime | None = None

    def line(self) -> str:
        stamp = self.at.strftime("%H:%M:%S") if self.at else "--:--:--"
        return f"{stamp}  {self.severity.upper():<11}  {self.text}"


class NoticeRing:
    """A bounded, newest-first history of results."""

    def __init__(self, limit: int = LIMIT) -> None:
        self.limit = max(1, int(limit))
        self._items: deque[Notice] = deque(maxlen=self.limit)

    def add(
        self,
        text: object,
        severity: str = "information",
        at: datetime | None = None,
    ) -> Notice | None:
        body = " ".join(str(text or "").split())
        if not body:
            return None
        notice = Notice(
            body,
            str(severity or "information").strip().lower() or "information",
            at or datetime.now(),
        )
        self._items.appendleft(notice)
        return notice

    def items(self) -> list[Notice]:
        """Newest first."""
        return list(self._items)

    def text(self) -> str:
        return "\n".join(notice.line() for notice in self._items)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class NoticesScreen(ModalScreen[None]):
    """The ring, read-only and copyable: ``y`` copies the whole list."""

    DEFAULT_CSS = """
    NoticesScreen {
        align: center middle;
        background: $surface 80%;
    }
    NoticesScreen .notices-box {
        width: 90%;
        max-width: 100;
        height: 80%;
        background: $surface-container-high;
        border: round $outline;
        padding: $space-1 $space-2;
    }
    NoticesScreen .notices-title {
        text-style: bold;
        color: $on-surface;
        height: 1;
    }
    NoticesScreen .notices-body {
        height: 1fr;
        color: $on-surface;
    }
    NoticesScreen .notices-hint {
        height: 1;
        color: $on-surface-variant;
    }
    """

    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("backspace", "close", "Close", show=False),
        Binding("question_mark", "close", "Close", show=False),
        Binding("y", "copy", "Copy all"),
        Binding("c", "copy", "Copy all", show=False),
    ]

    def __init__(self, ring: NoticeRing, **kwargs) -> None:
        super().__init__(**kwargs)
        self.ring = ring

    def compose(self) -> ComposeResult:
        with Vertical(classes="notices-box"):
            yield Static("Notices", classes="notices-title")
            yield Static("", id="notices-body", classes="notices-body")
            yield Static(
                "esc close   y copy all",
                id="notices-hint",
                classes="notices-hint",
            )

    def on_mount(self) -> None:
        self._paint()

    def _paint(self) -> None:
        items = self.ring.items()
        body = (
            self.ring.text()
            if items
            else "No notices yet. Results and errors from your actions appear here."
        )
        try:
            self.query_one("#notices-body", Static).update(body)
        except Exception:  # noqa: BLE001 - before the first frame
            pass

    def action_copy(self) -> None:
        text = self.ring.text()
        if not text:
            return
        try:
            self.app.copy_to_clipboard(text)
            self.query_one("#notices-hint", Static).update(
                f"copied {len(self.ring)} notices   esc close"
            )
        except Exception:  # noqa: BLE001 - a clipboard may be absent
            self.query_one("#notices-hint", Static).update(
                "could not copy; select the text with the mouse   esc close"
            )

    def action_close(self) -> None:
        self.dismiss(None)


__all__ = ["LIMIT", "Notice", "NoticeRing", "NoticesScreen"]
