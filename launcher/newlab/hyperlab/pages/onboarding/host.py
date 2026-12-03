"""A pushed page as a screen (Setup, Task, Load, Unload).

A page is a widget meant for the shell's page host.  Some pages are used as a
screen instead: they take the whole body, Esc leaves them, and the result is the
page's last message so the opener can say it in the status line.  The wrapper
holds no behaviour of its own; it forwards Esc to the page first, so a page can
use Esc to close one level inside itself.
"""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen


class PageScreen(Screen[Any]):
    """One page, full screen, with Esc closing it."""

    BINDINGS = [Binding("escape", "close_page", "Back", show=False)]
    DEFAULT_CSS = """
    PageScreen {
        background: $surface;
        padding: 0 $space-2;
    }
    PageScreen .lab-page {
        width: 1fr;
        height: 1fr;
    }
    """

    def __init__(
        self,
        page,
        screen_key: str = "",
        title: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.page = page
        self.SCREEN_KEY = screen_key or str(getattr(page, "SCREEN_KEY", "") or "")
        self.screen_title = title
        if not getattr(page, "id", None):
            page.id = f"{self.SCREEN_KEY or 'pushed'}-page"
        page.add_class("lab-page")

    def compose(self) -> ComposeResult:
        yield self.page

    def on_mount(self) -> None:
        focus = getattr(self.page, "focus", None)
        if callable(focus):
            try:
                focus()
            except Exception:  # noqa: BLE001 - a page may not be focusable yet
                pass
        reload = getattr(self.page, "reload", None)
        if callable(reload):
            try:
                reload()
            except Exception:  # noqa: BLE001 - a missing file is not fatal
                pass

    def action_close_page(self) -> None:
        back = getattr(self.page, "back", None)
        if callable(back):
            try:
                if back():
                    return
            except Exception:  # noqa: BLE001 - closing never fails the app
                pass
        self.dismiss(str(getattr(self.page, "last_message", "") or ""))

    # Tab bar keys belong to the shell, not to a pushed page.  Swallowing them
    # keeps the page in front until Esc; a page's own binding still wins.
    _SWALLOW = ("tab", "shift+tab", "a", "d", "left", "right")

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        key = str(event.key)
        if key in self._SWALLOW:
            event.stop()
            return
        if len(key) == 1 and key.isdigit():
            event.stop()
            # A swallowed digit with no answer looks broken.  Say the one step
            # that leaves this screen; post it after this key, because every
            # key clears the toast first.
            try:
                self.app.call_after_refresh(
                    self.app.notify,
                    "Esc closes this screen; then the digit opens a tab",
                )
            except Exception:  # noqa: BLE001 - a notice never fails a page
                pass

    @property
    def status(self) -> str:
        return str(getattr(self.page, "status", "") or "")


__all__ = ["PageScreen"]
