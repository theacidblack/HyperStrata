"""Base class shared by every lab page: panels, reload, status, cursor hooks.

The shell owns the navigation keys (``w``/``s``, the arrows, PgUp/PgDn,
Home/End) and asks the current page what they mean.  A page implements the
hooks below; a page with no cursor leaves them alone and the key does nothing.

* ``move_cursor(delta)``: one row or item; ``delta`` is +1 down, -1 up.
* ``page_move(direction)``: one page; ``direction`` is +1 down, -1 up.
* ``cursor_home()`` / ``cursor_end()``: the first and last item.
* ``back()``: leave one level inside the screen; return True when it acted.

Every hook returns True when the page moved and False when it had nothing to
move, so the shell can stay quiet instead of inventing an action.
"""

from __future__ import annotations

from textual.containers import Vertical

from hyperlab.components import Panel


class LabPage(Vertical):
    PAGE_NAME = "Page"
    can_focus = True
    DEFAULT_CSS = """
    LabPage {
        width: 1fr;
        height: 1fr;
    }
    """

    @property
    def status(self) -> str:
        return self.PAGE_NAME.upper()

    def reload(self) -> None:
        """Reload every panel this page owns. Panels read their own data."""
        for panel in self.query(Panel):
            panel.reload()

    # --- visibility ----------------------------------------------------
    def is_page_visible(self) -> bool:
        """True only while this page is the one shown and nothing hides it."""
        try:
            if self.app is None or not self.is_mounted:
                return False
        except Exception:  # noqa: BLE001 - before the first mount
            return False
        node = self
        while node is not None:
            if not node.display:
                return False
            node = node.parent
        page = str(getattr(self.app, "current_page", "") or "")
        own = str(self.id or "")
        if own.startswith("page-"):
            own = own[len("page-") :]
        else:
            own = ""
        if own and page and page != own:
            return False
        return True

    def focus_if_visible(self) -> None:
        """Take focus only if this page is shown and the shell is on the page.

        A page that appears under the tab row must not steal focus: the owner
        is still choosing a tab, and Down is the key that opens the page.
        """
        if str(getattr(self.app, "focus_level", "page")) != "page":
            return
        if self.is_page_visible() and self.can_focus:
            try:
                self.focus()
            except Exception:  # noqa: BLE001 - a page may not be focusable yet
                pass

    # --- cursor hooks (K03) --------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        """Move the page cursor by ``delta`` rows. False when it did not move."""
        return False

    def page_move(self, direction: int) -> bool:
        """Move by one page. ``direction`` is +1 down, -1 up."""
        return False

    def cursor_home(self) -> bool:
        """Put the cursor on the first item. False when there is none."""
        return False

    def cursor_end(self) -> bool:
        """Put the cursor on the last item. False when there is none."""
        return False

    def back(self) -> bool:
        """Leave one level inside the screen. True when something closed."""
        return False

    def remove_selected(self) -> bool:
        """Ask before removing the selected row. True when a question opened."""
        return False

    # --- gearbox --------------------------------------------------------
    def at_first_row(self) -> bool:
        """True when Up should leave this page for the tab row.

        A page with rows overrides this; a page that only scrolls a report
        leaves on Up, and PgUp/PgDn keep the scroll.
        """
        return True

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual click event
        """A click inside the page body engages the page."""
        try:
            setter = getattr(self.app, "set_level", None)
        except Exception:  # noqa: BLE001 - before the first mount
            return
        if callable(setter):
            setter("page")


__all__ = ["LabPage"]
