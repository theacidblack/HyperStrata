"""Live output of the configure and build commands, with its own scroll keys."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import RichLog, Static

from hyperlab.components import Panel

PAGE_LINES = 8


class BuildLogPanel(Panel):
    DEFAULT_CSS = """
    BuildLogPanel {
        height: 2fr;
        min-height: 5;
    }
    BuildLogPanel RichLog {
        height: 1fr;
        min-height: 3;
    }
    """

    def __init__(self, log_id: str = "build-log", **kwargs) -> None:
        super().__init__("Build log", "Arrows, PgUp/PgDn, Home/End scroll it.", **kwargs)
        self.log_id = log_id

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield RichLog(id=self.log_id, markup=False, wrap=True, max_lines=500)
        yield Static("", id=f"{self.log_id}-percent", classes="caption")

    def _log(self) -> RichLog:
        return self.query_one(f"#{self.log_id}", RichLog)

    def append(self, line: str) -> None:
        self._log().write(line)
        self._show_percent()

    def clear(self) -> None:
        self._log().clear()
        self._show_percent()

    # --- scroll ---------------------------------------------------------
    def percent_down(self) -> int:
        log = self._log()
        maximum = int(getattr(log, "max_scroll_y", 0) or 0)
        if maximum <= 0:
            return 0
        offset = int(log.scroll_offset.y)
        return max(0, min(100, round(100 * offset / maximum)))

    def marker(self) -> str:
        log = self._log()
        # At the end of the log the percent is 100 even before the next frame
        # settles, so a scroll to the bottom never reads "0% down".
        if getattr(log, "is_vertical_scroll_end", False):
            return "end"
        return f"{self.percent_down()}% down"

    def _show_percent(self) -> None:
        try:
            self.query_one(f"#{self.log_id}-percent", Static).update(self.marker())
        except Exception:  # noqa: BLE001 - the first frame may precede the label
            pass

    def scroll_by(self, delta: int) -> None:
        self._log().scroll_relative(y=delta, animate=False)
        self._show_percent()

    def scroll_page(self, direction: int) -> None:
        log = self._log()
        step = max(1, (log.size.height or PAGE_LINES) - 1)
        log.scroll_relative(y=direction * step, animate=False)
        self._show_percent()

    def scroll_home(self) -> None:
        self._log().scroll_to(y=0, animate=False)
        self._show_percent()

    def scroll_end(self) -> None:
        log = self._log()
        maximum = int(getattr(log, "max_scroll_y", 0) or 0)
        log.scroll_to(y=maximum, animate=False)
        self._show_percent()

    def focus_log(self) -> None:
        """Put the keyboard on the log, so its scroll keys are the page's."""
        self._log().focus()


__all__ = ["BuildLogPanel", "PAGE_LINES"]
