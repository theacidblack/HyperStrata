"""The load intro: mark, one big line, an honest indicator and a stage log.

The percentage comes only from the engine's own line.  With no percentage the
indicator travels and the caption names the state, so the view never invents
progress.  The stage log shows only the steps the service reported, never raw
engine spam.

The page owns the clock; this widget paints one frame from a state it is given.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import Panel
from hyperlab.tokens import palette
from ...intro import hero_text, log_rows_height, log_text
from ...load import LoadState


class LoadPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Load", "", **kwargs)
        self.state: LoadState | None = None
        self.tick = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="load-hero")
        yield Static("", id="load-log")

    # --- painting ------------------------------------------------------
    def _role(self, name: str) -> str:
        try:
            theme = str(self.app.theme)
        except Exception:  # noqa: BLE001 - no app before mount
            theme = palette.DEFAULT_THEME
        return palette.colour(theme, name)

    def _window_size(self) -> tuple[int, int]:
        try:
            return int(self.app.size.width), int(self.app.size.height)
        except Exception:  # noqa: BLE001 - no screen yet
            return 80, 24

    def set_state(self, state: LoadState) -> None:
        self.state = state
        self.paint()

    def animate(self, tick: int) -> None:
        """One animation frame: repaint only the hero, never the log."""
        if self.state is None:
            return
        self.tick = int(tick)
        self._paint_hero()

    def paint(self) -> None:
        self._paint_hero()
        self._paint_log()

    def _paint_hero(self) -> None:
        state = self.state
        if state is None:
            return
        try:
            hero = self.query_one("#load-hero", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        width = int(hero.size.width) or self._window_size()[0]
        height = int(hero.size.height) or self._window_size()[1]
        window_width, window_height = self._window_size()
        compact = window_width < 100 or window_height < 30
        hero.update(
            hero_text(
                max(1, width),
                max(1, height),
                title=state.title,
                word=state.word,
                detail=state.detail,
                percent=state.percent,
                tick=self.tick,
                elapsed=state.elapsed,
                role=self._role,
                compact=compact,
            )
        )

    def _paint_log(self) -> None:
        state = self.state
        if state is None:
            return
        try:
            log = self.query_one("#load-log", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        width = int(log.size.width) or self._window_size()[0]
        window_width, window_height = self._window_size()
        rows = log_rows_height(window_height)
        hint = ""
        if state.stalled:
            hint = state.line_age_text or "the engine has gone quiet"
        log.update(
            log_text(
                max(1, width),
                rows,
                state.stages,
                role=self._role,
                empty="waiting for the first engine line",
                footer_hint=hint,
            )
        )

    def reload(self) -> None:
        if self.state is not None:
            self.paint()


__all__ = ["LoadPanel"]
