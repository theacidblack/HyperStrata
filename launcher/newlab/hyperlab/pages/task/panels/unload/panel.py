"""The unload intro: the same shape as the load, held until the port is free.

The stage log shows the unload steps the service reported; with no fine lines
it names only what the state proves and the closed port.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import Panel
from hyperlab.tokens import palette
from ...intro import hero_text, log_rows_height, log_text
from ...load import UnloadState


class UnloadPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Unload", "", **kwargs)
        self.state: UnloadState | None = None
        self.tick = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="unload-hero")
        yield Static("", id="unload-log")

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

    def set_state(self, state: UnloadState) -> None:
        self.state = state
        self.paint()

    def animate(self, tick: int) -> None:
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
            hero = self.query_one("#unload-hero", Static)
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
                percent=None,
                tick=self.tick,
                elapsed=state.elapsed_text,
                role=self._role,
                compact=compact,
            )
        )

    def _paint_log(self) -> None:
        state = self.state
        if state is None:
            return
        try:
            log = self.query_one("#unload-log", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        width = int(log.size.width) or self._window_size()[0]
        window_height = self._window_size()[1]
        log.update(
            log_text(
                max(1, width),
                log_rows_height(window_height),
                state.stages,
                role=self._role,
                empty="waiting for the engine to report",
            )
        )

    def reload(self) -> None:
        if self.state is not None:
            self.paint()


__all__ = ["UnloadPanel"]
