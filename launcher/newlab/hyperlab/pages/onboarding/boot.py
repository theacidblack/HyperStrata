"""The boot card: the product name, one loading bar, the version below it.

Owner order 2026-12-02: three elements only, calm and on one column.  No
engine checks, no log lines, no percentage: the bar is a short, fixed wait, it
finishes by itself, and any key or a click leaves it early.  Headless runs
never see it, and the saved boot setting still turns it off.
"""
from __future__ import annotations

from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Static

from hyperlab import brand
from hyperlab.tokens import spacing, palette

TICK_SECONDS = 0.02
LOAD_SECONDS = 1.0
HOLD_SECONDS = 0.20
AUTO_SECONDS = LOAD_SECONDS + HOLD_SECONDS

BAR_WIDTH = 24

# Kept for callers that still ask for the old rows; the card no longer prints
# them.  The boot card has exactly three elements.
BOOT_LINES: tuple[str, ...] = ()

_FONT: dict[str, tuple[str, ...]] = {
    "H": ("#   #", "#   #", "#####", "#   #", "#   #"),
    "Y": ("#   #", "#   #", " # # ", "  #  ", "  #  "),
    "P": ("#### ", "#   #", "#### ", "#    ", "#    "),
    "E": ("#####", "#    ", "#### ", "#    ", "#####"),
    "R": ("#### ", "#   #", "#### ", "#  # ", "#   #"),
    "S": ("#####", "#    ", "#####", "    #", "#####"),
    "T": ("#####", "  #  ", "  #  ", "  #  ", "  #  "),
    "A": (" ### ", "#   #", "#####", "#   #", "#   #"),
}
_BLOCK = "\u2588"
_TRACK = "\u2591"


def block_rows(word: str) -> list[str]:
    rows: list[str] = []
    for row in range(5):
        pieces = [_FONT.get(ch.upper(), ("     ",) * 5)[row] for ch in word]
        rows.append(" ".join(pieces).replace("#", _BLOCK))
    return rows


class BootScreen(Screen[None]):
    SCREEN_KEY = "boot"
    DEFAULT_CSS = """
    BootScreen {
        background: $surface;
    }
    BootScreen #boot-canvas {
        width: 1fr;
        height: 1fr;
        background: $surface;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._ticks = 0
        self._timer = None
        self._done = False

    def compose(self) -> ComposeResult:
        yield Static("", id="boot-canvas")

    def on_mount(self) -> None:
        self._paint()
        self._timer = self.set_interval(TICK_SECONDS, self._tick, name="boot-tick")

    @property
    def elapsed(self) -> float:
        return self._ticks * TICK_SECONDS

    def _tick(self) -> None:
        self._ticks += 1
        self._paint()
        if self.elapsed >= AUTO_SECONDS:
            self._finish()

    def _role(self, name: str) -> str:
        return palette.colour(str(self.app.theme), name)

    def _version(self) -> str:
        """The installed engine's own version line, the shell's one source."""
        reader = getattr(self.app, "version_text", None)
        if callable(reader):
            try:
                return str(reader() or "")
            except Exception:  # noqa: BLE001 - a version is a nicety here
                return ""
        return ""

    def _bar(self) -> str:
        progress = min(1.0, self.elapsed / LOAD_SECONDS)
        filled = int(round(progress * BAR_WIDTH))
        return _BLOCK * filled + _TRACK * (BAR_WIDTH - filled)

    def _canvas(self) -> Text:
        width = max(1, int(self.size.width or 80))
        height = max(1, int(self.size.height or 24))
        accent = self._role("accent")
        muted = self._role("muted")

        word = brand.PRODUCT
        version = self._version()
        bar = self._bar()
        block = max(cell_len(word), cell_len(bar), cell_len(version))
        left = max(0, (width - block) // 2)
        # Three elements, one blank row between the name and the bar; the
        # whole group sits on one calm centre line.
        top = max(1, (height - (3 + spacing.SPACE_1)) // 2)
        pad = " " * left

        lines: list[Text] = [Text("") for _ in range(top)]
        lines.append(Text(pad + word, style=f"bold {accent}"))
        lines.append(Text(""))
        lines.append(Text(pad + bar, style=accent))
        lines.append(Text(pad + version, style=muted))

        canvas = Text()
        for index, line in enumerate(lines):
            if index:
                canvas.append("\n")
            canvas.append_text(line)
        return canvas

    def _paint(self) -> None:
        if self._done:
            return
        try:
            self.query_one("#boot-canvas", Static).update(self._canvas())
        except Exception:  # noqa: BLE001 - a frame before mount is not an error
            pass

    def _finish(self) -> None:
        if self._done:
            return
        self._done = True
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:  # noqa: BLE001 - a stopped timer is fine
                pass
            self._timer = None
        try:
            self.dismiss(None)
        except Exception:  # noqa: BLE001 - closing never fails the lab
            pass

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        event.stop()
        self._finish()

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual click event
        event.stop()
        self._finish()


__all__ = [
    "AUTO_SECONDS",
    "BOOT_LINES",
    "BootScreen",
    "HOLD_SECONDS",
    "LOAD_SECONDS",
    "TICK_SECONDS",
    "block_rows",
]
