"""The boot card: the product name, then the installed version below it.

Two honest elements, calm and on one column.  There is no progress bar: the
wait is fixed, so a bar would claim work that is not happening.  The card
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

TICK_SECONDS = 0.05
LOAD_SECONDS = 2.20
HOLD_SECONDS = 0.40
AUTO_SECONDS = LOAD_SECONDS + HOLD_SECONDS

# One spinner, four frames, fast enough to read as motion rather than a blink.
SPINNER = "|/-\\"
SPINNER_SECONDS = 0.10
# The mark reveals in about a quarter second, then the card keeps breathing.
REVEAL_SECONDS = 0.04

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


def block_rows(word: str) -> list[str]:
    rows: list[str] = []
    for row in range(5):
        pieces = [_FONT.get(ch.upper(), ("     ",) * 5)[row] for ch in word]
        rows.append(" ".join(pieces).replace("#", _BLOCK))
    return rows


class BootScreen(Screen[None]):
    SCREEN_KEY = "boot"
    DEFAULT_CSS = """
    /* A splash owns its canvas: it covers the app behind it, so the logo and
       the version never mix with the page that is already drawn. */
    BootScreen {
        background: $surface-container-high;
    }
    BootScreen #boot-canvas {
        width: 1fr;
        height: 1fr;
        background: $surface-container-high;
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

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self._paint()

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

    def _canvas(self) -> Text:
        width = max(1, int(self.size.width or 80))
        height = max(1, int(self.size.height or 24))
        accent = self._role("accent")
        muted = self._role("muted")

        logo = block_rows(brand.PRODUCT)
        version = self._version()
        logo_width = max(cell_len(row) for row in logo)
        # Keep the frame stable while the logo reveals: every row reserves its
        # cells, so nothing jumps when a row appears.
        block = max(logo_width, cell_len(version))
        left = max(0, (width - block) // 2)
        top = max(1, (height - (len(logo) + 5 + spacing.SPACE_1)) // 2)
        pad = " " * left

        shown = min(len(logo), 1 + int(self.elapsed / REVEAL_SECONDS))
        lines: list[Text] = [Text("") for _ in range(top)]
        for index, row in enumerate(logo):
            if index < shown:
                lines.append(Text(pad + row, style=f"bold {accent}"))
            else:
                lines.append(Text(pad + " " * cell_len(row)))
        lines.append(Text(""))
        if self.elapsed < AUTO_SECONDS:
            frame = int(self.elapsed / SPINNER_SECONDS) % len(SPINNER)
            if self.elapsed >= LOAD_SECONDS * 0.72:
                word = "opening the lab"
            elif self.elapsed >= LOAD_SECONDS * 0.30:
                word = "warming the screen"
            else:
                word = "starting"
            lines.append(
                Text(
                    pad + SPINNER[frame] + "  " + word,
                    style=muted,
                )
            )
        # One version line, once: it used to be printed in the phase branch
        # and again below it, so the finished card carried it twice.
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
