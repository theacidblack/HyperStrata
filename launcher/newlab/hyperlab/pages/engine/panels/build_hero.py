"""The build hero: the product mark beside the build's own identity.

The build is a job, not a form.  This band gives it a face: the block mark,
the serial the new binary will carry, the kind of build (full, rebuild, or a
fast update), and an honest ETA range.  The log below owns the detail.

The corner rails move, but only the corners: the mark, the serial and the
clock stay still, so a long compile is alive without being noisy.
"""

from __future__ import annotations

from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab import brand
from hyperlab.tokens import palette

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

# A full build, an incremental rebuild and a fast update are different waits.
# The range is the contract; the bar narrows it as stages pass.
KINDS: dict[str, tuple[str, float, float]] = {
    "full": ("FULL BUILD", 10.0, 20.0),
    "rebuild": ("INCREMENTAL REBUILD", 3.0, 5.0),
    "update": ("FAST UPDATE", 0.5, 1.0),
}



def block_rows(word: str) -> list[str]:
    rows: list[str] = []
    for row in range(5):
        pieces = [_FONT.get(ch.upper(), ("     ",) * 5)[row] for ch in word]
        rows.append(" ".join(pieces).replace("#", _BLOCK))
    return rows


def kind_label(kind: str) -> str:
    return KINDS.get(kind, KINDS["full"])[0]


def _minutes(value: float) -> str:
    if value < 1:
        return "under 1 MIN"
    return f"{int(round(value))} MIN"


def eta_text(kind: str, fraction: float) -> str:
    """The remaining range for this kind of build, narrowed by the bar."""
    _label, low, high = KINDS.get(kind, KINDS["full"])
    left = max(0.0, min(1.0, 1.0 - float(fraction or 0.0)))
    if kind == "update":
        return "ETA under 1 MIN"
    lo = max(0.5, low * left)
    hi = max(lo + 0.5, high * left)
    return f"ETA {_minutes(lo)}\u2013{_minutes(hi)}"


def clock_text(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60:02d}:{whole % 60:02d}"


def _fit(text: str, width: int) -> str:
    text = str(text)
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    if width == 1:
        return "\u2026"
    return text[: width - 1] + "\u2026"


class BuildHero(Static):
    """One band above the log: mark, serial, kind and ETA."""

    can_focus = False
    DEFAULT_CSS = """
    BuildHero {
        height: auto;
        width: 1fr;
        min-width: 0;
        padding: 0;
        background: transparent;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("", **kwargs)
        self.kind = "full"
        self.serial = ""
        self.stage = "ready"
        self.fraction = 0.0
        self.elapsed = 0.0
        self.running = False
        self.finished = False
        self.failed = False

    def on_mount(self) -> None:
        self._paint()

    def begin(self, kind: str = "full", serial: str = "") -> None:
        self.kind = kind if kind in KINDS else "full"
        self.serial = str(serial or "")
        self.stage = "starting"
        self.fraction = 0.0
        self.elapsed = 0.0
        self.running = True
        self.finished = False
        self.failed = False
        self._paint()

    def finish(self, ok: bool = True) -> None:
        self.running = False
        self.finished = True
        self.failed = not ok
        if ok:
            self.fraction = 1.0
        self._paint()

    def set_state(
        self,
        *,
        stage: str = "",
        fraction: float | None = None,
        elapsed: float | None = None,
    ) -> None:
        if stage:
            self.stage = stage
        if fraction is not None:
            self.fraction = max(0.0, min(1.0, float(fraction)))
        if elapsed is not None:
            self.elapsed = max(0.0, float(elapsed))
        self._paint()

    def _role(self, name: str) -> str:
        try:
            theme = str(self.app.theme)
        except Exception:  # noqa: BLE001 - before the app exists
            theme = palette.DEFAULT_THEME
        return palette.colour(theme, name)

    def _paint(self) -> None:
        try:
            self.update(self._canvas())
        except Exception:  # noqa: BLE001 - first frame before mount
            pass

    def _canvas(self) -> Text:
        width = int(self.size.width or 0) or 80
        compact = width < 92
        accent = self._role("accent")
        muted = self._role("muted")
        text = self._role("text")
        soft = self._role("text-soft")
        role = "error" if self.failed else "ok" if self.finished else "accent"

        canvas = Text()

        kind = kind_label(self.kind)
        eta = eta_text(self.kind, self.fraction)
        clock = clock_text(self.elapsed)
        serial = self.serial or "unknown"
        word = "FAILED" if self.failed else "COMPLETE" if self.finished else "BUILDING"
        logo = [brand.PRODUCT] if compact else block_rows(brand.PRODUCT)

        for logo_row in logo:
            canvas.append("  " + logo_row, style=f"bold {accent}")
            canvas.append("\n")
        canvas.append("\n")

        if compact:
            line = Text("  ")
            line.append(word, style=f"bold {self._role(role)}")
            line.append("  ·  " + kind, style=muted)
            line.append("  ·  " + clock, style=soft)
            line.append("  ·  " + eta, style=muted)
            canvas.append_text(line)
            return canvas

        def add(row: Text, label: str, value: str, style: str) -> None:
            if cell_len(row.plain) > 2:
                row.append("    ")
            row.append(f"{label:<7}", style=muted)
            row.append(_fit(value, width), style=style)

        top = Text("  ")
        add(top, "KIND", kind, accent)
        add(top, "STAGE", self.stage, soft)
        add(top, "CLOCK", clock, text)
        bottom = Text("  ")
        add(bottom, "SERIAL", serial, text)
        eta_value = eta[4:] if eta.upper().startswith("ETA ") else eta
        add(bottom, "ETA", eta_value, muted)
        add(bottom, "STATE", word, self._role(role))
        canvas.append_text(top)
        canvas.append("\n")
        canvas.append_text(bottom)
        return canvas


__all__ = [
    "BuildHero",
    "KINDS",
    "block_rows",
    "clock_text",
    "eta_text",
    "kind_label",
]
