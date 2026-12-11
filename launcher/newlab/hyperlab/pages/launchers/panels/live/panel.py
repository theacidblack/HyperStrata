"""The detail block: the selected launcher, then its live speed and heat.

The page's job is the list; this block answers only what a row cannot: the file
behind the selected launcher, its run settings, and - while it runs - its own
speed and the machine's heat.  The old ENGINE, SERVER and PROFILE blocks are
gone: Build owns the engine facts and Server owns the run; repeating them here
made 43% of the page carry another tab's work.

The four sensors stay here for now because Server reads them on its own page
but does not yet show the same compact meter; when it does, delete ``_live_lines``
and the meters move with it.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab import catalog, platform
from hyperlab.services import archs, heat_profile
from hyperlab.services.live import LiveReading, rate_text, spark
from hyperlab.services.sensors import CpuInfo, GpuInfo, HeatSnapshot
from hyperlab.tokens import palette

from ...rows import (
    LauncherRow,
    draft_word,
    file_name,
    pictures_word,
    short_context,
    state_marks,
)

LABEL_WIDTH = 10
TRACK_CELLS = 12
# Below this page width the block folds to one summary line and the list keeps
# the whole height (owner minimum 80x24).
NARROW_COLUMNS = 100


def profile_rel_text(model: dict) -> str:
    """The profile path under the lab, rendered with neutral separators."""
    rel = Path("packs") / heat_profile.pack_key(model) / heat_profile.PROFILE_NAME
    return platform.display_path(rel)


class LivePanel(Vertical):
    DEFAULT_CSS = """
    LivePanel {
        height: 1fr;
        min-height: 0;
        width: 1fr;
        overflow: hidden;
    }
    LivePanel #live-body {
        height: 1fr;
        min-height: 0;
        width: 1fr;
        overflow: hidden;
    }
    """

    def __init__(self) -> None:
        super().__init__(classes="live-panel")
        self.reading = LiveReading()
        self.snapshot = None
        self.history: tuple[float, ...] = ()
        self.heat = HeatSnapshot(0.0, GpuInfo(), CpuInfo())
        self.engine_file: Path | None = None
        self.logs_dir: Path | None = None
        self.model: dict | None = None
        self.row: LauncherRow | None = None
        self.elapsed = ""
        self.compact = False
        # (path, mtime, last profile line): a log is read once, not per tick.
        self._last_run_cache: tuple[str, float, str] | None = None
        #: The page's already-read profile line; None means read it here.
        self._profile_text: str | None = None
        # The last frame: an unchanged tick repaints nothing.
        self._painted: tuple[str, str] | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="live-body")

    # --- data ----------------------------------------------------------
    def set_state(
        self,
        reading: LiveReading,
        snapshot=None,
        history: tuple[float, ...] = (),
        heat: HeatSnapshot | None = None,
        engine_file: Path | None = None,
        model: dict | None = None,
        logs_dir: Path | None = None,
        elapsed: str = "",
        row: LauncherRow | None = None,
        profile_text: str | None = None,
    ) -> None:
        self.reading = reading
        # The page's tick reads the log on a worker and hands the one line in.
        # None means an explicit reload: only then may this panel read a file.
        self._profile_text = profile_text
        self.snapshot = snapshot
        self.history = tuple(history)
        if heat is not None:
            self.heat = heat
        if engine_file is not None:
            self.engine_file = Path(engine_file)
        if logs_dir is not None:
            self.logs_dir = Path(logs_dir)
        self.model = model
        self.row = row
        self.elapsed = str(elapsed or "")
        self.refresh_view()

    def state_word(self) -> str:
        if self.row is None:
            return "no model"
        _glyph, word, _role = state_marks(self.row)
        return word

    # --- geometry ------------------------------------------------------
    def geometry(self) -> tuple[int, int]:
        width = self.size.width or 40
        height = self.size.height or 12
        return max(20, width), max(1, height - 1)

    # --- text ----------------------------------------------------------
    def _theme(self) -> str:
        try:
            return str(self.app.theme)
        except Exception:  # noqa: BLE001 - a detached panel still paints
            return palette.DEFAULT_THEME

    def _role(self, name: str) -> str:
        return palette.colour(self._theme(), name)

    def _line(self, label: str, value: str, room: int | None = None) -> Text:
        if room is not None:
            value = _fit_end(value, max(1, room - 2 - LABEL_WIDTH))
        text = Text("  " + label.ljust(LABEL_WIDTH), style=self._role("muted"))
        text.append(value, style=self._role("text"))
        return text

    def _state_line(self, row: LauncherRow, room: int) -> Text:
        glyph, word, role = state_marks(row)
        line = Text("  ")
        line.append(f"{glyph} {word}", style=self._role(role))
        port = str(row.model.get("port") or "").strip()
        if port:
            line.append(f"   :{port}", style=self._role("muted"))
        if self.elapsed:
            line.append(f"   started {self.elapsed} ago", style=self._role("muted"))
        line.truncate(room, overflow="ellipsis")
        return line

    def _facts(self, model: dict, room: int) -> list[Text]:
        lines: list[Text] = []
        engine = _engine_word(model)
        if engine:
            lines.append(self._line("engine", engine, room))
        name = file_name(model)
        if name:
            lines.append(self._line("file", name, room))
        ctx = str(model.get("ctx") or "").strip()
        if ctx:
            lines.append(self._line("ctx", short_context(ctx), room))
        kv = str(model.get("kv") or "").strip()
        if kv:
            lines.append(self._line("kv", kv, room))
        lines.append(self._line("pictures", pictures_word(model), room))
        lines.append(
            self._line("drafter", draft_word(model).removeprefix("drafter "), room)
        )
        preset = str(model.get("preset") or "").strip()
        if preset:
            lines.append(self._line("preset", preset, room))
        batch = str(model.get("batch") or "").strip()
        if batch:
            lines.append(self._line("batch", batch, room))
        return lines

    def _last_run_lines(self, model: dict, room: int) -> list[Text]:
        """The newest profile line in this model's own engine log (legacy)."""
        text = self._last_run_text(model)
        wrapped = _wrap(text, max(1, room - 2 - LABEL_WIDTH))
        lines: list[Text] = []
        for index, part in enumerate(wrapped):
            if index == 0:
                lines.append(self._line("last run", part))
            else:
                lines.append(Text("  " + " " * LABEL_WIDTH + part, style=self._role("text")))
        return lines

    def _last_run_text(self, model: dict) -> str:
        if self._profile_text is not None:
            # The tick's worker already read the log; paint its cache.
            return self._profile_text or "no profile line yet"
        folder = self.logs_dir
        if folder is None:
            try:
                folder = Path(catalog.paths().logs_dir)
            except Exception:  # noqa: BLE001 - no lab folder in a bare test
                return "no run log yet"
        ident = str(model.get("id") or "")
        if not ident:
            return "no run log yet"
        for name in (f"{ident}.engine.log", f"{ident}.log"):
            path = folder / name
            try:
                stamp = float(path.stat().st_mtime)
            except OSError:
                continue
            key = (str(path), stamp)
            if self._last_run_cache is not None and self._last_run_cache[:2] == key:
                return self._last_run_cache[2]
            text = catalog.tail_text(path, max_lines=200)
            found = "no profile line yet"
            for line in reversed(text.splitlines()):
                if line.strip() and "profile" in line.lower():
                    found = line.strip()
                    break
            self._last_run_cache = (*key, found)
            return found
        return "no profile line yet"

    def _alive(self) -> bool:
        try:
            return bool(getattr(self.snapshot, "alive", False))
        except Exception:  # noqa: BLE001 - a fake snapshot has no process
            return False

    def _live_lines(self, room: int) -> list[Text]:
        reading = self.reading
        gpu = self.heat.gpu
        cpu = self.heat.cpu
        has_value = any(
            (
                reading.phase != "idle",
                gpu.busy is not None,
                gpu.vram_percent is not None,
                cpu.percent is not None,
            )
        )
        if not has_value:
            if not self._alive():
                return []
            # A running model with a dead sensor still owes the reader one
            # honest line.  It never spins, waits or invents a zero.
            return [
                Text(
                    "  live    no sensor reading from this PC",
                    style=self._role("muted"),
                )
            ]
        lines: list[Text] = []
        value = reading.value("decode")
        tok = "n/a" if value is None else rate_text(float(value))
        spark_text = ""
        if len(self.history) >= 2:
            spark_text = "  " + spark(self.history, max(8, room - 18))
        lines.append(Text("  tok/s " + tok + spark_text, style=self._role("text")))
        lines.append(_bar_line("GPU", gpu.busy, self._role("text"), self._role("dim")))
        lines.append(
            _bar_line("VRAM", gpu.vram_percent, self._role("text"), self._role("dim"))
        )
        lines.append(_bar_line("CPU", cpu.percent, self._role("text"), self._role("dim")))
        lines.append(
            _bar_line("RAM", cpu.ram_percent, self._role("text"), self._role("dim"))
        )
        return lines

    def _summary(self, room: int) -> Text:
        """One line for 80x24: who is selected, its state and two run facts."""
        row = self.row
        line = Text("  ")
        if row is None:
            line.append("no launcher selected", style=self._role("muted"))
            line.truncate(room, overflow="ellipsis")
            return line
        glyph, word, role = state_marks(row)
        line.append(row.title, style=self._role("text"))
        line.append(f"   {glyph} {word}", style=self._role(role))
        model = row.model or {}
        ctx = str(model.get("ctx") or "").strip()
        if ctx:
            line.append(f"   ctx {short_context(ctx)}", style=self._role("muted"))
        kv = str(model.get("kv") or "").strip()
        if kv:
            line.append(f"   kv {kv}", style=self._role("muted"))
        line.truncate(room, overflow="ellipsis")
        return line

    def build_text(self, width: int | None = None) -> Text:
        room = max(20, width or (self.size.width or 40))
        if self.compact:
            return self._summary(room)
        row = self.row
        if row is None:
            return Text("  no launcher selected", style=self._role("muted"))

        text = Text()
        text.append("  " + _fit_end(row.title, max(8, room - 2)) + "\n", style=f"bold {self._role('text')}")
        text.append_text(self._state_line(row, room))
        text.append("\n")
        for line in self._facts(row.model or {}, room):
            text.append_text(line)
            text.append("\n")
        for line in self._last_run_lines(row.model or {}, room):
            text.append_text(line)
            text.append("\n")
        live = self._live_lines(room)
        if live:
            text.append("\n")
            for line in live:
                text.append_text(line)
                text.append("\n")
        return text

    def build_lines(self, width: int | None = None, body: int | None = None) -> list[str]:
        text = self.build_text(width)
        lines = text.plain.splitlines()
        if body is not None:
            lines = lines[: max(1, body)]
        return lines

    def refresh_view(self) -> None:
        if not self.is_mounted:
            return
        try:
            body = self.query_one("#live-body", Static)
        except Exception:  # noqa: BLE001 - not composed yet
            return
        text = self.build_text()
        key = (self._theme(), text.plain)
        if key == self._painted:
            return
        self._painted = key
        body.update(text)

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.refresh_view()


def _engine_word(model: dict) -> str:
    """The engine this launcher belongs to, as the family table names it."""
    family = str(model.get("family") or "").strip()
    arch = str(model.get("arch") or "").strip()
    found = archs.arch_row(family) or archs.arch_row(arch)
    if found is not None:
        return found.name
    return family or arch


def _bar_line(label: str, percent: float | None, body: str, track: str) -> Text:
    """One fixed track, one fixed number field, so the four meters line up."""
    prefix = "  " + label.ljust(4) + " "
    if percent is None:
        return Text(prefix + "\u2591" * TRACK_CELLS + "   --", style=track)
    value = max(0.0, min(100.0, float(percent)))
    filled = max(0, min(TRACK_CELLS, round(value / 100 * TRACK_CELLS)))
    bar = "\u2588" * filled + "\u2591" * (TRACK_CELLS - filled)
    return Text(prefix + bar + f" {value:3.0f}%", style=body)


def _fit_end(text: str, width: int) -> str:
    """Tail ellipsis, backed up to a word boundary that sits within 6 cells."""
    text = str(text)
    if len(text) <= width:
        return text
    if width <= 1:
        return "\u2026"[: max(0, width)]
    cut = text[: width - 1]
    boundary = max(cut.rfind(" "), cut.rfind("-"), cut.rfind("_"))
    if boundary > 0 and boundary >= len(cut) - 6:
        cut = cut[:boundary]
    return cut + "\u2026"


def _wrap(text: str, width: int) -> list[str]:
    """Wrap one fact at a cell width; never returns an empty list."""
    return textwrap.wrap(
        str(text),
        width=max(1, int(width)),
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


__all__ = ["LivePanel", "profile_rel_text"]
