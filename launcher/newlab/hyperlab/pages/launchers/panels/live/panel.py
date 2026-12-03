"""The right block, as dashboard.ps1 lays it out: ENGINE, SERVER, PROFILE, LIVE."""

from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab import catalog, platform
from hyperlab.services import heat_profile
from hyperlab.services.live import LiveReading, rate_text, spark
from hyperlab.services.sensors import CpuInfo, GpuInfo, HeatSnapshot
from hyperlab.tokens import palette

STATE_WIDTH = 9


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
    LivePanel .section {
        height: 1;
        padding-left: $space-2;
        color: $on-surface;
        text-style: bold;
    }
    LivePanel .section-gap {
        height: 1;
    }
    LivePanel .note {
        height: auto;
        color: $on-surface-variant;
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
        self.elapsed = ""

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
    ) -> None:
        self.reading = reading
        self.snapshot = snapshot
        self.history = tuple(history)
        if heat is not None:
            self.heat = heat
        if engine_file is not None:
            self.engine_file = Path(engine_file)
        if logs_dir is not None:
            self.logs_dir = Path(logs_dir)
        self.model = model
        self.elapsed = str(elapsed or "")
        self.refresh_view()

    def state_word(self) -> str:
        snapshot = self.snapshot
        if snapshot is not None and getattr(snapshot, "alive", False):
            word = str(getattr(snapshot, "phase", "") or "")
        elif snapshot is not None:
            word = str(getattr(snapshot, "state", "") or "")
        else:
            word = ""
        if word == "done":
            word = "ready"
        if word in ("", "idle", "starting"):
            word = self.reading.phase if self.reading.phase != "idle" else word
        return word or "no model"

    # --- geometry ------------------------------------------------------
    def geometry(self) -> tuple[int, int]:
        width = self.size.width or 40
        height = self.size.height or 12
        return max(20, width), max(1, height - 1)

    # --- text ----------------------------------------------------------
    def _relative(self, path: Path | None) -> str:
        if path is None:
            return "-"
        try:
            root = Path(self.engine_file).parents[2] if self.engine_file else Path.cwd()
        except Exception:  # noqa: BLE001
            root = Path.cwd()
        try:
            return str(path.relative_to(root))
        except ValueError:
            return str(path)

    def _theme(self) -> str:
        try:
            return str(self.app.theme)
        except Exception:  # noqa: BLE001 - a detached panel still paints
            return palette.DEFAULT_THEME

    def _profile_lines(self, room: int) -> list[Text]:
        model = self.model
        if not model:
            return [Text("  no model selected", style="dim")]
        path = heat_profile.profile_path(model)
        info = heat_profile.binding(path, self._gguf_bytes(model)) if path else None
        lines: list[Text] = [
            Text("  " + part)
            for part in _wrap(profile_rel_text(model), max(1, room - 2))
        ]
        if info is None or not info.exists:
            lines.extend(
                _note_lines(
                    "not created yet; written after a run", room, "dim"
                )
            )
        else:
            stamp = datetime.fromtimestamp(info.mtime).strftime("%d %b %H:%M")
            bits = (
                f"exists   {_size(info.length)}   {stamp}   "
                f"{heat_profile.age_text(max(0.0, _age(info.mtime)))}"
            )
            lines.extend(_note_lines(bits, room, "dim"))
            if info.different_model:
                lines.extend(
                    _note_lines(
                        "profile is for another build of this model",
                        room,
                        palette.colour(self._theme(), "warn"),
                    )
                )
        label = "last run  "
        parts = _wrap(label + self._last_run_text(model), max(1, room - 2))
        for index, part in enumerate(parts):
            line = Text("  ")
            if index == 0 and part.startswith(label):
                line.append(label, style="dim")
                line.append(part[len(label):])
            else:
                line.append(part)
            lines.append(line)
        return lines

    def _last_run_text(self, model: dict) -> str:
        """The newest profile line in this model's own engine log (legacy)."""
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
            if not path.is_file():
                continue
            text = catalog.tail_text(path, max_lines=200)
            for line in reversed(text.splitlines()):
                if line.strip() and "profile" in line.lower():
                    return line.strip()
        return "no profile line yet"

    @staticmethod
    def _gguf_bytes(model: dict) -> int | None:
        try:
            return Path(str(model.get("gguf") or "")).stat().st_size
        except OSError:
            return None

    def _engine_lines(self, room: int) -> list[Text]:
        engine = self.engine_file or catalog.paths().engine_file
        if not engine.is_file():
            return [Text("  not built", style=palette.colour(self._theme(), "disabled"))]
        stat = engine.stat()
        built = datetime.fromtimestamp(stat.st_mtime).strftime("%d %b %H:%M")
        lines = [
            Text("  " + part)
            for part in _wrap(self._relative(engine), max(1, room - 2))
        ]
        lines.append(
            Text(
                f"  {stat.st_size / (1024 * 1024):.1f} MB   built {built}",
                style="dim",
            )
        )
        return lines

    def _server_lines(self, room: int) -> list[Text]:
        snapshot = self.snapshot
        alive = bool(getattr(snapshot, "alive", False))
        if not alive:
            return [Text("  no model loaded", style="dim")]
        name = str(getattr(snapshot, "model", "") or "")
        port = getattr(snapshot, "port", "") or ""
        head = self.state_word() + ("   " + name if name else "")
        lines = [Text("  " + part) for part in _wrap(head, max(1, room - 2))]
        lines.append(Text(f"  http://127.0.0.1:{port}/v1", style="dim"))
        if self.elapsed:
            # The run's own clock, from the service; never a guessed time.
            lines.append(Text(f"  started {self.elapsed} ago", style="dim"))
        return lines

    def _live_lines(self, room: int) -> list[Text]:
        reading = self.reading
        gpu = self.heat.gpu
        cpu = self.heat.cpu
        if not any(
            (
                reading.phase != "idle",
                gpu.busy is not None,
                gpu.vram_percent is not None,
                cpu.percent is not None,
            )
        ):
            return []
        lines: list[Text] = []
        value = reading.value("decode")
        tok = "n/a" if value is None else rate_text(float(value))
        spark_text = ""
        if len(self.history) >= 2:
            spark_text = "  " + spark(self.history, max(8, room - 18))
        lines.append(Text("  tok/s " + tok + spark_text))
        lines.append(_bar_line("  GPU  ", gpu.busy, room))
        lines.append(_bar_line("  VRAM ", gpu.vram_percent, room))
        lines.append(_bar_line("  CPU  ", cpu.percent, room))
        lines.append(_bar_line("  RAM  ", cpu.ram_percent, room))
        return lines

    def build_text(self, width: int | None = None) -> Text:
        room = max(20, width or (self.size.width or 40))
        blocks = {
            "ENGINE": self._engine_lines(room),
            "SERVER": self._server_lines(room),
            "PROFILE": self._profile_lines(room),
        }
        live = self._live_lines(room)
        if live:
            blocks["LIVE"] = live
        text = Text()
        for index, (title, lines) in enumerate(blocks.items()):
            if index:
                text.append("\n")
            text.append("  " + title + "\n", style="bold")
            text.append("\n")
            for line in lines:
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
        body.update(self.build_text())

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.refresh_view()


def _bar_line(label: str, percent: float | None, room: int) -> Text:
    if percent is None:
        return Text(label + "-", style="dim")
    cells = max(6, min(20, room - len(label) - 8))
    filled = max(0, min(cells, round(percent / 100 * cells)))
    bar = "\u2588" * filled + "\u2591" * (cells - filled)
    return Text(f"{label}{bar} {percent:>4.0f}%")


def _wrap(text: str, width: int) -> list[str]:
    """Wrap one fact at a cell width; never returns an empty list."""
    return textwrap.wrap(
        str(text),
        width=max(1, int(width)),
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


def _note_lines(text: str, room: int, style: str = "") -> list[Text]:
    """Two-space gutter, then a wrapped note; no row is ever cut."""
    return [
        Text("  " + part, style=style)
        for part in _wrap(text, max(1, room - 2))
    ]


def _size(length: int) -> str:
    if length >= 1024 * 1024:
        return f"{length / (1024 * 1024):.1f} MiB"
    return f"{length / 1024:.1f} KiB"


def _age(mtime: float) -> float:
    import time

    return time.time() - mtime


__all__ = ["LivePanel"]
