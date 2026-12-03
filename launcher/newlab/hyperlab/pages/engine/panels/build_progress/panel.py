"""The build in progress: the stage, how long it has run and a bar.

The bar counts the stages the build actually reports (configure, build,
pictures).  It never claims a file count the build tool did not print:
when the tool prints its own ``[12/28]`` line, that fraction moves the bar and
the count is shown beside it.  Any other line only changes the caption, so a
long compile shows movement without inventing a fraction.  Nothing is painted
per line; the one-second clock paints.  Nothing here is measured on a timer
that can lie; the clock is the build's own start time.
"""

from __future__ import annotations

import re
import time

from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import KvRow, Section

BAR_WIDTH = 28

# stage name -> the fraction of the bar reached when that stage is entered.
STAGES: tuple[tuple[str, float], ...] = (
    ("configure engine", 0.05),
    ("build engine", 0.20),
    ("configure pictures", 0.70),
    ("build pictures", 0.79),
)

_STAGE = re.compile(r"^\[stage\]\s+([a-z ]+?)\s*(?:\(|$)", re.IGNORECASE)
_NINJA = re.compile(r"\[(\d+)/(\d+)\]")


def _clock(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60:02d}:{whole % 60:02d}"


class BuildProgress(Section):
    """Stage, elapsed clock and bar for one build."""

    DEFAULT_CSS = """
    BuildProgress .bar .value {
        color: $on-surface;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("Build progress", **kwargs)
        self.stage = "ready"
        self.fraction = 0.0
        self.detail = ""
        self.started_at: float | None = None
        self.finished = False
        self.failed = False
        self.cancelled = False
        self._timer = None

    def compose(self) -> ComposeResult:
        yield from super().compose()
        yield KvRow("state", "", value_id="build-progress-state")
        yield KvRow("progress", "", value_id="build-progress-bar", classes="bar")
        yield Static("", id="build-progress-detail", classes="caption")

    # --- values ---------------------------------------------------------
    def elapsed(self, now: float | None = None) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, (now if now is not None else time.monotonic()) - self.started_at)

    def bar_text(self) -> str:
        """A bar and a word, never a percent the build did not report.

        The bar is a stage picture.  The word beside it is the tool's own file
        count when it printed one, else the stage name.  A percentage made from
        stage weights would be a number nobody measured.
        """
        filled = int(round(max(0.0, min(1.0, self.fraction)) * BAR_WIDTH))
        if self.finished:
            if self.cancelled:
                label = "cancelled"
            else:
                label = "stopped" if self.failed else "done"
        elif self.detail.endswith(" files"):
            label = self.detail
        else:
            label = self.stage
        return "[" + "#" * filled + "-" * (BAR_WIDTH - filled) + f"] {label}"

    def state_text(self) -> str:
        """One row that says what the build is doing right now, and for how long."""
        if self.started_at is None:
            return self.stage
        clock = _clock(self.elapsed())
        if self.finished:
            if self.cancelled:
                word = "cancelled"
            elif self.failed:
                word = "failed"
            else:
                word = "done"
        elif self.stage in ("ready", "starting"):
            word = "starting"
        else:
            word = f"building {self.stage}"
        return f"{word} · {clock}"

    # --- state ----------------------------------------------------------
    def begin(self, now: float | None = None) -> None:
        self.stage = "starting"
        self.fraction = 0.0
        self.detail = ""
        self.finished = False
        self.failed = False
        self.cancelled = False
        self.started_at = now if now is not None else time.monotonic()
        self._paint()
        self._start_timer()

    def feed(self, line: str) -> None:
        """Note a build line.  The one-second timer paints, never the line.

        A stage line moves the bar.  A ``[n/m]`` line moves it too, because the
        tool reported it.  Any other line only records what the tool last said,
        so a long compile shows movement and never a made-up fraction.
        """
        text = str(line).strip()
        if not text:
            return
        match = _STAGE.match(text)
        if match:
            name = " ".join(match.group(1).lower().split())
            for stage, fraction in STAGES:
                if name.startswith(stage):
                    self.stage = name
                    self.fraction = max(self.fraction, fraction)
                    self.detail = ""
                    return
            return
        match = _NINJA.search(text)
        if match and "build" in self.stage:
            done, total = int(match.group(1)), int(match.group(2))
            if total > 0:
                low = STAGES[1][1]
                high = STAGES[2][1]
                self.fraction = max(self.fraction, low + (high - low) * done / total)
                self.detail = f"{done} of {total} files"
                return
        self.detail = text[:100]

    def finish(self, ok: bool = True, detail: str = "", *, cancelled: bool = False) -> None:
        self.finished = True
        self.failed = not ok and not cancelled
        self.cancelled = cancelled
        if cancelled:
            self.stage = "cancelled"
        else:
            self.stage = "finished" if ok else "stopped"
        if ok:
            self.fraction = 1.0
        # A failed build keeps the reason on the panel; the user is looking
        # at this screen, not at the page behind it.
        self.detail = detail if not ok else ""
        self._stop_timer()
        self._paint()

    def tick(self, now: float | None = None) -> None:
        self._paint(now)

    # --- paint ----------------------------------------------------------
    def _start_timer(self) -> None:
        self._stop_timer()
        try:
            if not self.is_mounted:
                return
            self._timer = self.set_interval(1.0, self.tick)
        except Exception:  # noqa: BLE001 - not mounted yet
            self._timer = None

    def _stop_timer(self) -> None:
        timer = self._timer
        self._timer = None
        if timer is not None:
            try:
                timer.stop()
            except Exception:  # noqa: BLE001 - already stopped
                pass

    def _paint(self, now: float | None = None) -> None:
        try:
            self.query_one("#build-progress-state", Static).update(self.state_text())
            self.query_one("#build-progress-bar", Static).update(Text(self.bar_text()))
            self.query_one("#build-progress-detail", Static).update(self.detail)
        except Exception:  # noqa: BLE001 - first frame before mount
            pass


__all__ = ["BuildProgress", "BAR_WIDTH", "STAGES"]
