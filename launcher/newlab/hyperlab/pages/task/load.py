"""Load and unload views: a quiet intro screen fed by the engine's own lines.

Each view is a full-screen intro in the same visual language as the boot card:
one product mark, one line for what is happening, one honest indicator, the
elapsed time and a short log of the stages the service really reported.

The percentage comes only from an engine line.  With no percentage the
indicator is a travelling fill and the line names the current stage; no number
is invented and no clock pretends to be progress.  An unload mirrors the shape
until the port is free.

The screens read the run feed and the service snapshot on a worker, and a slow
timer applies the result.  A separate 12 fps timer moves only the small
indicator, so the page never reloads per frame and a slow disk never stalls a
keystroke.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.timer import Timer
from textual.widgets import Static

from hyperlab.pages.base import LabPage
from hyperlab.services.server import LINE_STALL_SECONDS, START_POLICY
from . import intro
from .load_stages import (
    LOAD_PERCENT_RE,
    StageMark,
    load_tracker,
    marks_from_lines,
    unload_tracker,
)
from .model import TaskModel

# How often the data behind the view is refreshed.  The intro animation runs on
# its own, faster timer; this one only reads the service.
LOAD_TICK_SECONDS = intro.DATA_SECONDS
# A start that has not answered by then is reported as a failure, with the log
# named.  The server keeps trying; the view never waits for ever.  The number is
# the service's one policy, not a second one owned here (V-SRV-26).
LOAD_GIVE_UP_SECONDS = START_POLICY.ready_timeout_s

_PHASE_WEIGHTS = "reading the weights into VRAM and RAM"
_PHASE_WARM = "warming the experts in RAM"
_PHASE_SERVER = "server initialisation: opening the API port and waiting for health"
_PHASE_TOKENIZER = "building the tokenizer pack and the chat template"

# Kept from the first port: the mini log shows stages, never raw engine spam.
LOAD_LINE_ROWS = 6

# The one indeterminate frame helper the older callers use.  The intro paints a
# travelling bar instead; this stays so a caller never breaks.
BUSY_FRAMES: tuple[str, ...] = ("[.  ]", "[ . ]", "[  .]", "[ . ]")


def busy_frame(tick: int) -> str:
    """One indeterminate frame; a pure function of the tick, never a clock."""
    return BUSY_FRAMES[int(tick) % len(BUSY_FRAMES)]


@dataclass(frozen=True)
class LoadState:
    title: str
    family: str
    arch: str
    context: int
    phase: str
    detail: str
    percent: int | None
    progress: str
    busy: str = ""
    engine_lines: tuple[str, ...] = ()
    ok: bool = False
    failed: bool = False
    note: str = ""
    last_line: str = ""
    elapsed: str = ""
    line_age: float | None = None
    warning: str = ""
    stages: tuple[StageMark, ...] = ()
    port: int = 0

    @property
    def word(self) -> str:
        if self.failed:
            return "failed"
        if self.ok:
            return "ready"
        if self.phase in ("server", "initialising"):
            return "initialising"
        return "loading"

    @property
    def headline(self) -> str:
        """The one big line: the state word and the model name."""
        return f"{self.word.capitalize()}  {self.title}"

    @property
    def current_stage(self) -> StageMark | None:
        for mark in reversed(self.stages):
            if mark.current:
                return mark
        return self.stages[-1] if self.stages else None

    @property
    def line_age_text(self) -> str:
        if self.line_age is None:
            return ""
        return f"last engine line {int(self.line_age)} s ago"

    @property
    def stalled(self) -> bool:
        return self.warning == "stalled"


@dataclass(frozen=True)
class UnloadState:
    title: str
    port: int
    free: bool
    elapsed: float
    word: str
    detail: str
    stages: tuple[StageMark, ...] = ()

    @property
    def headline(self) -> str:
        return f"{self.word.capitalize()}  {self.title}"

    @property
    def elapsed_text(self) -> str:
        seconds = max(0, int(self.elapsed))
        minutes, secs = divmod(seconds, 60)
        return f"{minutes}:{secs:02d}"


BAR_WIDTH = 24


def progress_bar(percent: int, width: int = BAR_WIDTH) -> str:
    """A plain bar for the engine's own percentage; never a made-up one."""
    value = max(0, min(100, int(percent)))
    filled = round(width * value / 100)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def engine_percent(lines: Iterable[str]) -> tuple[int, str] | None:
    """The newest engine percentage and its pass, or ``None``."""
    newest: tuple[int, str] | None = None
    for line in lines:
        match = LOAD_PERCENT_RE.search(str(line))
        if not match:
            continue
        value = int(match.group(1))
        if 0 <= value <= 100:
            newest = (value, (match.group(2) or "").lower())
    return newest


def _newest_stage(lines: Iterable[str]) -> tuple[str, str]:
    """The newest stage marker, read from the run's own lines.

    A first start writes ``tokenizer:`` notes before the engine exists, so the
    view can name that stage instead of waiting with a blank one.
    """
    for line in reversed(list(lines)):
        text = str(line).lower()
        if "tokenizer:" in text:
            return "tokenizer", _PHASE_TOKENIZER
        if "server:" in text:
            return "server", _PHASE_SERVER
        if "warming" in text:
            return "warm", _PHASE_WARM
        if "loaded in" in text:
            return "server", _PHASE_SERVER
        if "ready:" in text:
            return "ready", "the server is up"
    # No stage line: the state word only.  A stage name is never invented here,
    # so the run bar and this view agree on one word.
    return "loading", "waiting for the engine to report"


def load_state(
    model: TaskModel | None = None,
    spec: dict[str, Any] | None = None,
    lines: Iterable[str] | None = None,
    elapsed: str = "",
    tick: int = 0,
    line_age: float | None = None,
    stages: tuple[StageMark, ...] | None = None,
    port: int = 0,
) -> LoadState:
    spec = spec or (model.load if model is not None else None) or {}
    body = list(lines if lines is not None else (model.lines if model is not None else []))
    found = engine_percent(body)
    if found is not None:
        percent, kind = found
        if kind == "warm":
            phase, detail = "warm", _PHASE_WARM
        elif kind in ("weights", "load"):
            phase, detail = "weights", _PHASE_WEIGHTS
        else:
            phase = kind or "weights"
            detail = _PHASE_WEIGHTS
        progress = f"{progress_bar(percent)} {percent}%"
        busy = ""
    else:
        percent = None
        phase, detail = _newest_stage(body)
        progress = f"stage: {phase}" if phase != "loading" else ""
        busy = busy_frame(tick)
    ok = bool(model is not None and model.done and model.ok)
    failed = bool(model is not None and model.done and not model.ok)
    if ok:
        progress = "ready"
        detail = "the server is up"
        busy = ""
    if failed:
        progress = "stopped"
        detail = model.note or "the start failed"
        busy = ""
    warning = (
        "stalled"
        if line_age is not None
        and line_age >= LINE_STALL_SECONDS
        and not ok
        and not failed
        else ""
    )
    engine_lines = tuple(
        line.strip() for line in body[-LOAD_LINE_ROWS:] if str(line).strip()
    )
    if stages is None:
        stages = marks_from_lines(body)
    return LoadState(
        title=str(spec.get("title") or "the model"),
        family=str(spec.get("family") or ""),
        arch=str(spec.get("arch") or ""),
        context=int(spec.get("context") or 0),
        phase=phase,
        detail=detail,
        percent=percent,
        progress=progress,
        busy=busy,
        engine_lines=engine_lines,
        ok=ok,
        failed=failed,
        note=str(spec.get("note") or ""),
        last_line=(model.last_line() if model is not None else ""),
        elapsed=str(elapsed or ""),
        line_age=line_age,
        warning=warning,
        stages=stages,
        port=int(port or 0),
    )


def unload_state(
    title: str,
    port: int,
    free: bool,
    elapsed: float,
    stages: tuple[StageMark, ...] | None = None,
) -> UnloadState:
    if stages is None:
        steps: dict[str, int] = {"engine": 0}
        now = 1.0
        if free:
            steps["port"] = int(elapsed)
            now = float(elapsed)
        ordered = tuple(
            StageMark(key=key, label=label, at=float(min(steps[key], now)))
            for key, label in (
                ("engine", "stopping the engine"),
                ("port", "port closed"),
            )
            if key in steps
        )
        stages = ordered
    if free:
        return UnloadState(
            title,
            port,
            True,
            elapsed,
            "unloaded",
            "the model is offloaded; the card and the port are free",
            stages,
        )
    return UnloadState(
        title,
        port,
        False,
        elapsed,
        "unloading",
        f"offloading the model; waiting for port {port} to be free",
        stages,
    )


def launch_spec(model: dict[str, Any] | None, title: str = "") -> dict[str, Any]:
    """The four facts the load view names, from the launcher's own row."""
    model = model or {}
    name = title or str(model.get("title") or model.get("name") or "the model")
    try:
        context = int(float(str(model.get("ctx") or 0) or 0))
    except (TypeError, ValueError):
        context = 0
    return {
        "title": name,
        "family": str(model.get("family") or ""),
        "arch": str(model.get("arch") or ""),
        "context": context,
    }


# --------------------------------------------------------------------------
# The shared intro screen: timers, size rules and the one way out
# --------------------------------------------------------------------------
class IntroScreen(LabPage):
    """One full-screen intro; a subclass supplies the panel and the data."""

    PAGE_NAME = "Loading"
    FOOTER_ID = "intro-footer"
    SMALL_ID = "intro-too-small"
    READ_GROUP = "intro-read"

    # The shell wraps this page in a screen that swallows the tab digits before
    # any binding is consulted, so the digits are read here: a digit closes the
    # view (the work keeps running) and opens that tab.
    _LEAVE_KEYS = {
        "tab": "action_next_tab",
        "shift+tab": "action_previous_tab",
        "left": "action_previous_tab",
        "right": "action_next_tab",
    }

    DEFAULT_CSS = """
    IntroScreen {
        width: 1fr;
        height: 1fr;
    }
    IntroScreen .-footer {
        height: 1;
        color: $on-surface-variant;
    }
    IntroScreen .-too-small {
        height: auto;
        color: $on-surface-variant;
    }
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._clock = clock
        self.started = clock()
        self.closed = False
        self.last_message = ""
        self.frame = 0
        self._anim_timer: Timer | None = None
        self._data_timer: Timer | None = None
        self._hold_timer: Timer | None = None
        self._reading = False
        self._ready_pending = ""
        self.panel: Any = None

    # --- the frame -----------------------------------------------------
    def footer_text(self) -> str:
        return "esc leave   tab / 1-9 other tabs"

    def compose(self) -> ComposeResult:
        yield self.panel
        yield Static(self.footer_text(), id=self.FOOTER_ID, classes="-footer")
        yield Static(
            "This view needs at least 80x24.",
            id=self.SMALL_ID,
            classes="-too-small",
        )

    def _window(self) -> tuple[int, int]:
        try:
            return int(self.app.size.width), int(self.app.size.height)
        except Exception:  # noqa: BLE001 - no screen yet
            return 80, 24

    def _apply_size(self) -> None:
        """The same 80x24 rule as the shell, applied to this pushed view."""
        from hyperlab.tokens import breakpoints

        width, height = self._window()
        small = not breakpoints.is_supported(width, height)
        for selector in (f"#{self.FOOTER_ID}", f"#{self.SMALL_ID}"):
            try:
                self.query_one(selector).display = (
                    small if selector.endswith(self.SMALL_ID) else not small
                )
            except Exception:  # noqa: BLE001 - not composed yet
                pass
        self.panel.display = not small

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self._apply_size()
        self.reload()

    # --- the clock -----------------------------------------------------
    def elapsed_seconds(self) -> float:
        return max(0.0, float(self._clock() - self.started))

    def elapsed_text(self) -> str:
        seconds = max(0, int(self.elapsed_seconds()))
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    def role(self, name: str) -> str:
        from hyperlab.tokens import palette

        try:
            return palette.colour(str(self.app.theme), name)
        except Exception:  # noqa: BLE001 - no theme before mount
            return palette.colour(palette.DEFAULT_THEME, name)

    # --- painting ------------------------------------------------------
    @property
    def state(self) -> Any:  # noqa: ANN401 - LoadState or UnloadState
        raise NotImplementedError

    def _render_state(self) -> Any:  # noqa: ANN401 - LoadState or UnloadState
        """The state used for a paint; it never probes or reads by itself."""
        return self.state

    def reload(self) -> None:
        """Repaint from the data already in hand; no disk and no socket."""
        self._apply_size()
        try:
            self.panel.set_state(self._render_state())
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        try:
            self.query_one(f"#{self.FOOTER_ID}", Static).update(self.footer_text())
        except Exception:  # noqa: BLE001 - not composed yet
            pass

    # --- the wait ------------------------------------------------------
    def _collect(self) -> Any:  # noqa: ANN401 - subclass payload
        raise NotImplementedError

    def _apply(self, payload: Any) -> None:
        raise NotImplementedError

    def _after_data(self, payload: Any) -> None:
        return

    def _tick(self) -> None:
        """One synchronous refresh, used for the first frame and by tests."""
        if self.closed:
            return
        self.frame += 1
        try:
            payload = self._collect()
        except Exception:  # noqa: BLE001 - one bad read is not a crash
            return
        self._apply(payload)
        self.reload()
        self._after_data(payload)

    def _timer_tick(self) -> None:
        """The slow timer: read on a worker, apply back on the key loop."""
        if self.closed:
            self._stop_timers()
            return
        if self._reading:
            return
        self._reading = True
        try:
            self.run_worker(
                self._read_worker,
                thread=True,
                name=f"{self.READ_GROUP}-read",
                group=self.READ_GROUP,
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no worker before mount
            self._reading = False

    def _read_worker(self) -> None:
        try:
            payload = self._collect()
        except Exception:  # noqa: BLE001 - a missing file is not a crash
            payload = None
        try:
            self.app.call_from_thread(self._deliver_read, payload)
        except Exception:  # noqa: BLE001 - the view may be gone
            pass

    def _deliver_read(self, payload: Any) -> None:
        self._reading = False
        if self.closed or payload is None:
            return
        self._apply(payload)
        self.reload()
        self._after_data(payload)

    def _animate(self) -> None:
        """The fast timer: move only the small indicator, never reload data."""
        if self.closed:
            return
        self.frame += 1
        try:
            self.panel.animate(self.frame)
        except Exception:  # noqa: BLE001 - a frame before mount is not an error
            pass

    def on_mount(self) -> None:
        self._tick()
        if self.closed:
            return
        self._anim_timer = self.set_interval(
            intro.ANIM_SECONDS, self._animate, name=f"{self.READ_GROUP}-anim"
        )
        self._data_timer = self.set_interval(
            intro.DATA_SECONDS, self._timer_tick, name=f"{self.READ_GROUP}-data"
        )

    def on_unmount(self) -> None:
        self._stop_timers()
        hold = self._hold_timer
        self._hold_timer = None
        if hold is not None:
            try:
                hold.stop()
            except Exception:  # noqa: BLE001 - already fired
                pass

    def _stop_timers(self) -> None:
        self._reading = False
        for name in ("_anim_timer", "_data_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                try:
                    timer.stop()
                except Exception:  # noqa: BLE001 - a dead timer is fine
                    pass
                setattr(self, name, None)

    # --- keys ----------------------------------------------------------
    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """Esc and Backspace leave; tab, arrows and a digit leave and act."""
        key = str(event.key)
        if key in ("escape", "backspace"):
            event.stop()
            event.prevent_default()
            self.back()
            return
        if key in self._LEAVE_KEYS:
            event.stop()
            event.prevent_default()
            self._leave_to(self._LEAVE_KEYS[key])
            return
        if len(key) == 1 and key.isdigit():
            event.stop()
            if key == "0":
                self.action_show_settings()
            else:
                self.action_show_tab(int(key))

    def _leave_to(self, action: str) -> None:
        """Close the view first, then walk the tab the user asked for."""
        self.back()
        move = getattr(self.app, action, None)
        if callable(move):
            self.call_after_refresh(move)

    def back(self) -> bool:
        """Leave the view; the work keeps running."""
        self._stop_timers()
        sentence = self.last_message or self.leaving_sentence()
        screen = getattr(self, "screen", None)
        if screen is not None and getattr(screen, "page", None) is self:
            dismiss = getattr(screen, "dismiss", None)
            if callable(dismiss):
                try:
                    dismiss(sentence)
                except Exception:  # noqa: BLE001 - already going away
                    pass
                return True
        return False

    def leaving_sentence(self) -> str:
        return "the load keeps running; Logs has the full log"

    def action_back(self) -> None:
        if not self.back():
            self.notify("this view closes with esc")

    def action_show_tab(self, number: int) -> None:
        """A tab digit closes the view and opens that tab."""
        show = getattr(self.app, "action_show_index", None)
        if not callable(show):
            self._refuse_tab(number)
            return
        self.back()
        self.call_after_refresh(show, int(number))

    def action_show_settings(self) -> None:
        show = getattr(self.app, "action_show_settings", None)
        if not callable(show):
            self._refuse_tab(0)
            return
        self.back()
        self.call_after_refresh(show)

    def _refuse_tab(self, number: int) -> None:
        self.last_message = (
            f"this view has no tab {number}; esc leaves it and the tab bar returns"
        )
        show = getattr(self.app, "show_toast", None)
        if callable(show):
            try:
                show(self.last_message, error=True)
                return
            except Exception:  # noqa: BLE001 - the note line is the fallback
                pass
        self.reload()


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
class LoadScreen(IntroScreen):
    """The full load view: one wait, fed by the engine and the server."""

    PAGE_NAME = "Loading"
    FOOTER_ID = "load-footer"
    SMALL_ID = "load-too-small"
    READ_GROUP = "load"
    BINDINGS = [
        Binding("x", "cancel", "Cancel the load", show=False),
    ]
    DEFAULT_CSS = """
    LoadScreen LoadPanel {
        height: 1fr;
    }
    LoadScreen #load-hero {
        width: 1fr;
        height: 1fr;
    }
    LoadScreen #load-log {
        width: 1fr;
        height: auto;
    }
    """

    def __init__(
        self,
        model: TaskModel | None = None,
        spec: dict[str, Any] | None = None,
        service: Any = None,
        feed: Callable[[int], list[str]] | None = None,
        status: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        from .panels.load.panel import LoadPanel

        super().__init__(clock=clock, **kwargs)
        self.model = model
        self.spec = spec or {}
        self.service = service
        self._feed = feed
        self._status = status
        self.dismissed = ""
        self._seen: list[str] = []
        self._last_line_at: float | None = None
        self._probing = False
        self._settled = ""
        self._snapshot_state: Any = None
        self.tracker = load_tracker()
        self.panel = LoadPanel(id="load-panel")
        # The old name stays: app.py, tests and the page read it.
        self.load_panel = self.panel

    # --- construction --------------------------------------------------
    @classmethod
    def for_launch(
        cls,
        service: Any,
        model: dict[str, Any] | None = None,
        title: str = "",
        **kwargs,
    ) -> "LoadScreen":
        """A load view for the running server, ready to be pushed."""
        spec = launch_spec(model, title)
        task = TaskModel.for_server(f"Loading {spec['title']}", spec)
        screen = cls(task, spec, service=service, **kwargs)
        screen.SCREEN_KEY = "load"
        return screen

    def footer_text(self) -> str:
        width, _height = self._window()
        if width < 100:
            return "esc leave (keeps loading)  x cancel  tab / 1-9 tabs"
        return (
            "esc leave (the load keeps running)   x cancel the load   "
            "tab / 1-9 other tabs"
        )

    def leaving_sentence(self) -> str:
        return "the load keeps running; Logs has the full log"

    # --- the service behind the view -----------------------------------
    def _server(self) -> Any:
        if self.service is not None:
            return self.service
        return getattr(self.app, "server", None)

    def _feed_lines(self) -> list[str]:
        if self._feed is not None:
            try:
                return [str(line) for line in self._feed(200)]
            except Exception:  # noqa: BLE001 - a missing log is not a crash
                return []
        server = self._server()
        reader = getattr(server, "feed_lines", None)
        if not callable(reader):
            return []
        try:
            return [str(line) for line in reader(200)]
        except Exception:  # noqa: BLE001 - a missing log is not a crash
            return []

    def _snapshot(self) -> Any:
        if self._status is not None:
            try:
                return self._status()
            except Exception:  # noqa: BLE001 - a status read is never fatal
                return None
        server = self._server()
        reader = getattr(server, "snapshot", None)
        if not callable(reader):
            return None
        try:
            return reader()
        except Exception:  # noqa: BLE001 - a fake service may not answer
            return None

    # --- data ----------------------------------------------------------
    def _collect(self) -> tuple[list[str], Any]:
        return self._feed_lines(), self._snapshot()

    def _apply(self, payload: tuple[list[str], Any]) -> None:
        lines, snapshot = payload
        self._snapshot_state = snapshot
        self._observe(lines)

    def _observe(self, lines: list[str]) -> list[str]:
        """Append only the lines this view has not seen, across a rotation."""
        if not lines:
            return []
        if self._seen and (
            len(lines) < len(self._seen) or lines[: len(self._seen)] != self._seen
        ):
            self._seen = []
            self.tracker.reset()
            if self.model is not None:
                self.model.lines = []
        before = len(self.model.lines) if self.model is not None else 0
        fresh = lines[len(self._seen) :]
        now = self.elapsed_seconds()
        for line in fresh:
            if self.model is not None:
                self.model.add_line(line)
            self.tracker.observe(line, now)
        if self.model is not None and len(self.model.lines) > before:
            self._last_line_at = self._clock()
        self._seen = list(lines)
        return fresh

    @property
    def state(self) -> LoadState:
        age: float | None = None
        if self._last_line_at is not None:
            age = max(0.0, self._clock() - self._last_line_at)
        port = 0
        if self._snapshot_state is not None:
            try:
                port = int(getattr(self._snapshot_state, "port", 0) or 0)
            except (TypeError, ValueError):
                port = 0
        return load_state(
            self.model,
            self.spec,
            elapsed=self.elapsed_text(),
            tick=self.frame,
            line_age=age,
            stages=self.tracker.marks(),
            port=port,
        )

    @property
    def status(self) -> str:
        return self.state.word.upper()

    def _give_up_seconds(self) -> float:
        """The service's one start policy, or the shared default."""
        policy = getattr(self._server(), "start_policy", None)
        if callable(policy):
            try:
                return float(policy().ready_timeout_s)
            except Exception:  # noqa: BLE001 - a fake service keeps the default
                pass
        return float(LOAD_GIVE_UP_SECONDS)

    # --- the end -------------------------------------------------------
    def _after_data(self, payload: Any) -> None:
        if self.closed or self._settled or self._ready_pending:
            return
        snapshot = self._snapshot_state
        word = str(getattr(snapshot, "state", "") or "").lower()
        if word == "ready":
            self._finish_ready(snapshot)
            return
        if word == "failed":
            self._finish_failed(
                str(
                    getattr(snapshot, "detail", "")
                    or "the server stopped before it was ready"
                )
            )
            return
        give_up = self._give_up_seconds()
        if self.elapsed_seconds() >= give_up:
            self._finish_failed(
                "the server did not answer in "
                f"{int(give_up)} s; the full log is in Logs"
            )
            return
        self._ask_health()

    def _finish_ready(self, snapshot: Any) -> None:
        title = str(self.spec.get("title") or "the model")
        port = 0
        if snapshot is not None:
            try:
                port = int(getattr(snapshot, "port", 0) or 0)
            except (TypeError, ValueError):
                port = 0
        self.tracker.mark("ready", self.elapsed_seconds())
        sentence = f"{title} is ready"
        if port:
            sentence += f" on port {port}"
        if self.model is not None:
            self.model.finish(True)
        # Say it before leaving.  The run really is ready; the hold is the one
        # beat that lets the user see the word and the new server state, then
        # the shell lands on the server log by itself.
        self._ready_pending = sentence
        self.reload()
        self._hold_timer = self.set_timer(0.9, lambda: self._close(sentence, ok=True))

    def _finish_failed(self, reason: str) -> None:
        sentence = f"the start failed: {reason}"
        if self.model is not None:
            self.model.fail(reason)
        self._close(sentence, ok=False)

    def fail(self, reason: str) -> None:
        """Called by the page when the service refused the start outright."""
        self._finish_failed(reason)

    def _close(self, sentence: str, ok: bool = True) -> None:
        if self.closed:
            return
        self.closed = True
        self._settled = sentence
        self.last_message = sentence
        self._stop_timers()
        self.reload()
        show = getattr(self.app, "show_toast", None)
        if callable(show):
            try:
                show(sentence, error=not ok)
            except Exception:  # noqa: BLE001 - the sentence is a nicety here
                pass
        screen = getattr(self, "screen", None)
        if screen is None or getattr(screen, "page", None) is not self:
            return
        dismiss = getattr(screen, "dismiss", None)
        if not callable(dismiss):
            return
        try:
            dismiss(sentence)
        except Exception:  # noqa: BLE001 - already going away
            return
        focus = getattr(self.app, "_focus_page", None)
        if callable(focus):
            try:
                self.app.call_after_refresh(focus)
            except Exception:  # noqa: BLE001 - focus is best effort
                pass

    # --- health --------------------------------------------------------
    def _ask_health(self) -> None:
        """Ask the server on a worker; an HTTP call never runs on the key loop."""
        server = self._server()
        check = getattr(server, "check_health", None)
        if not callable(check) or self._probing:
            return
        self._probing = True
        try:
            self.run_worker(
                self._probe,
                thread=True,
                name="load-health",
                group="load-health",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no worker before mount, no health either
            self._probing = False

    def _probe(self) -> None:
        server = self._server()
        try:
            health = server.check_health()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            # A transient socket error is not the end: the service keeps
            # trying, and only its state may end this view (V-SRV-25).
            self._deliver_health("", "loading", f"the health probe did not answer: {exc}")
            return
        state = str(getattr(health, "state", "") or "").lower()
        detail = str(getattr(health, "detail", "") or "")
        # Every answer is delivered, including "loading" and "starting": the view clears `_probing` in
        # `_heard`, so a state that finishes nothing must still release the latch.  Delivering only
        # "ready"/"failed" left `_probing` True after the first probe of a starting server, so health was
        # never asked again and the load screen waited until its 180 s give-up with the engine already up.
        if state == "failed":
            self._deliver_health(detail or "the server did not start", "failed", detail)
        else:
            self._deliver_health("", state, detail)

    def _deliver_health(
        self, sentence: str, word: str = "", detail: str = ""
    ) -> None:
        try:
            self.app.call_from_thread(self._heard, sentence, word, detail)
        except Exception:  # noqa: BLE001 - the view may be gone already
            self._probing = False        # never wedge the health latch on a failed delivery

    def _heard(self, sentence: str, word: str = "", detail: str = "") -> None:
        self._probing = False
        if self.closed or self._settled:
            return
        if word == "ready":
            self._finish_ready(self._snapshot_state)
        elif word == "failed":
            # Only the service's own state ends the view; a probe sentence
            # with no state keeps it loading (V-SRV-25).
            self._finish_failed(sentence or detail or "the start failed")

    # --- cancel --------------------------------------------------------
    def action_cancel(self) -> None:
        if self.closed or self.model is None or self.model.done:
            self.last_message = "there is no running load to cancel"
            self.reload()
            return
        from hyperlab.components import Dialog

        self.app.push_screen(
            Dialog(
                "Cancel this load?",
                "The server stops and the model unloads. The model file stays on disk.",
                confirm="Cancel it",
                cancel="Keep loading",
            ),
            self._cancel_answer,
        )

    def _cancel_answer(self, answer: bool | None) -> None:
        if not answer:
            return
        server = self._server()
        stop = getattr(server, "stop", None)
        sentence = "cancelled the load"
        if callable(stop):
            try:
                result = stop()
                sentence = str(getattr(result, "message", "") or sentence)
            except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
                sentence = f"the stop failed: {exc}"
        if self.model is not None and not self.model.done:
            self.model.cancel()
        self._close(sentence, ok=False)


# --------------------------------------------------------------------------
# Unload
# --------------------------------------------------------------------------
class UnloadScreen(IntroScreen):
    """The full unload view: one state until the port is free."""

    PAGE_NAME = "Unloading"
    FOOTER_ID = "unload-footer"
    SMALL_ID = "unload-too-small"
    READ_GROUP = "unload"
    DEFAULT_CSS = """
    UnloadScreen UnloadPanel {
        height: 1fr;
    }
    UnloadScreen #unload-hero {
        width: 1fr;
        height: 1fr;
    }
    UnloadScreen #unload-log {
        width: 1fr;
        height: auto;
    }
    """

    def __init__(
        self,
        title: str = "the model",
        port: int = 8080,
        probe: Callable[[int], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        service: Any = None,
        feed: Callable[[int], list[str]] | None = None,
        **kwargs,
    ) -> None:
        from .panels.unload.panel import UnloadPanel

        super().__init__(clock=clock, **kwargs)
        self.title_text = title
        self.port = int(port)
        self._probe = probe
        self.service = service
        self._feed = feed
        self.free = False
        self._free_ticks = 0
        self._service_state = ""
        self._seen: list[str] = []
        self.tracker = unload_tracker()
        self.panel = UnloadPanel(id="unload-panel")
        self.unload_panel = self.panel

    def footer_text(self) -> str:
        width, _height = self._window()
        if width < 100:
            return "esc leave (keeps unloading)  tab / 1-9 tabs"
        return (
            "esc leave (the unload keeps running)   tab / 1-9 other tabs"
        )

    def leaving_sentence(self) -> str:
        return "the unload keeps running; Logs has the full log"

    # --- the service behind the view -----------------------------------
    def _server(self) -> Any:
        if self.service is not None:
            return self.service
        return getattr(self.app, "server", None)

    def _feed_lines(self) -> list[str]:
        if self._feed is not None:
            try:
                return [str(line) for line in self._feed(200)]
            except Exception:  # noqa: BLE001 - a missing log is not a crash
                return []
        reader = getattr(self._server(), "feed_lines", None)
        if not callable(reader):
            return []
        try:
            return [str(line) for line in reader(200)]
        except Exception:  # noqa: BLE001 - a missing log is not a crash
            return []

    def _service_word(self) -> str:
        reader = getattr(self._server(), "snapshot", None)
        if not callable(reader):
            return ""
        try:
            snapshot = reader()
        except Exception:  # noqa: BLE001 - a fake service may not answer
            return ""
        return str(
            getattr(snapshot, "state", "") or getattr(snapshot, "phase", "") or ""
        ).lower()

    def _collect(self) -> tuple[bool, str, list[str]]:
        state = self._service_word()
        lines = self._feed_lines()
        free = self.free
        if not free and self._probe is not None:
            try:
                free = not bool(self._probe(self.port))
            except Exception:  # noqa: BLE001 - a probe failure is still unloading
                free = False
        return free, state, lines

    def _apply(self, payload: tuple[bool, str, list[str]]) -> None:
        if payload is None:
            return
        free, state, lines = payload
        self._service_state = state
        now = self.elapsed_seconds()
        if state in ("unloading", "stopping"):
            self.tracker.mark("engine", 0.0)
        if lines:
            if self._seen and len(lines) < len(self._seen):
                self._seen = []
                self.tracker.reset()
            self.tracker.observe_many(lines[len(self._seen) :], now)
            self._seen = list(lines)
        self.free = bool(free)
        if self.free:
            self.tracker.mark("port", now)

    def _build_state(self) -> UnloadState:
        return unload_state(
            self.title_text,
            self.port,
            self.free,
            self.elapsed_seconds(),
            self.tracker.marks(),
        )

    @property
    def state(self) -> UnloadState:
        # Cached only: the data worker probes the port and calls mark_free.
        # A direct read must never open a socket on the caller's thread.
        return self._build_state()

    def _render_state(self) -> UnloadState:
        """Paint the cached free state; the timer owns the probe."""
        return self._build_state()

    @property
    def status(self) -> str:
        return self.state.word.upper()

    def mark_free(self) -> None:
        self.free = True
        self.tracker.mark("port", self.elapsed_seconds())
        self.reload()

    @property
    def word(self) -> str:
        return self._build_state().word

    def _after_data(self, payload: Any) -> None:
        if self.closed:
            return
        if self._build_state().word != "unloaded":
            self._free_ticks = 0
            return
        # Hold the "unloaded" word for two whole ticks, so the view is seen to
        # finish rather than blinking away the moment the port is free.
        self._free_ticks += 1
        if self._free_ticks >= 2:
            self._finish()

    def _finish(self) -> None:
        """The port is free: let the service record it, then leave."""
        if self.closed:
            return
        self.closed = True
        self._stop_timers()
        self.last_message = "the model is unloaded; the card is free"
        self.reload()
        # The service still says "unloading" until someone probes the port.
        # The view is that someone, so a stop on any tab ends in one state.
        service = getattr(self.app, "server", None)
        check = getattr(service, "check_unload", None)
        if callable(check):
            try:
                self.run_worker(
                    check, thread=True, name="unload-check", group="unload-check"
                )
            except Exception:  # noqa: BLE001 - the state word is best effort
                pass
        screen = getattr(self, "screen", None)
        if screen is None or getattr(screen, "page", None) is not self:
            return
        dismiss = getattr(screen, "dismiss", None)
        if callable(dismiss):
            try:
                dismiss(self.last_message)
            except Exception:  # noqa: BLE001 - already going away
                pass


__all__ = [
    "BUSY_FRAMES",
    "LOAD_GIVE_UP_SECONDS",
    "LOAD_LINE_ROWS",
    "LOAD_PERCENT_RE",
    "LOAD_TICK_SECONDS",
    "LoadScreen",
    "LoadState",
    "UnloadScreen",
    "UnloadState",
    "busy_frame",
    "engine_percent",
    "intro",
    "launch_spec",
    "load_state",
    "progress_bar",
    "unload_state",
]
