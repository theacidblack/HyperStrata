"""Load and unload views (X06), fed by the engine's own lines.

The load screen shows a percentage only when the engine printed one.  With no
percentage it names the current stage instead; there is no invented number and
no clock pretending to be progress.  The unload view keeps an unloading state
until the port is free.

The load screen is the launch's own view.  It reads the run feed on a timer, so
a line the engine writes moves the stage, and it asks the server for its health
on a worker, so the view closes by itself when the model is ready or has
failed.  A launch therefore reaches `ready` without the user pressing a key.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.timer import Timer
from textual.widgets import Static

from hyperlab.pages.base import LabPage
from hyperlab.services.server import LINE_STALL_SECONDS
from .model import TaskModel

# How often the view reads the run feed and asks the server how it is doing.
LOAD_TICK_SECONDS = 0.5
# A start that has not answered by then is reported as a failure, with the log
# named.  The server keeps trying; the view never waits for ever.
LOAD_GIVE_UP_SECONDS = 180.0

# The engine's own progress lines, e.g. "load: 42% (warm)".  Nothing else is
# allowed to become a percentage.
LOAD_PERCENT_RE = re.compile(r"(?i)\bload(?:ing)?[^%\n]{0,24}?(\d{1,3})\s*%\s*(?:\((\w+)\))?")
_PHASE_WEIGHTS = "reading the weights into VRAM and RAM"
_PHASE_WARM = "warming the experts in RAM"
_PHASE_SERVER = "starting the server"
_PHASE_TOKENIZER = "building the tokenizer pack and the chat template"

# How many of the engine's own lines the load view keeps in its fixed column.
LOAD_LINE_ROWS = 6

# The one busy indicator.  With no engine percentage it moves, and says only
# that the work is still going: it never implies a number the engine did not
# print.  With a percentage the real bar replaces it.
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

    @property
    def word(self) -> str:
        if self.failed:
            return "failed"
        if self.ok:
            return "ready"
        return "loading"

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
    )


def unload_state(
    title: str,
    port: int,
    free: bool,
    elapsed: float,
) -> UnloadState:
    if free:
        return UnloadState(title, port, True, elapsed, "unloaded", "the port is free")
    return UnloadState(
        title,
        port,
        False,
        elapsed,
        "unloading",
        f"closing the engine and waiting for port {port} to be free",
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


class LoadScreen(LabPage):
    """The full load view: one wait, fed by the engine and the server."""

    PAGE_NAME = "Loading"
    # The shell wraps this page in a screen that swallows the tab digits before
    # any binding is consulted, so the digits are read in ``on_key`` instead:
    # a digit closes this view (the load keeps running) and opens that tab.
    BINDINGS = [
        Binding("x", "cancel", "Cancel the load", show=False),
    ]
    DEFAULT_CSS = """
    LoadScreen .page-head .title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
    }
    LoadScreen .page-head .subtitle {
        width: 1fr;
    }
    LoadScreen LoadPanel {
        height: 1fr;
    }
    LoadScreen #load-footer {
        height: 1;
        color: $on-surface-variant;
    }
    LoadScreen #load-too-small {
        height: auto;
        color: $on-surface-variant;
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

        super().__init__(**kwargs)
        self.model = model
        self.spec = spec or {}
        self.service = service
        self._feed = feed
        self._status = status
        self._clock = clock
        self.started = clock()
        self.last_message = ""
        self.closed = False
        self.dismissed = ""
        self._seen: list[str] = []
        self._last_line_at: float | None = None
        self._timer: Timer | None = None
        self._frame = 0
        self._probing = False
        self._settled = ""
        self.load_panel = LoadPanel(id="load-panel")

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

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Loading", classes="title")
            yield Static("", id="load-note", classes="subtitle")
        yield self.load_panel
        yield Static(
            "esc leave (the load keeps running)   x cancel the load   "
            "tab / 1-9 other tabs",
            id="load-footer",
        )
        yield Static(
            "This view needs at least 80x24.", id="load-too-small"
        )

    # --- data ----------------------------------------------------------
    def _observe(self) -> None:
        """Append only the lines this view has not seen, across a rotation."""
        lines = self._feed_lines()
        if not lines:
            return
        if self._seen and (
            len(lines) < len(self._seen) or lines[: len(self._seen)] != self._seen
        ):
            self._seen = []
            if self.model is not None:
                self.model.lines = []
        before = len(self.model.lines) if self.model is not None else 0
        for line in lines[len(self._seen) :]:
            if self.model is not None:
                self.model.add_line(line)
        if self.model is not None and len(self.model.lines) > before:
            self._last_line_at = self._clock()
        self._seen = list(lines)

    @property
    def state(self) -> LoadState:
        age: float | None = None
        if self._last_line_at is not None:
            age = max(0.0, self._clock() - self._last_line_at)
        return load_state(
            self.model,
            self.spec,
            elapsed=self.elapsed_text(),
            tick=self._frame,
            line_age=age,
        )

    def elapsed_text(self) -> str:
        """How long this wait has lasted, from one monotonic start."""
        seconds = max(0, int(self._clock() - self.started))
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    @property
    def status(self) -> str:
        return self.state.word.upper()

    def reload(self) -> None:
        self._observe()
        self._apply_size()
        state = self.state
        self.load_panel.set_state(state)
        note = state.detail
        if state.elapsed:
            # The one clock: the subtitle carries it, the rows do not.
            note = f"{note} - {state.elapsed}"
        try:
            self.query_one("#load-note", Static).update(note)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    def _apply_size(self) -> None:
        """The same 80x24 rule as the shell, applied to this pushed view."""
        from hyperlab.tokens import breakpoints

        try:
            width = int(self.app.size.width)
            height = int(self.app.size.height)
        except Exception:  # noqa: BLE001 - no screen yet
            return
        small = not breakpoints.is_supported(width, height)
        for selector in (".page-head", "#load-footer"):
            try:
                self.query_one(selector).display = not small
            except Exception:  # noqa: BLE001 - not composed yet
                pass
        self.load_panel.display = not small
        try:
            self.query_one("#load-too-small", Static).display = small
        except Exception:  # noqa: BLE001 - not composed yet
            pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self._apply_size()

    # --- the wait ------------------------------------------------------
    def on_mount(self) -> None:
        self._timer = self.set_interval(LOAD_TICK_SECONDS, self._tick, name="load-state")
        self.reload()
        self._tick()

    def on_unmount(self) -> None:
        self._stop_timer()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:  # noqa: BLE001 - a dead timer is fine
                pass
            self._timer = None

    def _tick(self) -> None:
        if self.closed:
            self._stop_timer()
            return
        self._frame += 1
        self.reload()
        if self._settled:
            return
        snapshot = self._snapshot()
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
        if self._clock() - self.started >= LOAD_GIVE_UP_SECONDS:
            self._finish_failed(
                "the server did not answer in "
                f"{int(LOAD_GIVE_UP_SECONDS)} s; the full log is in Logs"
            )
            return
        self._ask_health()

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
            self._deliver(f"the health check failed: {exc}")
            return
        state = str(getattr(health, "state", "") or "").lower()
        detail = str(getattr(health, "detail", "") or "")
        if state == "ready":
            self._deliver("", "ready", detail)
        elif state == "failed":
            self._deliver(detail or "the server did not start")

    def _deliver(self, sentence: str, word: str = "", detail: str = "") -> None:
        try:
            self.app.call_from_thread(self._heard, sentence, word, detail)
        except Exception:  # noqa: BLE001 - the view may be gone already
            pass

    def _heard(self, sentence: str, word: str = "", detail: str = "") -> None:
        self._probing = False
        if self.closed or self._settled:
            return
        if word == "ready":
            self._finish_ready(self._snapshot())
        elif word == "failed":
            self._finish_failed(sentence or detail or "the start failed")
        elif sentence:
            self._finish_failed(sentence)

    # --- the end -------------------------------------------------------
    def _finish_ready(self, snapshot: Any) -> None:
        title = str(self.spec.get("title") or "the model")
        port = 0
        if snapshot is not None:
            try:
                port = int(getattr(snapshot, "port", 0) or 0)
            except (TypeError, ValueError):
                port = 0
        sentence = f"{title} is ready"
        if port:
            sentence += f" on port {port}"
        if self.model is not None:
            self.model.finish(True)
        self._close(sentence, ok=True)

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
        self._stop_timer()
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

    # --- keys ----------------------------------------------------------
    # Leaving is always allowed: a tab key never waits for the load.  The
    # digit keys open their tab, the sideways keys and Tab cycle tabs, and the
    # load keeps running with the status bar carrying the same state.
    _LEAVE_KEYS = {
        "tab": "action_next_tab",
        "shift+tab": "action_previous_tab",
        "left": "action_previous_tab",
        "right": "action_next_tab",
    }

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """The tab keys never disappear here; they leave the view and act."""
        key = str(event.key)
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
        """Leave the view; the load keeps running."""
        self._stop_timer()
        sentence = self.last_message or "the load keeps running; Logs has the full log"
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


class UnloadScreen(LabPage):
    """The full unload view: one state until the port is free."""

    PAGE_NAME = "Unloading"
    DEFAULT_CSS = """
    UnloadScreen .page-head .title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
    }
    UnloadScreen .page-head .subtitle {
        width: 1fr;
    }
    UnloadScreen UnloadPanel {
        height: 1fr;
    }
    """

    def __init__(
        self,
        title: str = "the model",
        port: int = 8080,
        probe: Callable[[int], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        from .panels.unload.panel import UnloadPanel

        super().__init__(**kwargs)
        self.title_text = title
        self.port = int(port)
        self._probe = probe
        self._clock = clock
        self.started = clock()
        self.free = False
        self.closed = False
        self.last_message = ""
        self._timer: Timer | None = None
        self._free_ticks = 0
        self.unload_panel = UnloadPanel(id="unload-panel")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Unloading", classes="title")
            yield Static("", id="unload-note", classes="subtitle")
        yield self.unload_panel

    @property
    def state(self) -> UnloadState:
        if not self.free and self._probe is not None:
            try:
                self.free = not bool(self._probe(self.port))
            except Exception:  # noqa: BLE001 - a probe failure is still unloading
                self.free = False
        return unload_state(
            self.title_text,
            self.port,
            self.free,
            max(0.0, self._clock() - self.started),
        )

    @property
    def status(self) -> str:
        return self.state.word.upper()

    def mark_free(self) -> None:
        self.free = True
        self.reload()

    def reload(self) -> None:
        state = self.state
        self.unload_panel.set_state(state)
        try:
            self.query_one("#unload-note", Static).update(state.detail)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    # --- the animation ---------------------------------------------------
    def on_mount(self) -> None:
        self._timer = self.set_interval(
            LOAD_TICK_SECONDS, self._tick, name="unload-state"
        )
        self.reload()
        self._tick()

    def on_unmount(self) -> None:
        self._stop_timer()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:  # noqa: BLE001 - a dead timer is fine
                pass
            self._timer = None

    def _tick(self) -> None:
        """Move the clock and the state chip once a tick; close when free."""
        if self.closed:
            self._stop_timer()
            return
        self.reload()
        if self.state.word != "unloaded":
            self._free_ticks = 0
            return
        # Hold the "unloaded" word for one whole tick, so the view is seen to
        # finish rather than blinking away the moment the port is free.
        self._free_ticks += 1
        if self._free_ticks >= 2:
            self._finish()

    def _finish(self) -> None:
        """The port is free: let the service record it, then leave."""
        if self.closed:
            return
        self.closed = True
        self._stop_timer()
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
    "launch_spec",
    "load_state",
    "unload_state",
]
