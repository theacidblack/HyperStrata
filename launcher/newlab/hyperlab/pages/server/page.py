"""Server page: the serving job at a glance, then one row per request.

The page answers three questions in order.  What am I serving, and where?  The
masthead says the state, the model, the context and the endpoint, with the
health word.  What is the engine doing, and how fast?  The serving block says
the live tick, the run's settings, the measured prefill and decode rates and
the request totals.  What just finished?  The inference stream lists each
request as a record: time, kind, prompt tokens, prefill rate, output tokens,
decode rate, total time, cache reuse and drafts.  A slow answer says SLOW; a
failure says FAILED with its reason.

A ready launch opens the Server page straight on its own server log tail: those
lines are what a launch is watched for, so no key is pressed to reach them.
The request records are one key away (Esc); the log browser list is ``l`` and
Enter reopens the run log.  This page never shows the engine or build log.
That text - process output, load stages, option errors - belongs to the Build
page and to the log browser, never to the serving view.

Probes, HTTP GETs, sensor reads, log reads and stages run on workers, never on
the key loop: the health check, a start, a stop, the port probe after a stop,
the run-config read and the log tail all report back with one sentence.
``reload`` only paints the last worker answer (a bounded cached window), so a
big log never stalls input.  Everything expensive it starts - ``/status``, the
health watchdog, the hosted Logs tick - is moved off the frame.
"""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path
from typing import Callable

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab import keymap
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog, PageHeader
from hyperlab.pages.base import LabPage
from hyperlab.pages.logs.page import LogsPage
from hyperlab.pages.logs.tail import LogFollower
from hyperlab.services.live import LiveFeed, rate_text
from hyperlab.services.sensors import (
    CpuInfo,
    GpuInfo,
    HeatSampler,
    HeatSnapshot,
    SAMPLE_SECONDS,
    get_sampler,
)
from hyperlab.services.server import (
    LINE_STALL_SECONDS,
    ServerService,
    get_service,
    shown_state,
    state_word,
)
from hyperlab.tokens import palette
from .inference import newest_summary
from .line_view import clip
from .panels.stream.panel import InferencePanel
from .runfiles import foreign_note
from .summary import (
    RunFacts,
    activity_text,
    context_text,
    kv_from_run_file,
    load_percent,
    model_file_text,
    run_facts,
    serving_text,
    state_role,
    uptime_text,
)

_CHECKING = "checking /health ..."
_UNLOAD_PROBE_SECONDS = 0.5
_WATCHDOG_SECONDS = 3.0
_SEP = "  \u00b7  "

# Which role each masthead fact is painted with.  The state word changes role
# with its value; every other fact has one fixed level.
_FACT_ROLE = {
    "word": "accent",
    "model": "text",
    "ctx": "text-soft",
    "endpoint": "text",
    "health": "text-soft",
    "paused": "warn",
    "quiet": "dim",
    "following": "dim",
}


class ServerPage(LabPage):
    PAGE_NAME = "Server"
    # The server feed is the one page the shell may reload on its 1 s tick.
    TICK_RELOAD = True
    DEFAULT_CSS = """
    ServerPage {
        overflow-y: auto;
    }
    ServerPage #server-body {
        height: 1fr;
        width: 1fr;
        padding-left: 0;
    }
    ServerPage #server-live,
    ServerPage #server-files {
        height: 1fr;
        width: 1fr;
    }
    ServerPage #server-live {
        padding-left: 2;
    }
    ServerPage #server-files {
        display: none;
        padding: 0 1;
    }
    ServerPage #server-files-view {
        height: 1fr;
        width: 1fr;
    }
    ServerPage #server-term-bar,
    ServerPage #server-term-prompt {
        height: 1;
        width: 1fr;
        min-width: 0;
        overflow-x: hidden;
    }
    ServerPage #server-term-bar {
        color: $text;
    }
    ServerPage #server-term-prompt {
        color: $on-surface-variant;
    }
    ServerPage #server-files-view #logs-view {
        height: 1fr;
        width: 1fr;
        border: round $accent;
        background: $surface;
        padding: 0 1;
    }
    ServerPage #server-files-view #log-file-line,
    ServerPage #server-files-view #log-status {
        display: none;
    }
    ServerPage #server-state,
    ServerPage #server-foreign-note,
    ServerPage #server-reason,
    ServerPage #server-serving,
    ServerPage #server-logging,
    ServerPage #server-empty,
    ServerPage #server-empty-note {
        height: auto;
        width: 1fr;
    }
    ServerPage #server-serving {
        display: none;
    }
    ServerPage #server-logging {
        color: $on-surface-variant;
    }
    ServerPage #server-foreign-note {
        color: $on-surface-variant;
    }
    ServerPage #server-empty-note {
        color: $on-surface-variant;
    }
    ServerPage #server-empty-wrap {
        display: none;
        height: 1fr;
        width: 1fr;
        align: center middle;
    }
    ServerPage #server-empty,
    ServerPage #server-empty-note {
        content-align: center middle;
        text-align: center;
    }
    ServerPage #server-activity {
        display: none;
        height: auto;
        width: 1fr;
    }
    ServerPage #server-actions {
        display: none;
        height: auto;
        width: 1fr;
    }
    ServerPage #server-health {
        display: none;
        height: 1;
        width: 1fr;
    }
    """
    BINDINGS = [
        *keymap.page_bindings("server"),
        # An open log is a page sub-level: Esc must close it before any app
        # binding can turn the key into a tab move.  The binding is disabled
        # by check_action when no viewer is open, so normal Esc still climbs.
        Binding("escape", "close_log", "Back", show=False, priority=True),
    ]

    def __init__(
        self,
        service: ServerService | None = None,
        sampler: HeatSampler | None = None,
        feed: LiveFeed | None = None,
        clock: Callable[[], float] = time.monotonic,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.service = service or get_service()
        self.stream = InferencePanel(self.service)
        self.feed = feed or LiveFeed()
        # The Files view is the Logs page's own list and viewer, hosted here so
        # the tab can fold into Server without losing search, export, follow,
        # level or the wrap toggle.  It shares no state with the live feed.
        lab = getattr(self.service, "lab", None)
        logs_dir = getattr(lab, "logs_dir", None)
        if logs_dir is None:
            from hyperlab import catalog

            logs_dir = catalog.paths().logs_dir
        self.follower = LogFollower(logs_dir)
        self.files_page = LogsPage(
            self.follower,
            running_ids=self._running_ids,
            failed_ids=self._failed_ids,
            id="server-files-view",
        )
        self.files_page.show_masthead = False
        # The Server tab is the run's log surface.  While a model is alive it
        # shows that run's server log; while stopped it shows every log.
        self.view = "files"
        self.masthead = PageHeader("server")
        self._force_live = False
        self._pinned_list = False
        self._was_alive = False
        self._last_state = ""
        self._run_log_sig = ""
        self.sampler = sampler
        self._clock = clock
        self.last_message = ""
        self.busy_note = ""
        self.checking = False
        self.last_error = ""
        self.last_health = ""
        self.last_heat: HeatSnapshot | None = None
        self._heat_busy = False
        self._status_busy = False
        self._health_busy = False
        self._watchdog_at = 0.0
        self._heat_at = 0.0
        self._unload_probed_at = 0.0
        self._last_line = ""
        self._last_line_at: float | None = None
        self._frame = 0
        self._busy_timer = None
        # The last worker read.  ``reload`` paints these and asks for a fresh
        # read; it never opens a log or a run config itself (V-SRV-04).
        self._lines_cache: list[str] = []
        self._facts_cache: RunFacts | None = None
        self._facts_path: Path | None = None
        self._foreign_note = ""
        self._foreign_path: Path | None = None
        self._read_busy = False

    def _running_ids(self) -> set[str]:
        """The log id a live run owns, for the Files view's refusal check."""
        try:
            model_id = self.service.running_model_id()
        except Exception:  # noqa: BLE001 - a fake service has no run
            return set()
        return {model_id} if model_id else set()

    def _failed_ids(self) -> set[str]:
        try:
            snapshot = self.service.snapshot()
        except Exception:  # noqa: BLE001 - no service is no failed run
            return set()
        if str(getattr(snapshot, "state", "")) != "failed":
            return set()
        log_path = getattr(snapshot, "log_path", None)
        if log_path is None:
            return set()
        name = Path(log_path).name
        for suffix in (".engine.log", ".previous.log", ".log"):
            if name.endswith(suffix):
                return {name[: -len(suffix)]}
        return set()

    def compose(self) -> ComposeResult:
        yield self.masthead
        with Vertical(id="server-body"):
            with Vertical(id="server-live"):
                # What am I serving, where, and is it healthy?
                yield Static("", id="server-state")
                # One note when the run config points at another PC's roots.
                yield Static("", id="server-foreign-note")
                # What is it doing, and how fast?
                yield Static("", id="server-serving")
                yield Static("", id="server-activity")
                yield Static("", id="server-health")
                with Vertical(id="server-empty-wrap"):
                    yield Static("", id="server-empty")
                    yield Static("", id="server-empty-note")
                yield Static("", id="server-reason")
                yield Static("", id="server-actions")
                # What just finished?  One row per request, never a log wall.
                yield self.stream
            with Vertical(id="server-files"):
                yield Static("", id="server-logging")
                yield Static("", id="server-term-bar")
                yield self.files_page
                yield Static("", id="server-term-prompt")

    # --- view ----------------------------------------------------------
    def on_mount(self) -> None:
        self.view = "files"
        self._apply_view()
        self._quiet_hosted_logs()
        self.show_files()
        # The initial landing is automatic: a live run still opens its log.
        self._pinned_list = False

    def _run_log_path(self) -> Path | None:
        """The live run's server log, only once the file itself exists."""
        try:
            log = self.service.log_path()
        except Exception:  # noqa: BLE001 - no service, no log
            return None
        if log is None:
            return None
        path = Path(log)
        return path if path.is_file() else None

    def _open_tail(self) -> None:
        """Open the run's own log as the live tail; no Enter needed."""
        log = self._run_log_path()
        if log is None:
            return
        self._quiet_hosted_logs()
        try:
            self.files_page.open_file(log)
            self._run_log_sig = str(log)
        except Exception:  # noqa: BLE001 - the viewer may not be mounted yet
            try:
                self.files_page.show_run(log)
                self._run_log_sig = str(log)
            except Exception:  # noqa: BLE001 - a missing list is not fatal
                pass

    def land_on_run_log(self) -> bool:
        """Land on the one server surface.

        If the run's log exists, open it.  If it has not been created yet,
        show the log list and let the next tick open the run log the moment it
        appears.  Never send the user back to a hidden live feed and never ask
        for Enter.
        """
        self.view = "files"
        self._pinned_list = False
        self._apply_view()
        self._quiet_hosted_logs()
        if self._run_log_path() is None:
            self.files_page.open_viewer = False
            self.files_page.reload()
            return True
        self._open_tail()
        return True

    def _paint_terminal(self, snap, alive: bool) -> None:  # noqa: ANN001 - service snapshot
        """The log viewed as a terminal: one command bar, one prompt line.

        The hosted viewer carries the lines; this frame gives them a screen.
        The bar names the file and the run state, and the prompt repeats the
        keys that work here, so the log never reads as a text dump.
        """
        try:
            bar = self.query_one("#server-term-bar", Static)
            prompt = self.query_one("#server-term-prompt", Static)
        except Exception:  # noqa: BLE001 - first frame precedes compose
            return
        viewing = bool(getattr(self.files_page, "open_viewer", False))
        bar.display = viewing
        prompt.display = viewing
        try:
            body = self.query_one("#server-files-view #logs-view")
            body.border_title = "SERVER LOG"
            body.border_subtitle = "live tail" if alive else "archive"
        except Exception:  # noqa: BLE001 - the viewer may not be composed yet
            pass
        if not viewing:
            return
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        entry = None
        try:
            entry = self.follower.current_file()
        except Exception:  # noqa: BLE001 - a list read never stops the frame
            entry = None
        path = Path(entry.path) if entry is not None else None
        name = path.name if path is not None else "no file"
        stem = Path(name).stem if path is not None else ""
        size = entry.size_text() if entry is not None else ""
        state = str(getattr(snap, "state", "") or "")
        if alive:
            word, role = "LIVE", "ok"
        elif state == "failed":
            word, role = "FAILED", "bad"
        elif state == "stopped":
            word, role = "ARCHIVE", "dim"
        else:
            word, role = "IDLE", "dim"
        head = Text()
        head.append("● ", style=palette.colour(theme, role))
        head.append("server://", style=palette.colour(theme, "accent"))
        head.append(stem, style=palette.colour(theme, "text"))
        head.append("  ", style=palette.colour(theme, "dim"))
        head.append(name, style=palette.colour(theme, "text-soft"))
        if size:
            head.append("  " + size, style=palette.colour(theme, "dim"))
        right = Text()
        right.append(word, style=palette.colour(theme, role))
        right.append(" ●", style=palette.colour(theme, role))
        try:
            width = int(self.query_one("#server-term-bar", Static).size.width)
        except Exception:  # noqa: BLE001 - no layout yet
            width = 0
        if width > 0:
            gap = max(1, width - len(head.plain) - len(right.plain))
            head.append(" " * gap, style=palette.colour(theme, "dim"))
        head.append_text(right)
        bar.update(head)

        view = getattr(getattr(self.files_page, "panel", None), "view", None)
        following = bool(getattr(view, "follow", False) and not getattr(view, "rows_back", 0))
        total = len(getattr(view, "lines", []) or [])
        foot = Text()
        foot.append("❯ ", style=palette.colour(theme, "accent"))
        foot.append(
            "following the end" if following else "paused · f resumes",
            style=palette.colour(theme, "ok" if following else "warn"),
        )
        if total:
            foot.append(f"   {total:,} lines", style=palette.colour(theme, "dim"))
        foot.append(
            "   w/s scroll   f follow   / search   W wrap",
            style=palette.colour(theme, "dim"),
        )
        prompt.update(foot)

    def _sync_log_surface(self, snap, alive: bool) -> None:  # noqa: ANN001 - service snapshot
        """One rule for the Server tab.

        Alive: the run's server log is the surface, opened automatically even
        if the file appeared a tick late.  Offload/stop: return to the list of
        every log.  A file the user opened while stopped stays open until the
        next transition.
        """
        state = str(getattr(snap, "state", "") or "")
        unloading = state == "unloading" and self._last_state != "unloading"
        stopped = self._was_alive and not alive
        if self._force_live and not (stopped or unloading):
            self._last_state = state
            return
        if self._force_live:
            self._force_live = False
        if self._pinned_list:
            if alive and state != "unloading":
                self._was_alive = True
                self._last_state = state
                return
            self._pinned_list = False
        if alive and state != "unloading":
            log = self._run_log_path()
            if log is not None:
                sig = str(log)
                if self.view != "files":
                    self.view = "files"
                    self._apply_view()
                current = getattr(self.files_page.follower, "path", None)
                if not self.files_page.open_viewer or str(current or "") != sig:
                    try:
                        self.files_page.open_file(log)
                    except Exception:  # noqa: BLE001 - a first frame may race compose
                        pass
                self._run_log_sig = sig
            elif self.files_page.open_viewer and self._run_log_sig:
                self.files_page.open_viewer = False
                self.files_page.reload()
                self._run_log_sig = ""
            self._was_alive = True
        else:
            if (stopped or unloading) and self.files_page.open_viewer:
                self.files_page.open_viewer = False
                self.files_page.reload()
            self._was_alive = False
        self._last_state = state

    def _apply_view(self) -> None:
        """Show exactly one view: the request records or the log view."""
        try:
            live = self.query_one("#server-live", Vertical)
            files = self.query_one("#server-files", Vertical)
            live.display = self.view == "live"
            files.display = self.view == "files"
        except Exception:  # noqa: BLE001 - first frame may precede compose
            pass

    def _quiet_hosted_logs(self) -> None:
        """The host owns the tick: the hosted Logs page runs no timer of its own.

        Its own timer would poll beside this page's reload while the Files view
        is open (V-SRV-28).  The host calls its ``reload`` every tick instead.
        """
        # The child knows it is hosted, so a later Show event cannot start its
        # timer again beside this page's tick (V-SRV-28).
        try:
            self.files_page._hosted = True  # noqa: SLF001 - the host owns the tick
        except Exception:  # noqa: BLE001 - a fake child has no timer
            pass
        stop = getattr(self.files_page, "_stop_timer", None)
        if callable(stop):
            try:
                stop()
            except Exception:  # noqa: BLE001 - a page without a timer is fine
                pass

    def show_files(self) -> bool:
        """Open the Files view inside this page, not another tab."""
        self._force_live = False
        self._pinned_list = True
        self.view = "files"
        self.files_page.open_viewer = False
        self._apply_view()
        self._quiet_hosted_logs()
        self.files_page.reload()
        self.files_page.focus_if_visible()
        return True

    def show_live(self) -> bool:
        """Return to the request records until the user leaves them."""
        self._force_live = True
        self._pinned_list = False
        self.view = "live"
        self._apply_view()
        self.reload()
        self.focus_if_visible()
        return True

    def toggle_view(self) -> bool:
        return self.show_live() if self.view == "files" else self.show_files()

    def action_toggle_view(self) -> None:
        """V: swap the run log for the request records, and back."""
        self.toggle_view()

    # --- status --------------------------------------------------------
    @property
    def status(self) -> str:
        return f"SERVER {state_word(self.service.status_word()).upper()}"

    def on_unmount(self) -> None:
        self._stop_busy_tick()

    def _frame_tick(self) -> None:
        """One animation frame a second while a start or a stop runs.

        The shell tick is the one reload owner (V-SRV-06): this timer only
        advances the frame, so a busy minute is not read and repainted twice.
        """
        if not self.is_page_visible():
            return
        self._frame += 1

    def _refresh_status(self) -> None:
        """Read /status on a worker; the tick reads only the cached answer."""
        if self._status_busy or not self.service.is_alive():
            return
        self._status_busy = True
        self.run_worker(
            self._status_work, thread=True, name="server-status", group="server-status"
        )

    def _status_work(self) -> None:
        try:
            self.service.live_status()
        except Exception:  # noqa: BLE001 - an unanswered read is no numbers
            pass
        try:
            self.app.call_from_thread(self._status_answer)
        except Exception:  # noqa: BLE001 - the app may be closing
            self._status_busy = False

    def _status_answer(self) -> None:
        self._status_busy = False

    def _watchdog(self, alive: bool, word: str = "") -> None:
        """Check health, process and line age every few seconds while visible.

        Health used to be checked only when the user pressed ``h``: a ready
        server that stopped answering kept its old word forever (V-SRV-19).

        While the run is still loading the start owns the word: the probe may
        answer, but it confirms readiness, it is not the state (11.2), so it
        never turns a loading run into ready.
        """
        if not alive or self._health_busy or word == "loading":
            return
        now = time.monotonic()
        if now - self._watchdog_at < _WATCHDOG_SECONDS:
            return
        self._watchdog_at = now
        self._health_busy = True
        try:
            self.run_worker(
                self._watchdog_work,
                thread=True,
                name="server-watchdog",
                group="server-watchdog",
            )
        except Exception:  # noqa: BLE001 - no worker before mount
            self._health_busy = False

    def _watchdog_work(self) -> None:
        try:
            health = self.service.check_health()
        except Exception:  # noqa: BLE001 - an unanswered probe is not a crash
            health = None
        try:
            self.app.call_from_thread(self._watchdog_answer, health)
        except Exception:  # noqa: BLE001 - the app may be closing
            self._health_busy = False

    def _watchdog_answer(self, health) -> None:  # noqa: ANN001 - a Health or None
        self._health_busy = False
        if health is None:
            return
        word = "ready" if getattr(health, "ok", False) else state_word(
            getattr(health, "state", "") or "failed"
        )
        stalled = self._last_line_at is not None and (
            self._clock() - self._last_line_at >= LINE_STALL_SECONDS
        )
        if stalled and word not in ("ready", "failed"):
            word = "unresponsive"
        detail = str(getattr(health, "detail", "") or "").strip()
        self.last_health = f"{word}  {detail}" if detail and word == "failed" else word

    def _stop_busy_tick(self) -> None:
        if self._busy_timer is not None:
            try:
                self._busy_timer.stop()
            except Exception:  # noqa: BLE001 - a dead timer is fine
                pass
            self._busy_timer = None

    def _keep_busy_tick(self, busy: bool) -> None:
        if busy and self._busy_timer is None:
            try:
                self._busy_timer = self.set_interval(
                    1.0, self._frame_tick, name="server-busy"
                )
            except Exception:  # noqa: BLE001 - a page before mount has no timer
                self._busy_timer = None
        elif not busy:
            self._stop_busy_tick()

    def _busy_strip(self, snap, alive: bool, lines=None):  # noqa: ANN001 - a Snapshot
        """(word, detail, percent, steps, elapsed) while the model moves, else None."""
        state = str(getattr(snap, "state", "") or "").lower()
        phase = str(getattr(snap, "phase", "") or "").lower()
        preparing = False
        try:
            preparing = bool(self.service.preparing())
        except Exception:  # noqa: BLE001 - a fake service has no stages
            preparing = False
        if state == "unloading":
            port = int(getattr(snap, "port", 0) or 0)
            where = f"port {port}" if port else "the port"
            return (
                "unloading",
                f"closing the engine; waiting for {where} to be free",
                None,
                None,
                self._elapsed_text(),
            )
        if not (preparing or state == "starting" or (alive and phase in ("loading", "starting"))):
            return None
        steps = None
        try:
            steps = list(self.service.load_steps())
        except Exception:  # noqa: BLE001 - a fake service has no stages
            steps = None
        percent = None
        detail = ""
        if alive:
            found = load_percent(
                lines if lines is not None else self._lines_cache
            )
            if found is not None:
                percent, stage = found
                detail = (
                    "warming the experts"
                    if stage == "warm"
                    else "reading the weights"
                )
            else:
                detail = "starting the engine"
        else:
            stage = str(getattr(self.service, "task_stage", "") or "")
            if stage == "tokenizer":
                detail = "building the tokenizer pack and the chat template"
            elif stage == "server":
                detail = "writing the run config and starting the server"
            else:
                detail = "checking the model, the port and the memory"
        return ("loading", detail, percent, steps, self._elapsed_text())

    def _elapsed_text(self) -> str:
        try:
            return str(self.service.busy_elapsed_text())
        except Exception:  # noqa: BLE001 - a fake service has no clock
            return ""

    def _paint_busy(self, snap, alive: bool, strip=None, lines=None) -> bool:  # noqa: ANN001
        """Show the animated strip while a start or a stop runs."""
        if strip is None:
            strip = self._busy_strip(snap, alive, lines)
        activity = self.query_one("#server-activity", Static)
        if strip is None:
            activity.update("")
            activity.display = False
            self._keep_busy_tick(False)
            return False
        word, detail, percent, steps, elapsed = strip
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        activity.update(
            activity_text(
                word=word,
                detail=detail,
                percent=percent,
                tick=self._frame,
                steps=steps,
                elapsed=elapsed,
                theme=theme,
            )
        )
        activity.display = True
        self._keep_busy_tick(True)
        return True

    def _track_line(self, lines: list[str]) -> None:
        """Remember when the newest engine line arrived, not when it was read."""
        newest = lines[-1].strip() if lines else ""
        if newest and newest != self._last_line:
            self._last_line = newest
            self._last_line_at = self._clock()

    def _line_age_text(self) -> str:
        if self._last_line_at is None:
            return ""
        age = max(0.0, self._clock() - self._last_line_at)
        text = f"no output {int(age)} s"
        if age >= LINE_STALL_SECONDS:
            text += "   stalled"
        return text

    # --- the serving block ---------------------------------------------
    def _detail_level(self, width: int | None, height: int | None) -> int:
        """How many serving rows this screen can carry without crowding."""
        tall = height is not None and height >= 40
        wide = width is not None and width >= 160
        if wide and tall:
            return 2
        if wide or tall:
            return 1
        return 0

    def _serving(self, snap, alive: bool, facts: RunFacts | None = None) -> Text:  # noqa: ANN001 - a Snapshot
        """The serving job: model and settings, live state, measured rates."""
        facts = facts if facts is not None else self._cached_facts(snap.run_file)
        summary = self.stream.summary()
        current = self.stream.current
        live = self.service.live_status(block=False) if alive and current is None else {}
        if alive and current is not None:
            now = current.sentence
        elif alive and isinstance(live.get("tokens_per_s"), (int, float)):
            # No log file (both switches off): /status carries the same rate the server prints,
            # so a run still shows its speed.  This is what "no logs needed to see speed" means.
            now = f"decoding {rate_text(float(live['tokens_per_s']))} t/s"
            if isinstance(live.get("generated"), int):
                now += f", {int(live['generated'])} tokens"
        elif alive and live.get("busy"):
            now = "reading the prompt"
        elif alive:
            now = "waiting for the first request"
        else:
            now = "not running"
        model = model_file_text(
            snap.run_file, snap.model_file or snap.model, facts=facts
        )
        model_name = Path(model).name if model and model != "n/a" else (snap.model or "")
        room = self._room()
        width = None if room is None else room
        return serving_text(
            summary=summary,
            now_sentence=now,
            model=model_name,
            context=context_text(snap.health.ctx, facts=facts, fallback=snap.context),
            kv=kv_from_run_file(snap.run_file, facts=facts),
            up=uptime_text(snap.started_at, self._clock()),
            theme=getattr(self.app, "theme", palette.DEFAULT_THEME),
            width=width,
            detail=self._detail_level(
                getattr(self.size, "width", None), getattr(self.size, "height", None)
            ),
        )

    def _refresh_reads(self, snap) -> None:  # noqa: ANN001 - a Snapshot
        """Ask the read worker for logs and run facts; the tick paints alone.

        Coalesced: one read runs at a time, and its answer repaints once
        (V-SRV-04).  Every file read is here, never in ``reload``.
        """
        if self._read_busy:
            return
        run_file = getattr(snap, "run_file", None)
        self._read_busy = True
        try:
            self.run_worker(
                lambda: self._read_work(run_file),
                thread=True,
                name="server-read",
                group="server-read",
                exclusive=True,
            )
        except Exception:  # noqa: BLE001 - no worker before mount: keep the cache
            self._read_busy = False

    def _read_work(self, run_file) -> None:  # noqa: ANN001 - Path or None
        try:
            lines = self.stream.lines()
        except Exception:  # noqa: BLE001 - a missing log is not a state
            lines = []
        try:
            facts = run_facts(run_file)
        except Exception:  # noqa: BLE001 - a bad config keeps the old facts
            facts = RunFacts(path=Path(run_file) if run_file else None)
        try:
            note = foreign_note(getattr(self.service, "lab", None), run_file)
        except Exception:  # noqa: BLE001 - a bad config never stops the page
            note = ""
        try:
            self.app.call_from_thread(self._reads_answer, lines, facts, run_file, note)
        except Exception:  # noqa: BLE001 - the app may be closing
            self._read_busy = False

    def _reads_answer(self, lines, facts, run_file, note: str = "") -> None:  # noqa: ANN001
        self._read_busy = False
        self._lines_cache = list(lines)
        self._facts_cache = facts
        self._facts_path = Path(run_file) if run_file else None
        self._foreign_note = note
        self._foreign_path = self._facts_path
        self.reload(paint_only=True)

    def _cached_facts(self, run_file) -> RunFacts:  # noqa: ANN001 - Path or None
        path = Path(run_file) if run_file else None
        if self._facts_cache is not None and self._facts_path == path:
            return self._facts_cache
        return RunFacts(path=path)

    def _logging_brief(self, width: int = 80) -> str:
        """The two log names, or just their switches when the width is tight.

        The full paths wrapped at 80x24 and pushed the log itself down.  A
        wide window keeps the names; a narrow one keeps the one fact a reader
        needs there: which logs this run writes.
        """
        raw = str(self.service.logging_text())
        if not raw.startswith("logging:"):
            return raw
        names: list[str] = []
        labels: list[str] = []
        for item in raw.split(":", 1)[1].split(";"):
            item = item.strip()
            if not item:
                continue
            label, _, path = item.partition(" ")
            labels.append(label)
            names.append(f"{label} {Path(path).name}" if path else label)
        if not names:
            return "logging is off"
        full = "logging  " + "  ·  ".join(names)
        if len(full) <= width:
            return full
        return "logging  " + "  ·  ".join(labels)

    def reload(self, paint_only: bool = False) -> None:
        snap = self.service.snapshot()
        alive = snap.pid is not None
        phase = snap.phase or snap.state
        # One cached read of the run config for the whole frame (V-SRV-03).
        facts = self._cached_facts(snap.run_file)
        state = self.query_one("#server-state", Static)
        foreign_line = self.query_one("#server-foreign-note", Static)
        serving = self.query_one("#server-serving", Static)
        reason = self.query_one("#server-reason", Static)
        logging_line = self.query_one("#server-logging", Static)
        health_line = self.query_one("#server-health", Static)
        empty_wrap = self.query_one("#server-empty-wrap", Vertical)
        empty = self.query_one("#server-empty", Static)
        empty_note = self.query_one("#server-empty-note", Static)
        actions = self.query_one("#server-actions", Static)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        note = _CHECKING if self.checking else self.busy_note

        # Paint the one worker read; this frame never opens a log.  The
        # service's in-memory task lines are a cache too (no disk).
        lines = list(self._lines_cache)
        try:
            service_lines = [line for line in self.service.task_lines if line.strip()]
        except Exception:  # noqa: BLE001 - a fake service may not carry them
            service_lines = []
        if not lines:
            lines = service_lines
        self.stream.set_live(alive)
        if alive:
            # The age follows the newest line anywhere.  A worker read can lag
            # the service's live tail; counting from the older line made a
            # busy run look stalled.  Rendering keeps its own cache so the
            # stream can still append instead of repainting.
            newest = (
                service_lines
                if service_lines and (not lines or service_lines[-1] != lines[-1])
                else lines
            )
            self._track_line(newest)
        self.stream.render_feed(lines=lines)
        shown_path = Path(snap.run_file) if snap.run_file else None
        shown_note = self._foreign_note if self._foreign_path == shown_path else ""
        foreign_line.update(shown_note)
        foreign_line.display = bool(shown_note)
        rows = self.stream.cached_rows()
        requests = self.stream.summary().requests
        if alive:
            self.masthead.set_detail(f"LIVE · {requests:,} REQ")
        elif self._was_alive:
            self.masthead.set_detail("STOPPED · ALL LOGS")
        else:
            self.masthead.set_detail("IDLE · ALL LOGS")
        has_log = bool(lines)
        has_surface = bool(rows) or has_log
        busy_strip = None

        if alive:
            word = state_word(note) if note else shown_state(phase, snap.health)
            self.feed.observe(lines, sample=True)
            # Keep the sensor read alive while the activity row is hidden, so
            # the next stopped view already has a value.
            self._heat()
            parts: list[tuple[str, str]] = [("word", word.upper())]
            model = model_file_text(
                snap.run_file, snap.model_file or snap.model, facts=facts
            )
            if model and model != "n/a":
                parts.append(("model", Path(model).name))
            context = context_text(
                snap.health.ctx, facts=facts, fallback=snap.context
            )
            if context and context != "n/a":
                parts.append(("ctx", f"ctx {context}"))
            if snap.port:
                parts.append(("endpoint", f"http://127.0.0.1:{snap.port}/"))
            health_text = self._health_text(snap, word)
            # Context is the normal second fact; a failed health answer keeps
            # its reason on the same line.
            if health_text and (
                not context or context == "n/a" or health_text.startswith("failed")
            ):
                parts.append(("health", health_text))
            quiet = self._line_age_text()
            if quiet:
                parts.append(("quiet", quiet))
            if self.stream.rows_back > 0:
                parts.append(("paused", f"paused {self.stream.rows_back}"))
            else:
                parts.append(("following", "following"))
            state.update(
                self._fit_parts(
                    parts,
                    self._room(),
                    theme,
                    {"word": state_role(word), "quiet": "warn"},
                )
            )
            reason.update("")
            reason.display = False
            health_line.update("")
            health_line.display = False
            empty_wrap.display = False
            empty.display = False
            empty_note.display = False
            actions.display = False
            serving.display = True
            serving.update(self._serving(snap, alive, facts))
            self.stream.display = True
        else:
            # A stopped run keeps its stream on screen: the evidence must not
            # vanish when the process ends.
            busy_strip = self._busy_strip(snap, alive, lines)
            failed = bool((snap.state == "failed" and snap.detail) or self.last_error)
            if snap.state == "unloading":
                word = "unloading"
            elif failed:
                word = "failed"
            elif snap.state == "stopped" and has_surface:
                word = "stopped"
            else:
                word = ""
            if note:
                state.update(Text(note, style=palette.colour(theme, "dim")))
            elif busy_strip is not None and not failed:
                # A start before its engine exists: the stage word, not the
                # never-started sentence.
                state.update(
                    Text(
                        busy_strip[0].upper(),
                        style=palette.colour(theme, state_role("loading")),
                    )
                )
            elif failed:
                state.update(
                    Text("FAILED", style=palette.colour(theme, state_role("failed")))
                )
            elif word == "stopped":
                state.update(self._frozen_line(snap, theme, facts))
            else:
                state.update("")
            detail = snap.detail if snap.state == "failed" else self.last_error
            if failed:
                code = getattr(snap, "exit_code", None)
                if code is not None:
                    detail = f"{detail}   exit code {code}" if detail else f"exit code {code}"
                reason.update(detail)
                reason.display = bool(detail)
                actions.update("S retry   x clear")
                actions.display = True
            else:
                reason.update("")
                reason.display = False
                actions.display = False
            # The one centred empty state is only for the never-ran case.
            # No model, no log: a stopped run that left nothing behind shows
            # one sentence, not a stale log.  The log list stays one key away
            # (l) for anyone who wants it.
            show_empty = not has_surface and not failed and busy_strip is None
            empty_wrap.display = show_empty
            empty.display = show_empty
            empty_note.display = show_empty
            if show_empty:
                empty.update("No model is running.")
                empty_note.update(
                    "Choose a model on Launchers, or press S to start the selected one; "
                    "its requests appear here."
                )
                # Nothing is running: the one Server surface is the log list,
                # never a leftover file and never the request feed.
                self.view = "files"
                self._apply_view()
                self.files_page.open_viewer = False
                self.stream.display = False
            elif not failed and busy_strip is None:
                # A stopped run keeps its stream, and the empty state keeps a
                # plain sentence with the next key instead of going blank
                # (V-SRV-31, design 8.5).
                empty.update("The model is not running. Press S to start one.")
                empty_note.update("")
            health_line.update("")
            health_line.display = False
            serving.display = has_surface and not show_empty
            if serving.display:
                serving.update(self._serving(snap, alive, facts))
            self.stream.display = has_surface and not show_empty
        try:
            try:
                room = int(logging_line.size.width) or int(self.size.width) or 80
            except Exception:  # noqa: BLE001 - before the first layout
                room = 80
            logging_line.update(self._logging_brief(max(20, room)))
        except Exception:  # noqa: BLE001 - a fake service may not carry the switches
            logging_line.update("logging is off")
        self._paint_busy(snap, alive, busy_strip, lines)
        self._sync_log_surface(snap, alive)
        self._paint_terminal(snap, alive)
        if snap.state == "unloading" and not alive:
            self._probe_unload()
        if self.view == "files":
            self._quiet_hosted_logs()
            self.files_page.refresh_from_cache()
        if alive:
            # Both jobs run on workers; this frame only paints their caches.
            self._refresh_status()
            self._watchdog(alive, word)
        if not paint_only:
            self._refresh_reads(snap)

    def _frozen_line(self, snap, theme: str | None = None, facts: RunFacts | None = None) -> Text:  # noqa: ANN001
        """One line over a stopped run's stream; the file log is one key away."""
        theme = theme or getattr(self.app, "theme", palette.DEFAULT_THEME)
        parts: list[tuple[str, str]] = [("word", "STOPPED")]
        model = model_file_text(
            snap.run_file, snap.model_file or snap.model, facts=facts
        )
        if model and model != "n/a":
            parts.append(("model", Path(model).name))
        count = self.stream.summary().requests
        if count:
            parts.append(("count", f"{count:,} requests"))
        parts.append(("files", "l opens the log"))
        return self._fit_parts(
            parts, self._room(), theme, {"word": state_role("stopped")}
        )

    def _room(self) -> int | None:
        """The width a fact block may use, or None before the first layout."""
        try:
            width = int(self.size.width)
        except Exception:  # noqa: BLE001 - not laid out yet
            return None
        return max(20, width - 3) if width > 0 else None

    def _fit_parts(
        self,
        parts: list[tuple[str, str]],
        room: int | None,
        theme: str,
        role_of: dict[str, str] | None = None,
    ) -> Text:
        """Join the status facts, dropping the least important before cutting.

        At 80x24 the old line cut the clock and the stall word off the end, so
        the one signal that says "not stuck" was the first thing lost.  The
        state word and the address survive; a file name, then the context,
        then the follow word, then a health reason go first, and the quiet age
        is kept ahead of them.  Each fact keeps its own role, so the state word
        is never painted as body text.
        """
        roles = role_of or {}
        kept = [(name, text) for name, text in parts if text]

        def room_left() -> int:
            if room is None:
                return 0
            return room - (
                sum(len(text) for _name, text in kept) + len(_SEP) * (len(kept) - 1)
            )

        if room is not None:
            for drop in ("model", "ctx", "following", "health", "quiet", "count"):
                if room_left() >= 0:
                    break
                kept = [item for item in kept if item[0] != drop]
            if kept and room_left() < 0:
                head = (
                    sum(len(text) for _name, text in kept[:-1])
                    + len(_SEP) * (len(kept) - 1)
                )
                name, text = kept[-1]
                kept[-1] = (name, clip(text, max(0, room - head)))
        text_out = Text()
        for name, text in kept:
            if not text:
                continue
            if text_out.plain:
                text_out.append(_SEP, style=palette.colour(theme, "dim"))
            role = roles.get(name) or _FACT_ROLE.get(name, "text")
            text_out.append(text, style=palette.colour(theme, role))
        return text_out

    def _health_text(self, snap, word: str = "") -> str:  # noqa: ANN001 - a Snapshot
        """The last /health answer, in the one shared state word."""
        if self.last_health:
            first = self.last_health.split()[0]
            if self.last_health.startswith("failed") or not word or first == word:
                return self.last_health
        health = getattr(snap, "health", None)
        if health is None or getattr(health, "checked_at", None) is None:
            return ""
        detail = str(getattr(health, "detail", "") or "").strip()
        shared = word or state_word(
            "ready" if getattr(health, "ok", False) else getattr(health, "state", "")
        )
        # A failed answer keeps its reason; every other state is one word.
        return f"{shared}  {detail}" if detail and shared == "failed" else shared

    def _heat(self) -> HeatSnapshot | None:
        """The last sensor reading, or None while the first one is in flight.

        The read runs on a worker: ``nvidia-smi`` must never hold the tick.
        """
        try:
            if self.sampler is None:
                if getattr(self.app, "is_headless", True):
                    return HeatSnapshot(0.0, GpuInfo(), CpuInfo())
                self.sampler = get_sampler()
            self._sample_heat()
            return self.last_heat
        except Exception:  # noqa: BLE001 - a missing sensor row is not a crash
            return self.last_heat

    def _sample_heat(self) -> None:
        """Kick one sensor read on a worker, at most once per sample period."""
        if self._heat_busy or self.sampler is None:
            return
        now = time.monotonic()
        if self.last_heat is not None and now - self._heat_at < SAMPLE_SECONDS:
            return
        self._heat_at = now
        self._heat_busy = True
        try:
            self.run_worker(
                self._heat_work, thread=True, name="server-heat", group="server-heat"
            )
        except Exception:  # noqa: BLE001 - no running app: keep the last value
            self._heat_busy = False

    def _heat_work(self) -> None:
        try:
            heat = self.sampler.sample()
        except Exception:  # noqa: BLE001 - a missing sensor row is not a crash
            heat = None
        try:
            self.app.call_from_thread(self._heat_answer, heat)
        except Exception:  # noqa: BLE001 - the app may be closing
            self._heat_busy = False

    def _heat_answer(self, heat: HeatSnapshot | None) -> None:
        self._heat_busy = False
        if heat is None:
            return
        self.last_heat = heat
        self.reload(paint_only=True)

    def _probe_unload(self) -> None:
        """Probe the port on a worker; the tick never waits for a socket."""
        now = time.monotonic()
        if now - self._unload_probed_at < _UNLOAD_PROBE_SECONDS:
            return
        self._unload_probed_at = now
        self.run_worker(
            self._unload_work, thread=True, name="server-unload", group="server-unload"
        )

    def _unload_work(self) -> None:
        try:
            self.service.check_unload()
        except Exception:  # noqa: BLE001 - a failed probe leaves the state alone
            return
        try:
            self.app.call_from_thread(self.reload)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def _record(self, result: ActionResult) -> ActionResult:
        # One stop/clear key across the app: the service's older sentence
        # names k, but the Server page and the global key are x (V-SRV-17).
        if "press k to clear" in str(result.message):
            result = ActionResult(
                result.ok,
                str(result.message).replace("press k to clear", "press x to clear"),
                data=getattr(result, "data", None),
            )
        self.last_message = result.message
        self.busy_note = ""
        self.checking = False
        self.last_error = "" if result.ok else result.message
        self.reload()
        self._show(result.message, error=not result.ok)
        return result

    def _show(self, message: str, *, error: bool = False) -> None:
        if not message:
            return
        show = getattr(self.app, "show_toast", None)
        try:
            if callable(show):
                show(message, error=error)
                return
            notify = getattr(self.app, "notify", None)
            if callable(notify):
                notify(message)
        except Exception:  # noqa: BLE001 - a toast never fails an action
            pass

    def _background(self, note: str, work, name: str) -> ActionResult:
        self.busy_note = note
        self.last_message = note
        self.reload()
        self._show(note)
        submit = getattr(self.app, "submit", None)
        if callable(submit):
            # One lane runs the jobs.  A stop or a restart outranks a start, and
            # a repeated name replaces its own pending job instead of stacking.
            priority = 10 if name in ("server-stop", "server-restart") else 0
            submit(name, work, key=name, priority=priority)
        else:
            self.run_worker(work, thread=True, name=name, group=name, exclusive=True)
        return ActionResult(True, note)

    # --- cursor hooks (K03) ---------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        if self.view == "files":
            return self.files_page.move_cursor(delta)
        return self.stream.scroll(-int(delta))

    def page_move(self, direction: int) -> bool:
        if self.view == "files":
            return self.files_page.page_move(direction)
        return self.stream.page(-int(direction))

    def cursor_home(self) -> bool:
        if self.view == "files":
            return self.files_page.cursor_home()
        return self.stream.home()

    def cursor_end(self) -> bool:
        if self.view == "files":
            return self.files_page.cursor_end()
        return self.stream.end()

    def at_first_row(self) -> bool:
        """Up leaves this page only when the oldest page is already shown."""
        if self.view == "files":
            return self.files_page.at_first_row()
        return self.stream.at_first_row()

    def has_items(self) -> bool:
        """A request in the stream is what Up, PgUp and Enter act on."""
        if self.view == "files":
            return True
        return bool(self.stream.rows())

    def back(self) -> bool:
        """Esc leaves the log: the viewer returns straight to the records."""
        if self.view == "files":
            if self.files_page.open_viewer:
                # One Esc leaves a log for the list of every log; the request
                # feed is not the default surface any more.
                self.show_files()
                return True
            if self.files_page.back():
                return True
            # Already on the list: let the shell climb to the tab row.
            return False
        return False

    def remove_selected(self) -> bool:
        if self.view == "files":
            return self.files_page.remove_selected()
        return False

    def selection_hint(self) -> str:
        """One line the page does not already show: the newest request.

        The masthead already names the state, model, address and quiet age, so
        a second copy is noise.  Here is the one thing it cannot fit: the last
        request's three numbers, or the honest sentence that there is none.
        """
        if self.view == "files":
            # The run's own tail is the live surface, not a file being read:
            # its hint is the run's state and request numbers, never
            # "reading ...log".
            if not (self.files_page.open_viewer and self._run_log_sig):
                return self.files_page.selection_hint()
        try:
            snap = self.service.snapshot()
        except Exception:  # noqa: BLE001 - a fake service has no snapshot
            return ""
        alive = getattr(snap, "pid", None) is not None
        state = str(getattr(snap, "state", "") or "").lower()
        model = str(getattr(snap, "model", "") or "the model")
        if alive or self.stream.rows():
            # The service's state is the run's word; a log phase is only a
            # fallback.  A ready run therefore never reads as "reading ...log".
            source = state if state in ("ready", "loading", "answered", "failed") else (
                str(getattr(snap, "phase", "") or state)
            )
            word = state_word(source)
            summary = self.stream.summary()
            newest = newest_summary(self.stream.rows())
            live = alive or state in ("ready", "loading", "prefill", "answering")
            parts = [f"serving {word}" if live else "stopped"]
            if summary.requests:
                parts.append(
                    f"{summary.requests:,} requests"
                    + (f"   newest: {newest}" if newest else "")
                )
            else:
                parts.append("no requests yet")
            try:
                parts.append(self.stream.paused_text())
            except Exception:  # noqa: BLE001 - the stream may not be mounted
                pass
            return "   ".join(part for part in parts if part)
        if state == "unloading":
            return f"stopping {model}; the card is being freed"
        if state == "failed" or self.last_error:
            reason = str(getattr(snap, "detail", "") or self.last_error or "").strip()
            return f"failed: {reason}" if reason else f"failed: {model}"
        return ""

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """Files keeps the Logs keys; x stops a live model from the shell."""
        if self.view == "files":
            key = str(event.key)
            if self._files_key(key):
                event.stop()
            elif self._own_key(key) and key not in ("S", "R", "o"):
                # The Files view owns the screen, but start, restart and the
                # endpoint stay available on the log surface.
                event.stop()
            return
        if event.key == "f" and self.view == "live":
            event.stop()
            self.action_follow_feed()
            return
        if event.key == "W":
            event.stop()
            self._toggle_wrap()
            return

    def _files_key(self, key: str) -> bool:
        """Run one Logs key inside the Files view; False leaves it alone.

        The keys come from the one Logs key map, not a second copy: a key
        added there works here without an edit.
        """
        page = self.files_page
        if key in ("escape", "backspace"):
            return self.back()
        if key == "enter":
            action = getattr(page, "action_open", None)
            if callable(action):
                action()
            opened = getattr(page.follower, "path", None)
            if opened is not None:
                self.last_message = f"opened {Path(opened).name}"
            return True
        for row in keymap.screen_keys("logs"):
            if row.key != key or not row.action:
                continue
            action = getattr(page, f"action_{row.action}", None)
            if not callable(action):
                return False
            action()
            return True
        return False

    def _own_key(self, key: str) -> bool:
        """True when the Server page itself binds ``key``."""
        return any(row.key == key for row in keymap.screen_keys("server"))

    # Only the keys the hosted Logs page also uses yield to it.  Start (S),
    # restart (R) and endpoint (o) keep working from the log surface.
    _LOG_SURFACE_ACTIONS = frozenset(
        {
            "open_run_log",
            "open_logs",
            "refresh",
            "wrap",
        }
    )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """The hosted Logs surface owns every key while it is on screen.

        This lets ``enter`` open the selected log from the list, ``l`` step to
        the next file, and ``f``/``W``/``r`` mean what the Logs page says they
        mean.  Global keys (``x`` stop, tab movement) still work.
        """
        if action == "close_log":
            return bool(
                self.view == "files"
                and getattr(self.files_page, "open_viewer", False)
            )
        if self.view == "files" and action in self._LOG_SURFACE_ACTIONS:
            return False
        return True

    def action_close_log(self) -> None:
        """Esc closes the open log, then the shell owns the next Esc."""
        if self.back():
            return
        try:
            self.app.action_back()
        except Exception:  # noqa: BLE001 - the app owns the fallback
            pass

    def _toggle_wrap(self) -> None:
        if self.view == "files":
            on = self.files_page.panel.toggle_wrap()
        elif self.stream.display:
            on = self.stream.toggle_wrap()
        else:
            self._show("no request row to wrap yet")
            return
        self._show("wrap on; long text reads in full" if on else "wrap off; long text is cut")

    # --- actions -------------------------------------------------------
    def action_start(self) -> None:
        note = getattr(self.app, "note_task", None)
        if callable(note):
            note("server")
        self.start()

    def action_stop(self) -> None:
        adopted = bool(getattr(self.service, "adopted", False))
        body = "The engine and the server on this PC stop. The model stays on disk."
        if adopted:
            body = (
                "This server was adopted from an earlier Lab: it is force-stopped, "
                "with no graceful drain. The model stays on disk."
            )
        self.app.push_screen(
            Dialog(
                "Stop the server?",
                body,
                confirm="Stop",
                cancel="Cancel",
            ),
            self._stop_answer,
        )

    def _stop_answer(self, answer: bool | None) -> None:
        if answer:
            # Ask for the cancel before the stop job is queued: the lane runs
            # one job at a time, so the event is what can reach a running start.
            request = getattr(self.service, "request_cancel", None)
            if callable(request):
                try:
                    request()
                except Exception:  # noqa: BLE001 - a fake service may not cancel
                    pass
            self.stop()

    def action_restart(self) -> None:
        self.app.push_screen(
            Dialog(
                "Restart the model?",
                "The server stops and starts again with the same run config.",
                confirm="Restart",
                cancel="Keep",
            ),
            self._restart_answer,
        )

    def _restart_answer(self, answer: bool | None) -> None:
        if answer:
            self.restart()

    def action_refresh(self) -> None:
        self.refresh_now()

    def action_check_health(self) -> None:
        self.check_health()

    def action_open_endpoint(self) -> None:
        self.open_endpoint()

    def action_open_logs(self) -> None:
        self.show_files()

    def action_wrap(self) -> None:
        """The key map's W: the page handler owns the one wrap toggle."""
        self._toggle_wrap()

    def action_open_run_log(self) -> None:
        self.open_run_log()

    def action_follow_feed(self) -> None:
        if self.view == "files":
            self.files_page.action_follow()
            return
        if not self.stream.display or not self.stream.rows():
            message = "no run to follow yet; start a model with S"
            self.last_message = message
            self._show(message)
            return
        if self.service.is_alive() is False:
            message = "the run is stopped; its requests are frozen"
            self.last_message = message
            self._show(message)
            return
        self.stream.toggle_follow()
        self.stream.render_feed(force=True, lines=self._lines_cache)
        self.reload()

    def action_feed_up(self) -> None:
        self.stream.scroll(1)

    def action_feed_down(self) -> None:
        self.stream.scroll(-1)

    def action_feed_page_up(self) -> None:
        self.stream.page(1)

    def action_feed_page_down(self) -> None:
        self.stream.page(-1)

    def action_feed_home(self) -> None:
        self.stream.home()

    def action_feed_end(self) -> None:
        self.stream.end()

    # --- work -----------------------------------------------------------
    def start(self, model=None) -> ActionResult:
        if self.busy_note:
            result = ActionResult(False, "a start is already running")
            self.last_message = result.message
            self._show(result.message, error=True)
            return result
        if self.service.is_alive():
            result = ActionResult(
                False, "the model is already running; press x to stop it first"
            )
            self.last_message = result.message
            self._show(result.message, error=True)
            return result
        self.last_health = ""
        return self._background(
            "loading the model ...", lambda: self._start_work(model), "server-start"
        )

    def _start_work(self, model) -> None:  # noqa: ANN001 - the page's model row
        try:
            result = self.service.start(model, on_line=self._stage_line_thread)
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            result = ActionResult(False, f"the start failed: {exc}")
        try:
            self.app.call_from_thread(self._record, result)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def _stage_line_thread(self, line: str) -> None:
        try:
            self.app.call_from_thread(self._stage_line, line)
        except Exception:  # noqa: BLE001 - a line must never stop the stage
            pass

    def _stage_line(self, line: str) -> None:
        try:
            # Paint from the cache; the read worker picks the new line up.
            self.reload(paint_only=True)
        except Exception:  # noqa: BLE001 - a line must never stop the stage
            pass

    def refresh_now(self) -> ActionResult:
        """Re-read the run, and take over a headless server the lab did not start.

        A server started outside the lab (a subagent, a shell) keeps the model
        loaded with no handle here.  The boot tick adopts it, but `r` must do
        the same check instead of only repainting: the port names the process
        and adopt() accepts only this lab's own serve/server.py.
        """
        adopt = getattr(self.service, "adopt", None)
        if callable(adopt):
            try:
                result = adopt()
            except Exception:  # noqa: BLE001 - a refresh key never fails on a probe
                result = None
            if getattr(result, "ok", False):
                self.last_message = str(
                    getattr(result, "message", "") or "took over the running server"
                )
                self.reload()
                return result
        self.last_message = "refreshed"
        self.reload()
        return ActionResult(True, "refreshed")

    def open_run_log(self) -> ActionResult:
        run_logs = getattr(self.app, "run_logs", True)
        if not run_logs:
            message = "run logs are off; turn them on in Settings with L"
            self.last_message = message
            self._show(message, error=True)
            return ActionResult(False, message)
        log = self.service.log_path()
        missing = log is None or not Path(log).is_file()
        if missing:
            if log is not None:
                where = str(log)
            else:
                lab = getattr(self.service, "lab", None)
                where = str(getattr(lab, "logs_dir", "the lab's logs folder"))
            message = f"all logs are shown; the run log appears at {where}"
            self.last_message = message
            self.show_files()
            self._show(message)
            return ActionResult(True, message)
        self.show_files()
        try:
            self.files_page.open_file(log)
        except Exception:  # noqa: BLE001 - the panel may not be mounted yet
            self.files_page.show_run(log)
        self.last_message = f"opened {log.name}"
        return ActionResult(True, f"opened {log.name}")

    def stop(self) -> ActionResult:
        return self._background("stopping the model ...", self._stop_work, "server-stop")

    def clear_failure(self) -> ActionResult:
        """x on a failed, stopped run: forget the failure, start nothing."""
        try:
            result = self.service.clear_failure()
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            result = ActionResult(False, f"the clear failed: {exc}")
        if result.ok:
            self.last_error = ""
            self.last_health = ""
            self.busy_note = ""
            self._last_line = ""
            self._last_line_at = None
        self._record(result)
        return result

    def _stop_work(self) -> None:
        try:
            result = self.service.stop()
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            result = ActionResult(False, f"the stop failed: {exc}")
        try:
            self.app.call_from_thread(self._record, result)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def restart(self) -> ActionResult:
        return self._background(
            "restarting the model ...", self._restart_work, "server-restart"
        )

    def _restart_work(self) -> None:
        try:
            result = self.service.restart()
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            result = ActionResult(False, f"the restart failed: {exc}")
        try:
            self.app.call_from_thread(self._record, result)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def check_health(self) -> ActionResult:
        if self.checking:
            result = ActionResult(False, "the health check is already running")
            self.last_message = result.message
            return result
        self.checking = True
        self.last_message = _CHECKING
        self.reload()
        self._show(_CHECKING)
        self.run_worker(
            self._health_work, thread=True, name="server-health", group="server-health"
        )
        return ActionResult(True, _CHECKING)

    def _health_work(self) -> None:
        health = None
        try:
            health = self.service.check_health()
        except Exception:  # noqa: BLE001 - a refused socket is a state, not a crash
            health = None
        try:
            self.app.call_from_thread(self._health_answer, health)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def _health_answer(self, health) -> None:  # noqa: ANN001 - a Health or None
        if health is None:
            port = int(getattr(self.service, "port", 0) or 0)
            where = f"127.0.0.1:{port}/health" if port else "/health"
            message = f"/health did not answer at {where}"
            self.last_health = f"failed  {message}"
            self._record(ActionResult(False, message))
            return
        if getattr(health, "ok", False):
            word = "ready"
        else:
            word = state_word(getattr(health, "state", "") or "failed")
        detail = str(getattr(health, "detail", "") or "").strip()
        self.last_health = f"{word}  {detail}" if detail and word == "failed" else word
        self._record(ActionResult(health.ok, health.detail, data=health))

    def open_endpoint(self) -> ActionResult:
        if not self.service.is_alive():
            message = "start a model first"
            self.last_message = message
            self._show(message, error=True)
            return ActionResult(False, message)
        url = f"http://127.0.0.1:{self.service.port}/"
        try:
            opened = webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001
            message = f"the browser did not open: {exc}"
            self._show(message, error=True)
            return ActionResult(False, message)
        if not opened:
            message = f"no browser answered for {url}"
            self._show(message, error=True)
            return ActionResult(False, message)
        self._show(f"opened {url}")
        return ActionResult(True, f"opened {url}")
