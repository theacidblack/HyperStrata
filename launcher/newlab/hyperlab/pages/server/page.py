"""Server page: one status line, then the model's own log.

With nothing loaded the page is the old page's four lines and nothing else:
``no model``, a blank line, ``No model is loaded.`` and the Launchers sentence.
A running model is the log: one status line names the state, the address, the
context and how long the engine has been quiet; the feed takes every remaining
row.  So the Server page and the Logs page show the same thing during a run.

Nothing on this page runs a probe, an HTTP GET, a sensor read or a stage on the
UI thread: the health check, a start, a stop and the port probe after a stop all
run on a worker and report back with one sentence.
"""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path
from typing import Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab import keymap
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog
from hyperlab.pages.base import LabPage
from hyperlab.pages.logs.page import LogsPage
from hyperlab.pages.logs.tail import LogFollower
from hyperlab.services.live import LiveFeed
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
    state_word,
)
from hyperlab.tokens import palette
from .line_view import clip
from .panels.feed.panel import FeedPanel
from .summary import (
    activity_text,
    context_text,
    load_percent,
    model_file_text,
)

_CHECKING = "checking /health ..."
_UNLOAD_PROBE_SECONDS = 0.5
_SEP = "  \u00b7  "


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
    }
    ServerPage #server-files-view {
        height: 1fr;
        width: 1fr;
    }
    ServerPage #server-state,
    ServerPage #server-reason,
    ServerPage #server-logging,
    ServerPage #server-empty,
    ServerPage #server-empty-note {
        height: auto;
        width: 1fr;
    }
    ServerPage #server-logging {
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
    BINDINGS = keymap.page_bindings("server")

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
        self.feed_panel = FeedPanel(self.service)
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
        self.view = "live"
        self.sampler = sampler
        self._clock = clock
        self.last_message = ""
        self.busy_note = ""
        self.checking = False
        self.last_error = ""
        self.last_health = ""
        self.last_heat: HeatSnapshot | None = None
        self._heat_busy = False
        self._heat_at = 0.0
        self._unload_probed_at = 0.0
        self._last_line = ""
        self._last_line_at: float | None = None
        self._frame = 0
        self._busy_timer = None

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
        with Vertical(id="server-body"):
            with Vertical(id="server-live"):
                yield Static("", id="server-state")
                yield Static("", id="server-reason")
                yield Static("", id="server-logging")
                yield Static("", id="server-health")
                with Vertical(id="server-empty-wrap"):
                    yield Static("", id="server-empty")
                    yield Static("", id="server-empty-note")
                yield Static("", id="server-actions")
                yield Static("", id="server-activity")
                yield self.feed_panel
            with Vertical(id="server-files"):
                yield self.files_page

    # --- view ----------------------------------------------------------
    def on_mount(self) -> None:
        self.view = "live"
        self._apply_view()

    def _apply_view(self) -> None:
        """Show exactly one view: the live tail or the log Files browser."""
        try:
            live = self.query_one("#server-live", Vertical)
            files = self.query_one("#server-files", Vertical)
            live.display = self.view == "live"
            files.display = self.view == "files"
        except Exception:  # noqa: BLE001 - first frame may precede compose
            pass

    def show_files(self) -> bool:
        """Open the Files view inside this page, not another tab."""
        self.view = "files"
        self._apply_view()
        self.files_page.reload()
        self.files_page.focus_if_visible()
        return True

    def show_live(self) -> bool:
        """Return to the live/frozen tail."""
        self.view = "live"
        self._apply_view()
        self.reload()
        self.focus_if_visible()
        return True

    def toggle_view(self) -> bool:
        return self.show_live() if self.view == "files" else self.show_files()

    # --- status --------------------------------------------------------
    @property
    def status(self) -> str:
        return f"SERVER {state_word(self.service.status_word()).upper()}"

    def on_unmount(self) -> None:
        self._stop_busy_tick()

    def _frame_tick(self) -> None:
        """One animation frame a second while a start or a stop runs.

        A pushed screen covers this page, and a covered page pays for no file
        IO; the frame still advances, so the strip resumes in step.
        """
        if not self.is_page_visible():
            return
        self._frame += 1
        self.reload()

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

    def _busy_strip(self, snap, alive: bool):  # noqa: ANN001 - a Snapshot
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
            found = load_percent(self.feed_panel.lines())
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

    def _paint_busy(self, snap, alive: bool, strip=None) -> bool:  # noqa: ANN001 - a Snapshot
        """Show the animated strip while a start or a stop runs."""
        if strip is None:
            strip = self._busy_strip(snap, alive)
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
        text = f"last engine line {int(age)} s ago"
        if age >= LINE_STALL_SECONDS:
            text += "   stalled"
        return text

    def reload(self) -> None:
        snap = self.service.snapshot()
        alive = snap.pid is not None
        phase = snap.phase or snap.state
        state = self.query_one("#server-state", Static)
        reason = self.query_one("#server-reason", Static)
        logging_line = self.query_one("#server-logging", Static)
        health_line = self.query_one("#server-health", Static)
        empty_wrap = self.query_one("#server-empty-wrap", Vertical)
        empty = self.query_one("#server-empty", Static)
        empty_note = self.query_one("#server-empty-note", Static)
        actions = self.query_one("#server-actions", Static)
        note = _CHECKING if self.checking else self.busy_note
        if alive:
            # The live log is the page.  One line says what runs and how long
            # the engine has been quiet; everything else is the feed.
            word = state_word(note or phase or "stopped")
            lines = self.feed_panel.lines()
            self._track_line(lines)
            self.feed.observe(lines, sample=True)
            self.feed_panel.set_live(True)
            # Keep the sensor read alive while the activity row is hidden, so
            # the next stopped view already has a value.
            self._heat()
            parts: list[tuple[str, str]] = [("word", word)]
            model = model_file_text(snap.run_file, snap.model)
            if model and model != "n/a":
                parts.append(("model", Path(model).name))
            context = context_text(snap.health.ctx, snap.run_file)
            if context and context != "n/a":
                parts.append(("ctx", f"ctx {context}"))
            if snap.port:
                parts.append(("endpoint", f"http://127.0.0.1:{snap.port}/"))
            health_text = self._health_text(snap)
            # Context is the normal second fact; a failed health answer keeps
            # its reason on the same line.
            if health_text and (
                not context or context == "n/a" or health_text.startswith("failed")
            ):
                parts.append(("health", health_text))
            if self.feed_panel.rows_back > 0:
                parts.append(("paused", f"paused {self.feed_panel.rows_back}"))
            age = self._line_age_text()
            if age:
                parts.append(("age", age))
            if self.feed_panel.rows_back <= 0:
                parts.append(("following", "following"))
            state.update(self._fit_parts(parts, self._room()))
            reason.update("")
            reason.display = False
            health_line.update("")
            health_line.display = False
            empty_wrap.display = False
            empty.display = False
            empty_note.display = False
            actions.display = False
            self.feed_panel.display = True
            self.feed_panel.render_feed(lines=lines)
        else:
            # A stopped run keeps the same tail on screen: the log is the
            # evidence, and it must not vanish when the process ends.
            lines: list[str] = []
            try:
                lines = self.feed_panel.lines()
            except Exception:  # noqa: BLE001 - a missing log is not a state
                lines = []
            has_log = bool(lines)
            self.feed_panel.set_live(False)
            busy_strip = self._busy_strip(snap, alive)
            failed = bool((snap.state == "failed" and snap.detail) or self.last_error)
            if snap.state == "unloading":
                word = "unloading"
            elif failed:
                word = "failed"
            elif snap.state == "stopped" and has_log:
                word = "stopped"
            else:
                word = ""
            if note:
                state.update(note)
            elif busy_strip is not None and not failed:
                # A start before its engine exists: the stage word, not the
                # never-started sentence.
                state.update(busy_strip[0])
            elif failed:
                state.update("failed")
            elif word == "stopped":
                state.update(self._frozen_line(snap))
            else:
                state.update("")
            detail = snap.detail if snap.state == "failed" else self.last_error
            if failed:
                code = getattr(snap, "exit_code", None)
                if code is not None:
                    detail = f"{detail}   exit code {code}" if detail else f"exit code {code}"
                reason.update(detail)
                reason.display = bool(detail)
                actions.update("S retry   k clear")
                actions.display = True
            else:
                reason.update("")
                reason.display = False
                actions.display = False
            # The one centred empty state is only for the never-ran case.
            show_empty = not has_log and not failed and busy_strip is None
            empty_wrap.display = show_empty
            empty.display = show_empty
            empty_note.display = show_empty
            if show_empty:
                empty.update("No model is running.")
                empty_note.update("Choose a model on Launchers; its log appears here.")
            health_line.update("")
            health_line.display = False
            self.feed_panel.display = has_log
            if has_log:
                self.feed_panel.render_feed(lines=lines)
        try:
            logging_line.update(self.service.logging_text())
        except Exception:  # noqa: BLE001 - a fake service may not carry the switches
            logging_line.update("logging is off")
        self._paint_busy(snap, alive)
        if snap.state == "unloading" and not alive:
            self._probe_unload()
        if self.view == "files":
            self.files_page.reload()

    def _frozen_line(self, snap) -> str:  # noqa: ANN001 - a Snapshot
        """One line over a stopped run's tail; the log below is the detail."""
        parts: list[tuple[str, str]] = [("word", "stopped")]
        model = model_file_text(snap.run_file, snap.model)
        if model and model != "n/a":
            parts.append(("model", Path(model).name))
        log = getattr(snap, "log_path", None)
        if log is not None:
            parts.append(("log", Path(log).name))
        parts.append(("files", "l logs"))
        return self._fit_parts(parts, self._room())

    def _room(self) -> int | None:
        """The width a fact block may use, or None before the first layout."""
        try:
            width = int(self.size.width)
        except Exception:  # noqa: BLE001 - not laid out yet
            return None
        return max(20, width - 3) if width > 0 else None

    def _fit_parts(
        self, parts: list[tuple[str, str]], room: int | None
    ) -> str:
        """Join the status facts, dropping the least important before cutting.

        At 80x24 the old line cut the clock and the stall word off the end, so
        the one signal that says "not stuck" was the first thing lost.  The
        age and a pause always survive; a file name, then a health reason,
        then the follow word, then the context go first.
        """
        kept = [(name, text) for name, text in parts if text]

        def line() -> str:
            return _SEP.join(text for _name, text in kept)

        if room:
            for drop in ("model", "health", "following", "ctx"):
                if len(line()) <= room:
                    break
                kept = [item for item in kept if item[0] != drop]
            value = line()
            return clip(value, room) if len(value) > room else value
        return line()

    def _retry_note(self, clear: bool = True) -> str:
        """The retry and clear keys, true for the level the keys are on."""
        opened = str(getattr(self.app, "focus_level", "page")) == "page"
        if opened:
            note = "Retry: press S."
            return f"{note}   Clear run: press K." if clear else note
        note = "Retry: press Enter to open this page, then S."
        if clear:
            note += "   Clear run: press K after that."
        return note

    def _health_text(self, snap) -> str:  # noqa: ANN001 - a Snapshot
        """The last /health answer, in the one shared state word."""
        if self.last_health:
            return self.last_health
        health = getattr(snap, "health", None)
        if health is None or getattr(health, "checked_at", None) is None:
            return ""
        detail = str(getattr(health, "detail", "") or "").strip()
        word = state_word(
            "ready" if getattr(health, "ok", False) else getattr(health, "state", "")
        )
        # A failed answer keeps its reason; every other state is one word.
        return f"{word}  {detail}" if detail and word == "failed" else word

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
        self.reload()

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
        self.run_worker(work, thread=True, name=name, group=name, exclusive=True)
        return ActionResult(True, note)

    # --- cursor hooks (K03) ---------------------------------------------
    def move_cursor(self, delta: int) -> bool:
        if self.view == "files":
            return self.files_page.move_cursor(delta)
        return self.feed_panel.scroll(-int(delta))

    def page_move(self, direction: int) -> bool:
        if self.view == "files":
            return self.files_page.page_move(direction)
        return self.feed_panel.page(-int(direction))

    def cursor_home(self) -> bool:
        if self.view == "files":
            return self.files_page.cursor_home()
        return self.feed_panel.home()

    def cursor_end(self) -> bool:
        if self.view == "files":
            return self.files_page.cursor_end()
        return self.feed_panel.end()

    def at_first_row(self) -> bool:
        """Up leaves this page only when the oldest page is already shown."""
        if self.view == "files":
            return self.files_page.at_first_row()
        return self.feed_panel.at_first_row()

    def back(self) -> bool:
        """Esc inside Files closes the viewer, then returns to the live tail."""
        if self.view == "files":
            if self.files_page.back():
                return True
            self.show_live()
            return True
        return False

    def remove_selected(self) -> bool:
        if self.view == "files":
            return self.files_page.remove_selected()
        return False

    def selection_hint(self) -> str:
        """One line the page does not already show: the newest feed row.

        The state row above the feed already names the phase, model, address
        and age, so a second copy there is noise.  A failure keeps its reason
        on one line, and the empty state repeats nothing because the page
        already says it.
        """
        if self.view == "files":
            return self.files_page.selection_hint()
        try:
            snap = self.service.snapshot()
        except Exception:  # noqa: BLE001 - a fake service has no snapshot
            return ""
        alive = getattr(snap, "pid", None) is not None
        state = str(getattr(snap, "state", "") or "").lower()
        model = str(getattr(snap, "model", "") or "the model")
        row = ""
        kind = ""
        try:
            view = self.feed_panel.window()
            if view:
                row = str(view[-1]).strip()
                kind = str(getattr(view[-1], "kind", "") or "").upper()
        except Exception:  # noqa: BLE001 - the feed may not be mounted
            row = ""
            kind = ""
        if alive:
            newest = f"{kind} {row}".strip() if row else ""
            parts = [f"last line: {newest}" if newest else ""]
            try:
                parts.append(self.feed_panel.paused_text())
            except Exception:  # noqa: BLE001 - the feed may not be mounted
                pass
            return "   ".join(part for part in parts if part)
        if state == "unloading":
            return f"stopping {model}; the card is being freed"
        if state == "failed" or self.last_error:
            reason = str(getattr(snap, "detail", "") or self.last_error or "").strip()
            return f"failed: {reason}" if reason else f"failed: {model}"
        return ""

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """Files keeps the Logs keys; k stops a live model."""
        if self.view == "files" and self._files_key(str(event.key)):
            event.stop()
            return
        if event.key == "W":
            event.stop()
            self._toggle_wrap()
            return
        if event.key == "k":
            event.stop()
            if self._failed_and_stopped():
                self.clear_failure()
            else:
                self.action_stop()

    def _files_key(self, key: str) -> bool:
        """Run one Logs key inside the Files view; False leaves it alone."""
        page = self.files_page
        if key in ("escape", "backspace"):
            self.back()
            return True
        actions = {
            "enter": page.action_open,
            "slash": page.action_search,
            "v": page.action_level,
            "f": page.action_follow,
            "n": page.action_next_match,
            "p": page.action_previous_match,
            "h": page.action_previous_file,
            "l": page.action_next_file,
            "r": page.action_reload_log,
            "y": page.action_copy,
            "e": page.action_export,
            "delete": page.action_remove,
            "c": page.action_clear,
            "W": page.action_wrap,
        }
        action = actions.get(key)
        if action is None:
            return False
        action()
        return True

    def _toggle_wrap(self) -> None:
        if self.view == "files":
            on = self.files_page.panel.toggle_wrap()
        elif self.feed_panel.display:
            on = self.feed_panel.toggle_wrap()
        else:
            self._show("no log to wrap yet")
            return
        self._show("wrap on; long lines read in full" if on else "wrap off; long lines are cut")

    def _failed_and_stopped(self) -> bool:
        try:
            snap = self.service.snapshot()
        except Exception:  # noqa: BLE001 - a fake service has no snapshot
            return False
        return getattr(snap, "pid", None) is None and (
            str(getattr(snap, "state", "")) == "failed" or bool(self.last_error)
        )

    # --- actions -------------------------------------------------------
    def action_start(self) -> None:
        note = getattr(self.app, "note_task", None)
        if callable(note):
            note("server")
        self.start()

    def action_stop(self) -> None:
        self.app.push_screen(
            Dialog(
                "Stop the server?",
                "The engine and the server on this PC stop. The model stays on disk.",
                confirm="Stop",
                cancel="Cancel",
            ),
            self._stop_answer,
        )

    def _stop_answer(self, answer: bool | None) -> None:
        if answer:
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

    def action_open_run_log(self) -> None:
        self.open_run_log()

    def action_follow_feed(self) -> None:
        if self.view == "files":
            self.files_page.action_follow()
            return
        if not self.feed_panel.display:
            message = "no run to follow yet; start a model with S"
            self.last_message = message
            self._show(message)
            return
        if self.service.is_alive() is False:
            message = "the run is stopped; its log is frozen"
            self.last_message = message
            self._show(message)
            return
        self.feed_panel.toggle_follow()
        self.feed_panel.render_feed(force=True)
        self.reload()

    def action_feed_up(self) -> None:
        self.feed_panel.scroll(1)

    def action_feed_down(self) -> None:
        self.feed_panel.scroll(-1)

    def action_feed_page_up(self) -> None:
        self.feed_panel.page(1)

    def action_feed_page_down(self) -> None:
        self.feed_panel.page(-1)

    def action_feed_home(self) -> None:
        self.feed_panel.home()

    def action_feed_end(self) -> None:
        self.feed_panel.end()

    # --- work -----------------------------------------------------------
    def start(self, model=None) -> ActionResult:
        if self.busy_note:
            result = ActionResult(False, "a start is already running")
            self.last_message = result.message
            self._show(result.message, error=True)
            return result
        if self.service.is_alive():
            result = ActionResult(
                False, "the model is already running; press X to stop it first"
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
            self.feed_panel.render_feed()
        except Exception:  # noqa: BLE001 - a line must never stop the stage
            pass

    def refresh_now(self) -> ActionResult:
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
            message = f"the run log appears at {where} once the model starts"
            self.last_message = message
            self.reload()
            self._show(message, error=True)
            return ActionResult(False, message)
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
        """X on a failed, stopped run: forget the failure, start nothing."""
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
