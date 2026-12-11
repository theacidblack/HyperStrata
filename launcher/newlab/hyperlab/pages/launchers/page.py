"""Launchers page: one row per model, its run state, and the live numbers.

One action starts the selected model: Enter.  The lab fills the tokenizer pack,
the port and the run config itself and says what it chose, so there is no
question to answer first.  The start runs on a worker and the load view is
pushed at once; the view closes itself when the server is ready or has failed,
and the page is ready to try again.

x, the shell key, stops the server after one question, because a running
model is worth one.
B opens the selected run; E, C, Y and N hand the row to the Models page, as the
old lab did.  Del asks once and then removes the row; the launcher list is
backed up and the model file stays on disk.  The right panel reads the engine's
own lines and the sensors once a second, only while this page is visible.
"""

from __future__ import annotations

from pathlib import Path

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.timer import Timer
from textual.widgets import Static
from textual.worker import WorkerState

from hyperlab import catalog
from hyperlab.actions import ActionResult
from hyperlab.components import Dialog, PageHeader, PanelGrid, TextDialog
from hyperlab.pages.base import LabPage
from hyperlab.pages.task.load import LoadScreen
from hyperlab.services.live import SAMPLE_SECONDS, LiveFeed
from hyperlab.services.sensors import HeatSampler, get_sampler
from hyperlab.services.server import ServerService, get_service
from .panels.launcher_list.panel import LauncherListPanel
from .panels.live.panel import LivePanel
from .rows import (
    LauncherRow,
    build_rows,
    draft_word as _draft_word,
    short_context as _short_context,
)

NARROW_COLUMNS = 100

# A row the engine cannot load: Enter opens its editor instead of a server.
BLOCKED_STATES = ("missing file", "not ready")


def _profile_line(lines) -> str:  # noqa: ANN001 - the run feed's own lines
    """The newest profile line in a feed already read on a worker.

    '' when the feed is empty so the panel can still read its own file on an
    explicit reload; the one-second tick never touches the disk.
    """
    for line in reversed(list(lines)):
        text = str(line).strip()
        if text and "profile" in text.lower():
            return text
    return ""


class LaunchersPage(LabPage):
    PAGE_NAME = "Launchers"
    DEFAULT_CSS = """
    LaunchersPage .page-head {
        height: 1;
        margin-bottom: $space-1;
    }
    /* PanelGrid owns the panels-per-row count; the page only says that the
       pair fills the page and that the detail folds under the list when
       narrow. */
    LaunchersPage .launcher-grid {
        height: 1fr;
    }
    LaunchersPage.-narrow .launcher-grid {
        /* The list keeps the height; the detail folds to one summary row. */
        grid-rows: 1fr auto;
        grid-gutter: $space-1;
    }
    LaunchersPage LauncherListPanel,
    LaunchersPage LivePanel {
        height: 1fr;
        min-height: 0;
    }
    LaunchersPage.-narrow LivePanel {
        height: auto;
        min-height: 1;
    }
    LaunchersPage.-narrow LivePanel #live-body {
        height: auto;
        min-height: 1;
    }
    LaunchersPage .page-hints {
        height: 1;
        color: $on-surface-variant;
    }
    """
    BINDINGS = [
        Binding("enter", "run", "Run"),
        Binding("b", "task_view", "Task view"),
        Binding("o", "refresh", "Refresh"),
        Binding("e", "edit", "Edit"),
        Binding("R", "rename", "Rename"),
        Binding("c", "context", "Context"),
        Binding("t", "presets", "Presets"),
        Binding("y", "copy", "Copy"),
        Binding("n", "new", "New"),
        Binding("ctrl+r", "restore", "Restore"),
        Binding("up", "cursor_up", "Up"),
        Binding("down", "cursor_down", "Down"),
        Binding("home", "first", "First"),
        Binding("end", "last", "Last"),
        Binding("pageup", "page_up", "Page up"),
        Binding("pagedown", "page_down", "Page down"),
    ]
    def __init__(
        self,
        service: ServerService | None = None,
        sampler: HeatSampler | None = None,
        feed: LiveFeed | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.can_focus = True
        self.service = service or get_service()
        self.sampler = sampler or get_sampler()
        self.feed = feed or LiveFeed()
        self.list_panel = LauncherListPanel()
        self.live_panel = LivePanel()
        self.rows: list[LauncherRow] = []
        self.selected_index = 0
        self.last_message = ""
        self._pending_remove: LauncherRow | None = None
        self._pending_restore: tuple[LauncherRow, dict] | None = None
        self._pending_start: LauncherRow | None = None
        self._load_screen: LoadScreen | None = None
        self._timer: Timer | None = None
        # The one-second tick paints a cache.  A worker reads the logs and the
        # catalog; the UI thread never touches the disk for them (V-MOD-20).
        self._tick_busy = False
        self._tick_profile: str | None = None

    def compose(self) -> ComposeResult:
        yield PageHeader("launchers")
        yield Static("", id="launchers-note", classes="subtitle")
        with PanelGrid(classes="launcher-grid"):
            yield self.list_panel
            yield self.live_panel

    @property
    def status(self) -> str:
        return f"LAUNCHERS {self.service.status_word()}"

    # --- visibility ----------------------------------------------------
    def on_mount(self) -> None:
        self._apply_width()
        if self.is_page_visible():
            self._start_timer()
        self.call_after_refresh(self.focus_if_visible)

    def on_show(self, event: events.Show) -> None:
        self._start_timer()
        self.focus_if_visible()
        # The page owns Enter and the launcher keys; a hidden settings row must
        # never keep focus when this page appears.  Only once the user has
        # entered the page, though: a tab switch leaves the tab row in charge.
        self.call_after_refresh(self._take_page_focus)

    def _take_page_focus(self) -> None:
        if str(getattr(self.app, "focus_level", "page")) != "page":
            return
        if not self.is_page_visible():
            return
        try:
            self.focus()
        except Exception:  # noqa: BLE001 - focus is best effort
            pass

    def on_hide(self, event: events.Hide) -> None:
        self._stop_timer()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self._apply_width()
        self.call_after_refresh(self._paint)

    def _apply_width(self) -> None:
        narrow = self.size.width < NARROW_COLUMNS
        self.set_class(narrow, "-narrow")
        # Two panels, two columns (one when the detail folds under the list).
        # The width-class grid can open a third column on a wide screen; this
        # page owns how many panels it has, so it fixes the count inline.
        # The list takes the larger share: its title column is the row's
        # identity, and an even split (plus the PICS column) left a long
        # launcher name two cells short of fitting at 120 columns.
        try:
            grid = self.query_one(".launcher-grid", PanelGrid)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        grid.styles.grid_size_columns = 1 if narrow else 2
        grid.styles.grid_columns = "1fr" if narrow else "57fr 43fr"

    def _start_timer(self) -> None:
        if not self.is_page_visible():
            self._stop_timer()
            return
        if self._timer is None:
            self._timer = self.set_interval(
                SAMPLE_SECONDS, self._tick, name="launchers-live"
            )
        # Paint the page now and read the sensors after the frame.  The sensor
        # read starts nvidia-smi, which must never block the tab from opening.
        self.call_after_refresh(self._tick)

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        if not self.is_page_visible():
            self._stop_timer()
            return
        # nvidia-smi takes up to half a second.  With no model there is nothing
        # to measure, so keep the last snapshot and skip the subprocess.
        alive = False
        try:
            alive = bool(self.service.is_alive())
        except Exception:  # noqa: BLE001 - a fake service has no process
            alive = False
        if alive:
            # The read starts nvidia-smi; keep it off the UI thread and let
            # the next tick paint the sample.
            try:
                self.run_worker(
                    self.sampler.sample,
                    thread=True,
                    exclusive=True,
                    group="launchers-heat",
                )
            except Exception:  # noqa: BLE001 - no worker in a bare test
                pass
        self._tick_read(alive)

    def _tick_read(self, alive: bool) -> None:
        """Read the feed and the catalog on a worker; the tick only paints."""
        if self._tick_busy:
            return
        self._tick_busy = True
        service = self.service

        def work():
            try:
                lines = service.feed_lines()
            except Exception:  # noqa: BLE001 - a log read must never stop the page
                lines = []
            try:
                rows = build_rows(service)
            except Exception:  # noqa: BLE001 - the page keeps its last list
                rows = None
            try:
                snapshot = service.snapshot()
            except Exception:  # noqa: BLE001 - a fake service may have none
                snapshot = None
            return lines, rows, snapshot

        try:
            self.run_worker(
                work,
                thread=True,
                name="launchers-tick",
                group="launchers-tick",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no worker in a bare test
            self._tick_busy = False

    def _tick_ready(self, result) -> None:  # noqa: ANN001 - (lines, rows, snapshot)
        self._tick_busy = False
        lines, rows, snapshot = result
        self.feed.observe(lines, sample=bool(getattr(snapshot, "alive", False)))
        self._tick_profile = _profile_line(lines)
        if rows is None or snapshot is None:
            # A failed read keeps the last painted list; never fall back to
            # reading the disk on the UI thread.
            return
        self._paint(rows=rows, snapshot=snapshot)

    # --- data ----------------------------------------------------------
    def _read(self, sample: bool = False) -> None:
        try:
            lines = self.service.feed_lines()
        except Exception:  # noqa: BLE001 - a log read must never stop the page
            lines = []
        self.feed.observe(lines, sample=sample)

    def reload(self) -> None:
        super().reload()
        # An explicit reload reads the files; the tick's cached profile is only
        # for the tick that produced it.
        self._tick_profile = None
        self._read()
        self._paint()

    def _paint(self, rows=None, snapshot=None) -> None:  # noqa: ANN001 - cached values
        if rows is None:
            try:
                rows = build_rows(self.service)
            except Exception as exc:  # noqa: BLE001 - a list read never blanks the page
                note = f"the launcher list could not be read: {exc}"
                self.rows = []
                self.selected_index = 0
                try:
                    self.list_panel.set_rows([], 0, note)
                    self.query_one("#launchers-note", Static).update(note)
                except Exception:  # noqa: BLE001 - not mounted yet
                    pass
                return
        self.rows = rows
        if not self.rows:
            self.selected_index = 0
        else:
            self.selected_index = max(0, min(self.selected_index, len(self.rows) - 1))
        self.list_panel.set_rows(self.rows, self.selected_index, self._note())
        if snapshot is None:
            snapshot = self.service.snapshot()
        selected = self.rows[self.selected_index] if self.rows else None
        self.live_panel.compact = self.size.width < NARROW_COLUMNS
        self.live_panel.set_state(
            self.feed.reading,
            snapshot,
            self.feed.samples("decode"),
            self.sampler.snapshot,
            engine_file=getattr(getattr(self.service, "lab", None), "engine_file", None),
            model=(selected.model if selected is not None else None),
            logs_dir=self._logs_dir(),
            elapsed=self._elapsed(),
            row=selected,
            profile_text=self._tick_profile,
        )
        try:
            self.query_one("#launchers-note", Static).update(self._note())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass
        self._tell_hint()

    def selection_hint(self) -> str:
        """One line of run facts the list cannot show: context, KV, pictures,
        drafter and tuning.  The row itself already names the model and state,
        and the list panel already prints the reason when there is one."""
        if not self.rows:
            return ""
        row = self.rows[self.selected_index]
        model = row.model
        facts: list[str] = []
        ctx = str(model.get("ctx") or "").strip()
        if ctx:
            facts.append(f"ctx {_short_context(ctx)}")
        kv = str(model.get("kv") or "").strip()
        if kv:
            facts.append(f"kv {kv}")
        mmproj = str(model.get("mmproj") or "")
        vision = model.get("vision")
        if isinstance(vision, str):
            vision = vision.strip().lower() in ("on", "true", "1", "yes")
        facts.append(
            "pictures on"
            if (mmproj and vision)
            else ("pictures off" if mmproj else "no pictures")
        )
        facts.append(_draft_word(model))
        preset = str(model.get("preset") or "").strip()
        if preset:
            facts.append(f"preset {preset}")
        for label, key in (
            ("batch", "batch"),
            ("window", "window"),
            ("tail skip", "tail_skip"),
            ("ngram match", "ngram_match"),
            ("temp", "temp"),
        ):
            value = str(model.get(key) or "").strip()
            if value:
                facts.append(f"{label} {value}")
        return "   ".join(facts)

    def has_items(self) -> bool:
        """True while Enter can run the selected row.

        A row the engine cannot load is not a run: Enter opens its editor
        instead.  The footer must not promise ``run`` for that row, so the
        blocked selection reports no runnable item and the legend names the
        editor key instead.  The reason under the row still says Enter edits.
        """
        row = self.selected_row()
        return bool(row) and row.state not in BLOCKED_STATES

    def _tell_hint(self) -> None:
        setter = getattr(self.app, "set_selection_hint", None)
        if callable(setter):
            setter(self.selection_hint())

    def _logs_dir(self) -> Path | None:
        try:
            return Path(self.service.lab.logs_dir)
        except Exception:  # noqa: BLE001 - no lab path in a bare test
            return None

    def _elapsed(self) -> str:
        """How long the run has been up, from the service's own clock."""
        started = getattr(self.service, "started_text", None)
        if not callable(started):
            return ""
        try:
            text = str(started() or "")
        except Exception:  # noqa: BLE001 - a clock is never worth a crash
            return ""
        return "" if text in ("", "--") else text

    def _note(self) -> str:
        if not self.rows:
            # The empty panel carries the full instruction; a short note here
            # would hide it.
            return ""
        if self.last_message:
            return self.last_message
        ok = sum(1 for row in self.rows if row.file_ok)
        return f"{ok} of {len(self.rows)} files ok"

    def _message(self, ok: bool, message: str) -> ActionResult:
        self.last_message = message
        self._paint()
        return ActionResult(ok, message)

    def _announce(self, result: ActionResult) -> None:
        """Say the result on the one status line as well as the note."""
        show = getattr(self.app, "show_toast", None)
        if callable(show):
            try:
                show(result.message, error=not result.ok)
            except Exception:  # noqa: BLE001 - the note line already holds it
                pass

    # --- selection -----------------------------------------------------
    @property
    def selected_index(self) -> int:
        """The one cursor.  The panel is a view and never owns it."""
        return self._selected_index

    @selected_index.setter
    def selected_index(self, value: int) -> None:
        try:
            index = int(value)
        except (TypeError, ValueError):
            index = 0
        self._selected_index = max(0, min(index, max(0, len(self.rows) - 1)))

    def selected_row(self) -> LauncherRow | None:
        if not self.rows or not 0 <= self._selected_index < len(self.rows):
            return None
        return self.rows[self._selected_index]

    def at_first_row(self) -> bool:
        return not self.rows or self.selected_index <= 0

    def _move(self, delta: int) -> ActionResult:
        if not self.rows:
            return ActionResult(False, "no launcher to move to")
        self.selected_index = max(
            0, min(self.selected_index + int(delta), len(self.rows) - 1)
        )
        self.list_panel.set_rows(self.rows, self.selected_index, self._note())
        return ActionResult(True, self.rows[self.selected_index].title)

    def _page(self) -> int:
        return self.list_panel.page_size

    def move_cursor(self, delta: int) -> bool:
        """W/S and the arrows move the list; the shell calls this hook."""
        if not self.rows:
            return False
        self._move(delta)
        self._paint()
        return True

    def page_move(self, direction: int) -> bool:
        if not self.rows:
            return False
        self._move(int(direction) * self._page())
        self._paint()
        return True

    def cursor_home(self) -> bool:
        if not self.rows:
            return False
        self.selected_index = 0
        self._paint()
        return True

    def cursor_end(self) -> bool:
        if not self.rows:
            return False
        self.selected_index = len(self.rows) - 1
        self._paint()
        return True

    def back(self) -> bool:
        """Nothing to close inside Launchers: the shell takes Esc a level up."""
        return False

    # --- actions -------------------------------------------------------
    def action_run(self) -> None:
        # Enter is the engage key first: on the tab row it opens this page and
        # stops there, and the next Enter runs the selected launcher.  A bare
        # test app has no gearbox, so it keeps the one-press behaviour.
        if str(getattr(self.app, "focus_level", "page")) != "page":
            setter = getattr(self.app, "set_level", None)
            if callable(setter):
                try:
                    setter("page")
                except Exception:  # noqa: BLE001 - a page never needs a shell
                    pass
            return
        self.run_selected()

    def action_stop(self) -> None:
        self.stop_selected()

    def action_task_view(self) -> None:
        self.open_task()

    def action_refresh(self) -> None:
        self.refresh_list()

    def action_edit(self) -> None:
        self.edit_selected()

    def action_rename(self) -> None:
        self.rename_selected()

    def action_restore(self) -> None:
        self.restore_selected()

    def action_context(self) -> None:
        self.context_selected()

    def action_copy(self) -> None:
        self.copy_selected()

    def action_new(self) -> None:
        self.new_launcher()

    def action_cursor_up(self) -> None:
        # The shell owns the ladder: Up at the first row returns to the tab
        # row, one level down, never a silent clamp inside the page.
        up = getattr(self.app, "action_cursor_up", None)
        if callable(up):
            up()
            return
        self.move_cursor(-1)

    def action_cursor_down(self) -> None:
        self.move_cursor(1)

    def action_first(self) -> None:
        self.cursor_home()

    def action_last(self) -> None:
        self.cursor_end()

    def action_page_up(self) -> None:
        self.page_move(-1)

    def action_page_down(self) -> None:
        self.page_move(1)

    # --- mouse ---------------------------------------------------------
    def on_launcher_list_panel_row_picked(
        self, message: LauncherListPanel.RowPicked
    ) -> None:
        """A click selects; a double click is the Enter key."""
        if not 0 <= int(message.index) < len(self.rows):
            return
        self.selected_index = int(message.index)
        self.list_panel.set_rows(self.rows, self.selected_index, self._note())
        self._paint()
        if message.activated:
            self.run_selected()

    # --- the verbs -----------------------------------------------------
    def run_selected(self) -> ActionResult:
        row = self.selected_row()
        if row is None:
            if not self.rows:
                show = getattr(self.app, "action_show_page", None)
                if callable(show):
                    show("models")
                return self._message(
                    False,
                    "no launcher yet; press n to make one from a model on the Models page",
                )
            return self._message(False, "no launcher is selected")
        if row.running:
            # A running row returns to its run instead of starting a second.
            return self.open_task()
        if row.state in BLOCKED_STATES:
            # Legacy: a row the engine cannot load opens its editor.
            return self.edit_selected()
        return self._begin_start(row)

    def _memory_note(self, row: LauncherRow) -> str:
        """The service's RAM sentence for this row, or "" when it fits."""
        note = getattr(self.service, "memory_note", None)
        if not callable(note):
            return ""
        try:
            return str(note(row.model) or "")
        except Exception:  # noqa: BLE001 - an unknown RAM is no warning
            return ""

    def _begin_start(self, row: LauncherRow, memory_ok: bool = False) -> ActionResult:
        """Ask about RAM, then about replacing a live model, then start."""
        note = "" if memory_ok else self._memory_note(row)
        if note:
            self._pending_start = row
            self.app.push_screen(
                Dialog(
                    f"Start {row.title}?",
                    note[0].upper() + note[1:] + ".",
                    confirm="Start",
                    cancel="Cancel",
                ),
                self._memory_answer,
            )
            return ActionResult(True, f"confirm starting {row.title}")
        running = self._current_run()
        if running and self._is_alive() and running != row.title:
            self._pending_start = row
            self.app.push_screen(
                Dialog(
                    f"Stop {running} and start {row.title}?",
                    confirm="Stop and start",
                    cancel="Cancel",
                ),
                self._replace_answer,
            )
            return ActionResult(True, f"confirm starting {row.title}")
        self._start_row(row, confirm=memory_ok)
        return ActionResult(True, f"starting {row.title}")

    def _memory_answer(self, answer: bool | None) -> None:
        row = self._pending_start
        self._pending_start = None
        if not answer or row is None:
            return
        self._begin_start(row, memory_ok=True)

    def _replace_answer(self, answer: bool | None) -> None:
        row = self._pending_start
        self._pending_start = None
        if not answer or row is None:
            return
        self._start_row(row, confirm=True)

    def _start_row(self, row: LauncherRow, confirm: bool = False) -> None:
        # The old lab ended a launch on the Server page: its state line and the
        # run's own log, with every page still usable.  B brings this tab back.
        note = getattr(self.app, "note_task", None)
        if callable(note):
            try:
                note("server")
            except Exception:  # noqa: BLE001 - a bare test app has no task note
                pass
        land = getattr(self.app, "land_on_page", None)
        if callable(land):
            try:
                land("server")
            except Exception:  # noqa: BLE001 - the shell may be a stub
                pass
        self._run_start(row, confirm=confirm)

    def _push_load(self, row: LauncherRow) -> LoadScreen | None:
        push = getattr(self.app, "push_page", None)
        if not callable(push):
            return None
        existing = self._load_on_stack()
        if existing is not None:
            self._load_screen = existing
            return existing
        try:
            screen = LoadScreen.for_launch(self.service, row.model, row.title)
            push(screen)
        except Exception:  # noqa: BLE001 - a missing overlay never stops a start
            return None
        self._load_screen = screen
        return screen

    def _load_on_stack(self) -> LoadScreen | None:
        for screen in self.app.screen_stack[1:]:
            page = getattr(screen, "page", None)
            if isinstance(page, LoadScreen):
                return page
        return None

    def _is_alive(self) -> bool:
        try:
            return bool(self.service.is_alive())
        except Exception:  # noqa: BLE001 - a dead service is not running
            return False

    def _run_start(self, row: LauncherRow, confirm: bool = False) -> None:
        model = dict(row.model)

        def call():
            # Legacy: the lab swaps its own server in one action.  A foreign
            # port holder is still refused by the service's own check.
            if self._is_alive():
                stopped = self.service.stop()
                if not stopped.ok:
                    return stopped
            return self.service.start(model, confirm=confirm)

        try:
            self.run_worker(
                call,
                thread=True,
                name="launch",
                group="launch",
                exclusive=True,
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no loop, no worker: start here
            try:
                self._launched(call())
            except Exception as inner:  # noqa: BLE001 - one sentence, no traceback
                self._launched(ActionResult(False, f"the start did not run: {inner}"))

    def on_worker_state_changed(self, event) -> None:  # noqa: ANN001 - Textual event
        name = str(getattr(event.worker, "name", ""))
        if name == "launchers-tick":
            if event.state is WorkerState.SUCCESS and event.worker.result is not None:
                self._tick_ready(event.worker.result)
            else:
                self._tick_busy = False
            return
        if name != "launch":
            return
        if event.state is WorkerState.SUCCESS and event.worker.result is not None:
            self._launched(event.worker.result)
        elif event.state is WorkerState.ERROR:
            self._launched(
                ActionResult(False, f"the start did not run: {event.worker.error}")
            )

    def _launched(self, result: ActionResult) -> None:
        message = self._chosen(result) if result.ok else str(result.message)
        self._message(result.ok, message)
        self._announce(ActionResult(result.ok, message))
        self.reload()
        if result.ok:
            return
        screen = self._load_screen
        self._load_screen = None
        fail = getattr(screen, "fail", None)
        if callable(fail):
            try:
                fail(str(result.message))
            except Exception:  # noqa: BLE001 - the sentence already reached the note
                pass

    def _chosen(self, result: ActionResult) -> str:
        """The sentence names what the lab chose on the user's behalf."""
        run = getattr(getattr(result, "data", None), "run_file", None)
        if run is None:
            return str(result.message)
        return f"{result.message}; run config {Path(run).name}"

    def _current_run(self) -> str:
        try:
            if not self.service.is_alive():
                return ""
            return str(self.service.model_name or "")
        except Exception:  # noqa: BLE001 - a fake service has no name
            return ""

    def stop_selected(self) -> ActionResult:
        # x, the shell key, is the one offload key: it asks first, even when
        # the last start failed and no process is left, so a stuck port can be
        # cleared.
        alive = self._is_alive()
        self.app.push_screen(
            Dialog(
                "Unload the model?" if alive else "Clear the failed run?",
                "The engine and the server on this PC stop. The model stays on disk."
                if alive
                else "No server is running now; this clears the failed run's state.",
                confirm="Unload" if alive else "Clear",
                cancel="Cancel",
            ),
            self._stop_answer,
        )
        return ActionResult(True, "confirm the stop")

    def _stop_answer(self, answer: bool | None) -> None:
        if not answer:
            return
        try:
            result = self.service.stop()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            result = ActionResult(False, f"the stop failed: {exc}")
        self._message(result.ok, result.message)
        self._announce(result)
        self.reload()

    def refresh_list(self) -> ActionResult:
        self.last_message = "refreshed"
        self.reload()
        return ActionResult(True, "refreshed")

    def open_task(self) -> ActionResult:
        """B: the run's live view when it runs, else its run log."""
        row = self.selected_row()
        if row is None:
            return self._message(False, "no launcher is selected")
        running = bool(row.running)
        if running:
            screen = self._push_load(row)
            if screen is not None:
                return self._message(True, f"showing {row.title}'s run")
        log = self._run_log(row)
        if log is None:
            return self._message(False, f"no run log yet for {row.title}")
        show = getattr(self.app, "action_show_page", None)
        if callable(show):
            show("logs")
        try:
            page = self.app.query_one("#page-logs")
            opener = getattr(page, "open_file", None)
            if callable(opener):
                opener(log)
        except Exception:  # noqa: BLE001 - the page may not be mounted yet
            pass
        return self._message(True, f"opened {log.name}")

    def _run_log(self, row: LauncherRow) -> Path | None:
        folder = self._logs_dir()
        if folder is None:
            folder = Path(catalog.paths().logs_dir)
        log = folder / f"{row.id}.log"
        return log if log.is_file() else None

    # --- remove --------------------------------------------------------
    def remove_selected(self) -> bool:
        row = self.selected_row()
        if row is None:
            return bool(self._message(False, "this screen has nothing to remove"))
        if row.running:
            return bool(self._message(False, f"stop {row.title} first: it is running"))
        self._pending_remove = row
        self.app.push_screen(
            Dialog(
                f"Remove {row.title}?",
                "The model file stays on disk. The launcher row is removed.",
                confirm="Remove",
                cancel="Keep",
            ),
            self._remove_answer,
        )
        return True

    def action_remove(self) -> None:
        self.remove_selected()

    def _remove_answer(self, answer: bool | None) -> None:
        row = self._pending_remove
        self._pending_remove = None
        if not answer or row is None:
            return
        lab = getattr(self.service, "lab", None)
        try:
            removed = catalog.remove_model(row.id, lab)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            self._message(False, f"the launcher was not removed: {exc}")
            return
        if not removed:
            self._message(False, f"no model with id {row.id}")
            return
        self.selected_index = max(0, self.selected_index)
        self._message(
            True,
            f"removed {row.title}; the launcher list is backed up and the model "
            "file stays on disk",
        )

    # --- the Models page owns the editor, the copy and the context -----
    def _delegate(self, method: str, row: LauncherRow | None) -> ActionResult:
        try:
            page = self.app.query_one("#page-models")
        except Exception:  # noqa: BLE001 - a bare test has no Models page
            page = None
        if page is None:
            return self._message(False, "open the Models page to change a launcher")
        if row is not None:
            select = getattr(page, "select", None)
            if callable(select):
                try:
                    select(row.id)
                except Exception:  # noqa: BLE001 - the row may be gone
                    pass
        func = getattr(page, method, None)
        if not callable(func):
            return self._message(False, f"the Models page has no {method}")
        show = getattr(self.app, "action_show_page", None)
        if callable(show):
            show("models")
        try:
            # The editor opens on one named row; the other verbs act on the
            # Models page's own selection, which ``select`` has just moved.
            if method == "open_editor" and row is not None:
                func(row.id)
            else:
                func()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            return self._message(False, f"the Models page refused: {exc}")
        return ActionResult(True, f"{method} on the Models page")

    def _selected_or_empty(self) -> LauncherRow | None:
        row = self.selected_row()
        if row is None:
            self._message(False, "no launcher is selected")
        return row

    def edit_selected(self) -> ActionResult:
        row = self._selected_or_empty()
        if row is None:
            return ActionResult(False, "no launcher is selected")
        return self._delegate("open_editor", row)

    def context_selected(self) -> ActionResult:
        row = self._selected_or_empty()
        if row is None:
            return ActionResult(False, "no launcher is selected")
        return self._delegate("action_context", row)

    def action_presets(self) -> None:
        self.open_presets()

    def open_presets(self) -> ActionResult:
        """T: apply one family preset to the selected launcher, here on this page.

        The preset picker is the Models page's own screen.  It already stores the
        row it is given, so the launcher is set from presets without a detour.
        """
        row = self._selected_or_empty()
        if row is None:
            return ActionResult(False, "no launcher is selected")
        from hyperlab.screens.presets import PresetPickerScreen

        lab = getattr(self.service, "lab", None)
        self.app.push_screen(PresetPickerScreen(row.model, lab), self._after_preset)
        return ActionResult(True, f"presets for {row.title}")

    def _after_preset(self, answer: bool | None) -> None:
        if answer:
            self.reload()

    def copy_selected(self) -> ActionResult:
        """Y: make a variant of this launcher under a new name."""
        row = self._selected_or_empty()
        if row is None:
            return ActionResult(False, "no launcher is selected")
        self.app.push_screen(
            TextDialog(
                "Copy this launcher as",
                f"{row.title} variant",
                "A copy keeps the model file, the pictures and every setting; "
                "only the name changes, so the same model can run several ways.",
                confirm="Copy",
            ),
            self._copy_answer,
        )
        return ActionResult(True, "name the copy")

    def _copy_answer(self, name: str | None) -> None:
        if not name or not name.strip():
            return
        rows = [dict(item) for item in self.service.models()]
        source = next(
            (item for item in rows if str(item.get("id")) == self.rows[self.selected_index].id),
            None,
        )
        if source is None:
            return
        copy = dict(source)
        title = name.strip()
        copy["title"] = title
        copy["name"] = title
        copy["id"] = self._variant_id(title, rows)
        rows.append(copy)
        saved = self._save_rows(rows)
        if saved is not None:
            self._message(False, saved)
            return
        self.refresh_after_change(copy["id"])

    def rename_selected(self) -> ActionResult:
        row = self._selected_or_empty()
        if row is None:
            return ActionResult(False, "no launcher is selected")
        self.app.push_screen(
            TextDialog(
                "Rename this launcher",
                row.title,
                "The model file and every setting stay as they are.",
                confirm="Rename",
            ),
            self._rename_answer,
        )
        return ActionResult(True, "name the launcher")

    def _rename_answer(self, name: str | None) -> None:
        if not name or not name.strip():
            return
        title = name.strip()
        rows = [dict(item) for item in self.service.models()]
        target = self.rows[self.selected_index].id
        for item in rows:
            if str(item.get("id")) == target:
                item["title"] = title
                item["name"] = title
                break
        saved = self._save_rows(rows)
        if saved is not None:
            self._message(False, saved)
            return
        self.refresh_after_change(target)

    def _variant_id(self, title: str, rows: list[dict]) -> str:
        base = "".join(ch.lower() if ch.isalnum() else "-" for ch in title).strip("-") or "variant"
        base = "-".join(part for part in base.split("-") if part)[:40]
        taken = {str(item.get("id") or "").lower() for item in rows}
        if base not in taken:
            return base
        index = 2
        while f"{base}-{index}" in taken:
            index += 1
        return f"{base}-{index}"

    def _save_rows(self, rows: list[dict]) -> str | None:
        from hyperlab.services import models

        result = models.save_rows(self.service.lab, rows)
        # save_rows returns the written Path, or a WriteFailure.  A failure has
        # a message and no path; treating it as success loses the row.
        if isinstance(result, Path):
            return None
        return str(getattr(result, "message", "") or "the catalog was not saved")

    def restore_selected(self) -> ActionResult:
        """Restore this launcher to the shipped default, after one question.

        Restoring overwrites the row the owner has edited, so it asks first and
        the safe answer is Keep.  A launcher the owner made has no shipped row;
        that is refused in one sentence, without a dialog.
        """
        row = self._selected_or_empty()
        if row is None:
            return ActionResult(False, "no launcher is selected")
        import json

        try:
            raw = json.loads(
                Path(self.service.lab.models_file).read_text(encoding="utf-8-sig")
            )
        except Exception:  # noqa: BLE001 - no shipped file is a plain answer
            return self._message(False, "the shipped launcher list is missing")
        shipped = raw.get("models") if isinstance(raw, dict) else None
        default = next(
            (item for item in (shipped or []) if str(item.get("id")) == row.id),
            None,
        )
        if default is None:
            return self._message(
                False,
                "this launcher is your own; there is no shipped default to restore",
            )
        self._pending_restore = (row, default)
        self.app.push_screen(
            Dialog(
                f"Restore {row.title}?",
                "The shipped settings replace yours: name, context, KV format, "
                "draft, batch and tuning. The model file stays on disk and the "
                "port stays.",
                confirm="Restore",
                cancel="Keep",
            ),
            self._restore_answer,
        )
        return ActionResult(True, f"confirm restoring {row.title}")

    def _restore_answer(self, answer: bool | None) -> None:
        pending = self._pending_restore
        self._pending_restore = None
        row, default = pending if pending is not None else (None, None)
        if not answer or row is None or default is None:
            return
        identity = (
            "gguf",
            "arch",
            "quant",
            "nextn",
            "size",
            "id",
            "mmproj",
            "vision",
            "port",
        )
        restored = dict(default)
        for key in identity:
            if key in row.model:
                restored[key] = row.model[key]
        rows = [dict(item) for item in self.service.models()]
        rows = [dict(restored) if str(item.get("id")) == row.id else item for item in rows]
        saved = self._save_rows(rows)
        if saved is not None:
            self._message(False, saved)
            return
        self.refresh_after_change(row.id)
        self._message(True, f"restored the shipped default for {row.title}")

    def refresh_after_change(self, ident: str) -> None:
        self.reload()
        for index, row in enumerate(self.rows):
            if row.id == ident:
                self.selected_index = index
                self.list_panel.set_rows(self.rows, index)
                break
        self._message(True, "saved")

    def new_launcher(self) -> ActionResult:
        return self._delegate("action_new", None)


__all__ = ["LaunchersPage"]
