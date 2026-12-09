"""Task page (X05): stages, live lines, X cancel, R restart, Esc leave.

One model (:class:`hyperlab.pages.task.model.TaskModel`) is shared by the
venv task, the build and the server start.  The page paints it and never
starts a process by itself.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from hyperlab import keymap
from hyperlab.components import Dialog
from hyperlab.pages.base import LabPage
from . import intro
from .load import LoadScreen, LoadState, load_state
from .model import TaskModel
from .panels.load.panel import LoadPanel
from .panels.log.panel import LogPanel
from .panels.stages.panel import StagePanel


class TaskPage(LabPage):
    PAGE_NAME = "Task"
    SCREEN_KEY = "task"
    BINDINGS = keymap.page_bindings("task")
    DEFAULT_CSS = """
    TaskPage .page-head .title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
    }
    TaskPage .page-head .subtitle {
        width: 1fr;
    }
    TaskPage StagePanel {
        height: auto;
    }
    TaskPage LogPanel {
        height: 1fr;
    }
    TaskPage LoadPanel {
        height: 1fr;
    }
    TaskPage #task-load-panel #load-hero {
        width: 1fr;
        height: 1fr;
    }
    TaskPage #task-load-panel #load-log {
        width: 1fr;
        height: auto;
    }
    """

    def __init__(self, model: TaskModel | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.left = False
        self.last_message = ""
        self._anim_frame = 0
        self._anim_timer = None
        self.stage_panel = StagePanel(id="task-stage-panel")
        self.log_panel = LogPanel(id="task-log-panel")
        self.load_panel = LoadPanel(id="task-load-panel")

    def on_mount(self) -> None:
        self._sync_anim()

    def on_unmount(self) -> None:
        if self._anim_timer is not None:
            try:
                self._anim_timer.stop()
            except Exception:  # noqa: BLE001 - a dead timer is fine
                pass
            self._anim_timer = None

    def _running_stage_visible(self) -> bool:
        """A load panel with a live stage is the only thing that animates."""
        if not self.load_panel.display or self.model is None:
            return False
        if self.model.done or not self.model.load:
            return False
        return self.model.current is not None

    def _sync_anim(self) -> None:
        """Own the 12 fps timer: run it only while a running stage is shown."""
        wanted = self._running_stage_visible()
        if wanted and self._anim_timer is None:
            try:
                self._anim_timer = self.set_interval(
                    intro.ANIM_SECONDS, self._animate, name="task-anim"
                )
            except Exception:  # noqa: BLE001 - a page before mount has no timer
                self._anim_timer = None
        elif not wanted and self._anim_timer is not None:
            try:
                self._anim_timer.stop()
            except Exception:  # noqa: BLE001 - a dead timer is fine
                pass
            self._anim_timer = None

    def _animate(self) -> None:
        """Move the inline load indicator; the log and stages never per frame."""
        if not self._running_stage_visible():
            self._sync_anim()
            return
        self._anim_frame += 1
        try:
            self.load_panel.animate(self._anim_frame)
        except Exception:  # noqa: BLE001 - a frame before mount is not an error
            pass

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Task", classes="title")
            yield Static("", id="task-note", classes="subtitle")
        yield self.stage_panel
        yield self.log_panel
        yield self.load_panel

    # --- state ---------------------------------------------------------
    @property
    def status(self) -> str:
        if self.model is None:
            return "TASK IDLE"
        return f"TASK {self.model.status_word.upper()}"

    @property
    def title_text(self) -> str:
        return self.model.title if self.model is not None else "No task"

    def set_model(self, model: TaskModel | None) -> None:
        self.model = model
        self.left = False
        self.reload()

    def append_line(self, line: str) -> None:
        if self.model is not None:
            self.model.add_line(line)
            self.reload()

    def state(self) -> LoadState:
        elapsed = ""
        if self.model is not None:
            seconds = max(0, int(self.model.elapsed()))
            minutes, secs = divmod(seconds, 60)
            elapsed = f"{minutes}:{secs:02d}"
        return load_state(self.model, elapsed=elapsed, tick=self._anim_frame)

    def reload(self) -> None:
        model = self.model
        self.stage_panel.set_model(model)
        self.log_panel.set_model(model)
        self.load_panel.set_state(self.state())
        loading = bool(model is not None and model.load)
        self.load_panel.display = loading
        self.stage_panel.display = not loading
        self.log_panel.display = not loading
        self._sync_anim()
        # One state: the stage glyphs carry each step, and this line carries
        # the overall word and the elapsed time.  No chip, no second word.
        try:
            note = self.last_message or (model.note if model is not None else "")
            if not note and model is not None:
                note = f"{model.status_word} - {model.elapsed():.1f} s elapsed"
            if not note:
                note = "No task is running."
            self.query_one("#task-note", Static).update(note)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    # --- actions -------------------------------------------------------
    def action_cancel(self) -> None:
        if self.model is None or self.model.done:
            self.last_message = "there is no running task to cancel"
            self.reload()
            return
        self.app.push_screen(
            Dialog(
                "Cancel this task?",
                "Work already done is kept. A running program is stopped.",
                confirm="Cancel it",
                cancel="Keep running",
            ),
            self._cancel_answer,
        )

    def _cancel_answer(self, answer: bool | None) -> None:
        if answer and self.model is not None:
            self.model.cancel()
            self.last_message = "cancelled"
            self.reload()

    def action_restart(self) -> None:
        """R only restarts a stage that failed or is still running (V-SRV-29)."""
        model = self.model
        if model is None:
            return
        failed = any(stage.state == "failed" for stage in model.stages)
        if model.done and not failed:
            self.last_message = "the task is finished; there is no stage to restart"
            self.reload()
            return
        if model.current is None and not failed:
            self.last_message = "no stage is running or failed; nothing to restart"
            self.reload()
            return
        model.restart_last_stage()
        self.last_message = "restarted the last stage"
        self.reload()

    def action_leave(self) -> None:
        """Leave the screen; the task keeps running."""
        self.left = True
        screen = getattr(self, "screen", None)
        if screen is not None and getattr(screen, "page", None) is self:
            close = getattr(screen, "action_close_page", None)
            if callable(close):
                try:
                    close()
                    self._refocus()
                    return
                except Exception:  # noqa: BLE001 - leaving never fails the task
                    pass
        self.last_message = "left the task; it keeps running"
        self.reload()

    def _refocus(self) -> None:
        """The page under this one takes the keyboard again once it closes."""
        focus = getattr(self.app, "_focus_page", None)
        if callable(focus):
            try:
                self.app.call_after_refresh(focus)
            except Exception:  # noqa: BLE001 - focus is best effort
                pass

    def action_leave_ask(self) -> None:
        """Esc: leaving never stops the job, but the user says yes first."""
        if self.model is None or self.model.done:
            self.action_leave()
            return
        self.app.push_screen(
            Dialog(
                "Leave this task?",
                "The task keeps running after you leave. X cancels it.",
                confirm="Leave",
                cancel="Stay",
            ),
            self._leave_answer,
        )

    def _leave_answer(self, answer: bool | None) -> None:
        if answer:
            # The question is still the top screen in its own callback; leave
            # once the next frame has taken it down.
            self.call_after_refresh(self.action_leave)


    # --- the keys a pushed screen swallows ----------------------------
    _TAB_KEYS = {
        "tab": ("action_next_tab",),
        "shift+tab": ("action_previous_tab",),
        "left": ("action_previous_tab",),
        "right": ("action_next_tab",),
    }

    def on_key(self, event) -> None:  # noqa: ANN001 - Textual key event
        """Tab and a digit leave this non-blocking view, as the load view does.

        The task keeps running.  When the app has no tab action (a bare test
        host), the key is answered with one sentence instead of vanishing.
        """
        key = str(event.key)
        if len(key) == 1 and key.isdigit():
            event.stop()
            event.prevent_default()
            if key == "0":
                self._leave_to("action_show_settings")
            else:
                self._leave_to("action_show_index", int(key))
            return
        names = self._TAB_KEYS.get(key)
        if names is None:
            return
        event.stop()
        event.prevent_default()
        self._leave_to(*names)

    def _leave_to(self, action: str, *args) -> None:  # noqa: ANN002
        move = getattr(self.app, action, None)
        if not callable(move):
            self.last_message = (
                "the tab bar returns when you leave; esc leaves the task and it "
                "keeps running"
            )
            self.reload()
            return
        screen = getattr(self, "screen", None)
        if screen is not None and getattr(screen, "page", None) is self:
            self.action_leave()
            self.call_after_refresh(move, *args)
        else:
            move(*args)


__all__ = ["LoadScreen", "TaskPage"]
