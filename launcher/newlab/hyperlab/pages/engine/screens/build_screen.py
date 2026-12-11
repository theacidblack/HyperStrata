"""Build screen: one state row, the live log, and a key that stops the build.

The Engine page stays small.  This screen is a report: the top row says what
the build is doing and for how long, then the whole rest is the log.  It has no
command dump and no second form.  ``c`` stops the running step, ``Esc`` closes
the screen and the build keeps running behind it, and any navigation key leaves
the screen instead of being swallowed.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Static

from ..panels.build_hero import BuildHero
from ..panels.build_log.panel import BuildLogPanel
from ..panels.build_progress.panel import BuildProgress
from hyperlab import keymap, plan
from hyperlab.components import Dialog
from hyperlab.services import build, build_config


class BuildScreen(Screen[None]):
    SCREEN_KEY = "build"
    DEFAULT_CSS = """
    BuildScreen {
        background: $surface;
        color: $on-surface;
    }
    BuildScreen #build-screen-body {
        height: 1fr;
        padding: 0 $space-2;
    }
    BuildScreen .page-head {
        height: 1;
        margin: 0 $space-2 $space-1 $space-2;
    }
    BuildScreen .page-head .title {
        width: auto;
        margin-right: $space-2;
        text-style: bold;
    }
    BuildScreen .page-head .subtitle {
        width: 1fr;
    }
    BuildScreen #build-screen-detail {
        height: 1fr;
        overflow-y: auto;
        overflow-x: hidden;
    }
    """

    BINDINGS = [
        *keymap.page_bindings("build"),
        # b/B come from the page's own key map; repeating them here made two
        # bindings for one action.  o is the tuned build; t is the target.
        # Priority B: same fix as the engine page - the footer build key
        # must fire even when a field or log widget has focus.
        Binding("B", "build", "Build", show=False, priority=True),
        Binding("t", "target", "Target", show=True),
        Binding("c", "cancel", "Stop build", show=True),
        Binding("C", "cancel", "Stop build", show=False),
        Binding("escape", "close", "Close", show=False),
        Binding("backspace", "close", "Close", show=False),
        Binding("enter", "close", "Back", show=False),
        Binding("up", "log_up", "Up", show=False),
        Binding("down", "log_down", "Down", show=False),
        Binding("pageup", "log_page_up", "Page up", show=False),
        Binding("pagedown", "log_page_down", "Page down", show=False),
        Binding("home", "log_home", "Home", show=False),
        Binding("end", "log_end", "End", show=False),
    ]

    def __init__(self, page: Any, *, start: bool = False) -> None:
        super().__init__()
        self.page = page
        self.auto_start = start
        self.building = False
        self.progress = BuildProgress()
        self.hero = BuildHero()
        self.log_panel = BuildLogPanel("build-log-screen")
        self._hero_timer = None
        self.serial = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Build", classes="title")
            yield Static(
                "c stops the build · Esc closes and it keeps running · "
                "arrows scroll the log",
                classes="subtitle",
            )
        with Vertical(id="build-screen-body"):
            yield self.hero
            yield self.progress
            yield self.log_panel

    def on_mount(self) -> None:
        self.refresh_from_page()
        for line in self.page.build_lines:
            self.log_panel.append(line)
            self.progress.feed(line)
        # A build that is still running belongs to the page, not to this
        # screen.  Re-entry must show its clock and stage, not a fresh 0%.
        if self.page.build_running:
            self.building = True
            kind = str(getattr(self.page, "_build_kind", "full") or "full")
            self.serial = str(getattr(self.page, "_build_serial", "") or "")
            self.progress.begin(now=self.page.build_started or None, kind=kind)
            self.hero.begin(kind, self.serial)
            for line in self.page.build_lines:
                self.progress.feed(line)
            self._start_hero_timer()
        elif self.page._build_state in ("failed", "cancelled"):
            kind = str(getattr(self.page, "_build_kind", "full") or "full")
            self.progress.begin(kind=kind)
            self.progress.finish(
                False,
                self.page._build_failure,
                cancelled=self.page._build_state == "cancelled",
            )
            self.hero.begin(kind, str(getattr(self.page, "_build_serial", "") or ""))
            self.hero.finish(False)
        self.progress.tick()
        self._sync_hero()
        if self.auto_start:
            self.call_after_refresh(self.start_now)

    def on_unmount(self) -> None:
        self._stop_hero_timer()

    def refresh_from_page(self) -> None:
        """Nothing to redraw here: the page holds the build state."""
        return None

    def _start_hero_timer(self) -> None:
        self._stop_hero_timer()
        try:
            self._hero_timer = self.set_interval(0.25, self._sync_hero)
        except Exception:  # noqa: BLE001 - the first frame may precede the mount
            self._hero_timer = None

    def _stop_hero_timer(self) -> None:
        timer = self._hero_timer
        self._hero_timer = None
        if timer is not None:
            try:
                timer.stop()
            except Exception:  # noqa: BLE001 - already stopped
                pass

    def _sync_hero(self) -> None:
        """Move the hero's clock and narrow its range; never touch the log.

        Self-heal: if the page already knows the build failed or was
        cancelled but the hero still says BUILDING (a queued finish dropped
        behind log flooding), paint the truth and stop the timer here.
        """
        state = getattr(self.page, "_build_state", "")
        if state in ("failed", "cancelled") and not self.hero.failed:
            self.hero.finish(False)
            self._stop_hero_timer()
        self.hero.set_state(
            stage=self.progress.stage,
            fraction=self.progress.fraction,
            elapsed=self.progress.elapsed(),
        )

    def _kind_for(
        self, fresh: bool, current: plan.Plan, settings: build_config.BuildSettings
    ) -> str:
        """Full, rebuild or fast update, from the folder's real state."""
        if fresh:
            return "full"
        try:
            folder = build.build_folder(self._lab(), current)
            if not (Path(folder) / "CMakeCache.txt").is_file():
                return "full"
            if build.configure_needed(self._lab(), current):
                return "rebuild"
            return "update"
        except Exception:  # noqa: BLE001 - an unknown folder is a full build
            return "full"

    def append_log(self, line: str) -> None:
        self.log_panel.append(line)
        self.progress.feed(line)
        self._sync_hero()

    def clear_log(self) -> None:
        self.log_panel.clear()

    # --- helpers --------------------------------------------------------
    def _host(self) -> plan.Host:
        return self.page._host()

    def _settings(self) -> build_config.BuildSettings:
        if self.page.settings is None:
            self.page.reload()
        return self.page.settings or build_config.defaults(self._host().cores)

    def _lab(self):
        return self.page._lab_paths()

    def _log(self, line: str) -> None:
        self.page._log_line(line)

    def _note(self, text: str) -> None:
        self.page._set_note(text)

    def _confirm(self, title: str, body: str, then) -> None:
        self.app.push_screen(
            Dialog(title, body, confirm="Build", cancel="Cancel"),
            lambda answer: then() if answer else None,
        )

    def _plan_for(self, settings: build_config.BuildSettings) -> plan.Plan:
        """The page's one plan, already resolved for the real target host."""
        return self.page._plan(settings)

    def _refuse(self, current: plan.Plan, messages: list[str]) -> bool:
        if messages:
            self._log(f"[STOP] {messages[0]}")
            self._note(messages[0])
            return True
        if current.blockers:
            self._log(f"[STOP] {current.blockers[0]}")
            self._note(current.blockers[0])
            return True
        return False

    # --- actions --------------------------------------------------------
    def action_build(self) -> None:
        """Build now.  B is the answer; there is no second question.

        A rebuild overwrites the installed engine only after saving it to
        backup, and the progress panel shows what is happening, so a modal
        between the key and the work was one click with no decision in it.
        """
        settings = self._settings()
        current = self._plan_for(settings)
        if self._refuse(current, build_config.validate(settings, self._host())):
            return
        chosen = build.plan_sentence(current, settings)
        self._log(f"[build] {chosen} in {current.build_dir}.")
        self._note(f"Building {chosen} in {current.build_dir}.")
        self._start(settings, current, fresh=False)

    def start_now(self) -> None:
        """Open on a build that is already running, not on a setup form."""
        self.action_build()

    def action_tuned(self) -> None:
        settings = build.tuned_settings(self._settings(), self._host())
        current = self._plan_for(settings)
        if self._refuse(current, build_config.validate(settings, self._host())):
            return
        self._log(
            f"[build] tuned engine, native arch {current.arch or 'auto'} plus "
            f"-real, {settings.jobs} jobs, in {current.build_dir}."
        )
        self._start(settings, current, fresh=False)

    def action_fresh(self) -> None:
        settings = self._settings()
        current = self._plan_for(settings)
        if self._refuse(current, build_config.validate(settings, self._host())):
            return
        report = build.folder_report(self._lab(), current)
        self._confirm(
            "Build a new engine?",
            f"Delete {report.path} first, then build from the start? "
            f"{report.sentence} The engine and your settings stay.",
            lambda: self._start(settings, current, fresh=True),
        )

    def action_clean(self) -> None:
        settings = self._settings()
        current = self._plan_for(settings)
        report = build.folder_report(self._lab(), current)
        if not report.exists:
            self._log(f"[clean] nothing to clean: {report.name} does not exist.")
            return
        self._confirm(
            "Clean the build folder?",
            f"{report.sentence} It holds build files only; the engine and your "
            f"settings stay.",
            lambda: self._clean_confirmed(current, settings),
        )

    def _clean_confirmed(
        self, current: plan.Plan, settings: build_config.BuildSettings
    ) -> None:
        ok, message = build.remove_folder(self._lab(), current)
        self._log(f"[clean] {message}")
        if not ok:
            return
        self.app.push_screen(
            Dialog(
                "Build now?",
                "The folder is empty. Build the engine now?",
                confirm="Build",
                cancel="Later",
            ),
            lambda answer: (
                self._start(settings, current, fresh=False) if answer else None
            ),
        )

    def action_vision(self) -> None:
        host = self._host()
        if plan._host_os(host) != "windows":
            self._log(
                "[pictures] the picture encoder is Windows only; the engine "
                "builds without it."
            )
            return
        settings = build_config.toggle_vision(self._settings())
        self.page.apply_settings(settings)
        self.refresh_from_page()

    def action_target(self) -> None:
        """Cycle the real target choices for this host, naming the next one."""
        settings = self._settings()
        choices = build_config.target_choices(settings, self._host())
        values = [value for _label, value, _note in choices]
        current = build_config.target_value(settings)
        index = values.index(current) if current in values else 0
        value = values[(index + 1) % len(values)]
        label, note = next(
            ((label, note) for label, item, note in choices if item == value),
            (value, ""),
        )
        updated = replace(settings, target=value)
        self.page.apply_settings(updated)
        self._log(f"[target] {label}: {note}.")
        self._note(f"Build target {label}.")

    # --- scrolling ------------------------------------------------------
    def _scroll(self, delta: int, page: bool = False) -> None:
        """The log is the only scrollable pane on this screen."""
        if page:
            self.log_panel.scroll_page(delta)
        else:
            self.log_panel.scroll_by(delta)

    def action_log_up(self) -> None:
        self._scroll(-1)

    def action_log_down(self) -> None:
        self._scroll(1)

    def action_log_page_up(self) -> None:
        self._scroll(-1, page=True)

    def action_log_page_down(self) -> None:
        self._scroll(1, page=True)

    def action_log_home(self) -> None:
        self.log_panel.scroll_home()

    def action_log_end(self) -> None:
        self.log_panel.scroll_end()

    # --- stop -----------------------------------------------------------
    def action_cancel(self) -> None:
        """Stop the build that is running now; never wait for it to finish."""
        if not (self.building or getattr(self.page, "build_running", False)):
            self._note("No build is running; there is nothing to cancel.")
            return
        if self.page.cancel_build():
            self.append_log("[stop] stop requested; ending the current step.")
            self._note("Stopping the build; the installed engine is unchanged.")
        else:
            self._note("The build step could not be stopped.")

    # --- run ------------------------------------------------------------
    def _start(
        self,
        settings: build_config.BuildSettings,
        current: plan.Plan,
        *,
        fresh: bool,
    ) -> None:
        if self.building or getattr(self.page, "build_running", False):
            # A second B, or a build started from a reopened screen, cannot
            # start a second cmake in the same folder.  The flag lives on the
            # page, because a new screen is a new object.
            self._log("[STOP] a build is already running; this request was refused.")
            self._note("A build is already running; this request was refused.")
            return
        self.building = True
        self.page.build_running = True
        self.page.build_started = time.monotonic()
        lab = self._lab()
        if fresh:
            ok, message = build.remove_folder(lab, current)
            self._log(f"[fresh] {message}")
            if not ok:
                self.building = False
                self.page.build_running = False
                return
            current = self._plan_for(settings)
        self.page.apply_settings(settings, reload=False)
        self.page.current_plan = current
        self.refresh_from_page()
        kind = self._kind_for(fresh, current, settings)
        try:
            self.serial = build.head_serial(lab)
        except Exception:  # noqa: BLE001 - a missing git is an unknown serial
            self.serial = ""
        self.page._build_kind = kind
        self.page._build_serial = self.serial
        self.progress.begin(kind=kind)
        self.hero.begin(kind, self.serial)
        self._start_hero_timer()
        self._sync_hero()
        # note_build_started reloads once, for the saved settings and the
        # started note together; the old order reloaded twice.
        self._ui(self.page.note_build_started)
        self.run_worker(
            lambda: self._work(settings, current),
            thread=True,
            exclusive=True,
            name="build",
        )

    def _ui(self, func, *args, **kwargs) -> None:
        """Call a widget method on the UI thread, from either thread."""
        if threading.current_thread() is threading.main_thread():
            func(*args, **kwargs)
        else:
            try:
                self.app.call_from_thread(func, *args, **kwargs)
            except Exception:  # noqa: BLE001 - the screen may already be gone
                pass

    def _last_error_line(self) -> str:
        """The last thing the tool said, without the lab's own [ERROR] summary."""
        for line in reversed(self.page.build_lines):
            text = str(line).strip()
            if text and not text.startswith("[ERROR]"):
                return text
        return ""

    def _work(
        self, settings: build_config.BuildSettings, current: plan.Plan
    ) -> None:
        try:
            lab = self._lab()
            outcome = build.execute_build(
                current,
                settings,
                lab,
                self._host(),
                self.page.runner,
                self._log,
                venv_scripts=build.venv_tools(),
            )
        except Exception as exc:  # noqa: BLE001 - the worker must always end the build
            # Without this, a raised build leaves the page on BUILDING forever
            # and refuses every later build until the lab restarts.
            message = f"the build stopped with an error: {exc}"
            self._ui(self.append_log, f"[ERROR] {message}")
            self._ui(self.progress.finish, False, message)
            self._ui(self._finish_hero, False)
            self._ui(self.page.note_build_failed, message)
            self._ui(self._clear_running)
            return
        try:
            if outcome.cancelled:
                self._ui(
                    self.append_log,
                    "[stop] build cancelled; the installed engine is unchanged.",
                )
                self._ui(self.progress.finish, False, "cancelled", cancelled=True)
                self._ui(self._finish_hero, False)
                self._ui(self.page.note_build_cancelled)
                return
            if not outcome.ok:
                message = (
                    f"{outcome.stage} failed with exit code {outcome.code}"
                    f"{build.explain_code(outcome.code)}."
                )
                last = self._last_error_line()
                if last:
                    message = f"{message} {last}"
                # The page adds a full stop, so stay one under 160 for it.
                if len(message) > 158:
                    message = message[:155] + "..."
                # The failure must be readable on the screen the user is
                # looking at, not only on the page behind it.
                self._ui(self.append_log, f"[ERROR] {message}")
                self._ui(self.progress.finish, False, message)
                self._ui(self._finish_hero, False)
                self._ui(self.page.note_build_failed, message)
                return
            self._ui(self.progress.finish, True)
            self._ui(self._finish_hero, True)
            build_config.record_success(lab, settings, current)
            if outcome.installed:
                self._note(
                    f"Build finished: {build.plan_sentence(current, settings)}; "
                    f"installed {build.shown_path(outcome.installed, lab)}."
                )
            elif outcome.warning:
                self._note(outcome.warning)
            else:
                self._note("Build finished; no new engine was written.")
            self._finish()
        finally:
            self._ui(self._clear_running)

    def _finish_hero(self, ok: bool) -> None:
        self.hero.finish(ok)
        self._sync_hero()

    def _clear_running(self) -> None:
        self.building = False
        self._stop_hero_timer()
        try:
            self.page.note_build_ended()
        except Exception:  # noqa: BLE001 - the page may already be gone
            pass

    def _finish(self) -> None:
        self._ui(self.page.note_build_finished)

    def action_close(self) -> None:
        self.dismiss(None)


__all__ = ["BuildScreen"]
