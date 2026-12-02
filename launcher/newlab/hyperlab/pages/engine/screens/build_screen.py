"""Build setup screen: settings, exact commands and the live build log.

The Engine page stays small.  Everything that needs room lives here, inside a
vertical scroll, so the page never overflows the terminal.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from ..panels.build_log.panel import BuildLogPanel, PAGE_LINES
from ..panels.build_progress.panel import BuildProgress
from ..panels.build_settings.panel import BuildSettingsPanel
from ..panels.commands.panel import CommandsPanel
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
        Binding("b", "build", "Build", show=True),
        Binding("B", "build", "Build", show=False),
        Binding("t", "tuned", "Tuned build", show=True),
        Binding("T", "tuned", "Tuned build", show=False),
        Binding("escape", "close", "Close", show=False),
        Binding("backspace", "close", "Close", show=False),
        Binding("enter", "close", "Back", show=False),
        Binding("tab", "cycle_focus", "Next pane", show=True),
        Binding("shift+tab", "cycle_focus_back", "Previous pane", show=False),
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
        self.settings_panel = BuildSettingsPanel()
        self.commands_panel = CommandsPanel()
        self.progress = BuildProgress()
        self.log_panel = BuildLogPanel("build-log-screen")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Build", classes="title")
            yield Static(
                "Progress, log, then settings. Esc closes.", classes="subtitle"
            )
        with Vertical(id="build-screen-body"):
            yield self.progress
            yield self.log_panel
            with VerticalScroll(id="build-screen-detail"):
                yield self.settings_panel
                yield self.commands_panel

    def on_mount(self) -> None:
        self.refresh_from_page()
        for line in self.page.build_lines:
            self.log_panel.append(line)
            self.progress.feed(line)
        # A build that is still running belongs to the page, not to this
        # screen.  Re-entry must show its clock and stage, not a fresh 0%.
        if self.page.build_running:
            self.building = True
            self.progress.begin(now=self.page.build_started or None)
            for line in self.page.build_lines:
                self.progress.feed(line)
        self.progress.tick()
        if self.auto_start:
            self.call_after_refresh(self.start_now)

    def refresh_from_page(self) -> None:
        settings = self.page.settings
        host = self.page.host
        current = self.page.current_plan
        if settings is not None and host is not None:
            self.settings_panel.set_settings(settings, host, current)
        if current is not None:
            self.commands_panel.set_plan(current)

    def append_log(self, line: str) -> None:
        self.log_panel.append(line)
        self.progress.feed(line)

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
        request = build_config.to_request(settings)
        source_root = getattr(self.page, "source_root", None)
        if source_root is not None:
            request = replace(request, root=str(source_root))
        return plan.plan(request, self._host())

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

    # --- scrolling ------------------------------------------------------
    def _detail(self) -> VerticalScroll | None:
        try:
            return self.query_one("#build-screen-detail", VerticalScroll)
        except Exception:  # noqa: BLE001 - first frame before mount
            return None

    def _detail_has_focus(self) -> bool:
        detail = self._detail()
        node = self.app.focused
        while node is not None and detail is not None:
            if node is detail:
                return True
            node = getattr(node, "parent", None)
        return False

    def action_cycle_focus(self) -> None:
        """Tab moves the keyboard between the log and the settings below it."""
        detail = self._detail()
        if detail is None:
            return
        if self._detail_has_focus():
            self.log_panel.focus_log()
        else:
            detail.focus()

    def action_cycle_focus_back(self) -> None:
        self.action_cycle_focus()

    def _scroll(self, delta: int, page: bool = False) -> None:
        """Scroll whichever pane has the keyboard, never only the log."""
        detail = self._detail()
        if detail is not None and self._detail_has_focus():
            if page:
                step = max(1, (detail.size.height or PAGE_LINES) - 1)
                detail.scroll_relative(y=delta * step, animate=False)
            else:
                detail.scroll_relative(y=delta, animate=False)
            return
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
        detail = self._detail()
        if detail is not None and self._detail_has_focus():
            detail.scroll_to(y=0, animate=False)
            return
        self.log_panel.scroll_home()

    def action_log_end(self) -> None:
        detail = self._detail()
        if detail is not None and self._detail_has_focus():
            detail.scroll_end(animate=False)
            return
        self.log_panel.scroll_end()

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
        self.page.apply_settings(settings)
        self.page.current_plan = current
        self.refresh_from_page()
        self.progress.begin()
        self._ui(self.page.note_build_started)
        self.run_worker(
            lambda: self._work(settings, current),
            thread=True,
            exclusive=True,
            name="build",
        )

    def _ui(self, func, *args) -> None:
        """Call a widget method on the UI thread, from either thread."""
        if threading.current_thread() is threading.main_thread():
            func(*args)
        else:
            try:
                self.app.call_from_thread(func, *args)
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
                self._ui(self.page.note_build_failed, message)
                return
            self._ui(self.progress.finish, True)
            if not current.bundle:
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

    def _clear_running(self) -> None:
        self.building = False
        try:
            self.page.note_build_ended()
        except Exception:  # noqa: BLE001 - the page may already be gone
            pass

    def _finish(self) -> None:
        self._ui(self.page.note_build_finished)

    def on_build_settings_panel_changed(
        self, message: BuildSettingsPanel.Changed
    ) -> None:
        self.page.apply_settings(message.settings)
        self.refresh_from_page()

    def action_close(self) -> None:
        self.dismiss(None)


__all__ = ["BuildScreen"]
