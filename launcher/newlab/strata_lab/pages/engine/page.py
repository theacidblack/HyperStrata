"""Engine page: build facts, engine actions and a compact build log.

The bulky Build settings and the exact commands live on the Build screen, so
this page fits 120x36 and 80x24 without overlapping the rail or the key bar.
"""

from __future__ import annotations

import threading
from pathlib import Path

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from strata_lab import catalog, plan
from strata_lab.actions import ActionResult
from strata_lab.components import Dialog
from strata_lab.pages.base import LabPage
from strata_lab.services import build_config
from strata_lab.services.process import Runner
from .panels.actions.panel import ActionsPanel
from .panels.binary.panel import BinaryPanel
from .panels.build_log.panel import BuildLogPanel
from .panels.build_settings.panel import BuildSettingsPanel
from .panels.facts.panel import FactsPanel
from .panels.run_summary.panel import RunSummaryPanel
from .screens.build_screen import BuildScreen


def _sentence(text: str) -> str:
    line = " ".join(str(text).split()).strip()
    if not line:
        line = "The action did not report a reason"
    if line[-1] not in ".!?":
        line += "."
    return line[:240]


class EnginePage(LabPage):
    PAGE_NAME = "Engine"
    DEFAULT_CSS = """
    EnginePage .engine-log {
        display: none;
    }
    EnginePage FactsPanel,
    EnginePage RunSummaryPanel {
        height: 12;
    }
    EnginePage ActionsPanel,
    EnginePage BinaryPanel {
        height: 8;
    }
    Screen.-compact .compact-hide {
        display: none;
    }
    """
    BINDINGS = [
        Binding("b", "build", "Build"),
        Binding("s", "start", "Start"),
        Binding("x", "stop", "Stop"),
        Binding("c", "open_build", "Build setup"),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.host: plan.Host | None = None
        self.settings: build_config.BuildSettings | None = None
        self.current_plan: plan.Plan | None = None
        self.runner = Runner()
        self.build_lines: list[str] = []
        self._build_screen: BuildScreen | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Engine", classes="title")
            yield Static(
                "B builds; C opens setup.",
                classes="subtitle",
            )
        with Vertical(classes="panel-grid"):
            yield FactsPanel()
            yield RunSummaryPanel(classes="compact-hide")
            yield ActionsPanel()
            yield BinaryPanel(classes="compact-hide")
            yield BuildLogPanel(classes="engine-log")

    def on_mount(self) -> None:
        self.call_after_refresh(self._apply_compact)
        self.set_timer(0.1, self._apply_compact)

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.set_timer(0.05, self._apply_compact)

    def _apply_compact(self) -> None:
        try:
            compact = self.screen.has_class("-compact")
        except Exception:  # noqa: BLE001 - no screen yet
            return
        for panel in self.query(".compact-hide"):
            panel.display = not compact

    # --- data -----------------------------------------------------------
    @property
    def status(self) -> str:
        build = catalog.load_build(getattr(self.app, "lab_paths", None))
        return catalog.build_chip(build)

    def _lab_paths(self) -> catalog.LabPaths:
        return getattr(self.app, "lab_paths", None) or catalog.paths()

    def _host(self) -> plan.Host:
        if self.host is None:
            try:
                self.host = plan.detect_host()
            except Exception:  # noqa: BLE001 - a probe must never stop the page
                self.host = plan.Host()
        return self.host

    def reload(self) -> None:
        lab = self._lab_paths()
        host = self._host()
        if self.settings is None:
            self.settings = build_config.load(lab, host.cores)
        current = plan.plan(build_config.to_request(self.settings), host)
        self.current_plan = current
        build = catalog.load_build(lab)
        cost = "recompile" if (
            Path(lab.dev_root) / current.build_dir / "CMakeCache.txt"
        ).is_file() else "first build"

        try:
            self.query_one(FactsPanel).set_view(host, self.settings, current, build, cost)
            self.query_one(ActionsPanel).set_state(current, self.runner.running)
            self.query_one(BinaryPanel).reload()
            self.query_one(RunSummaryPanel).reload()
        except Exception:  # noqa: BLE001 - first frame may precede the panels
            pass
        if self._build_screen is not None and self._build_screen.is_mounted:
            self._build_screen.refresh_from_page()
        self._apply_compact()
        self._sync_chip()

    def apply_settings(self, settings: build_config.BuildSettings) -> None:
        self.settings = settings
        build_config.save(self._lab_paths(), settings)
        self.reload()

    def on_build_settings_panel_changed(
        self, message: BuildSettingsPanel.Changed
    ) -> None:
        self.apply_settings(message.settings)

    # --- actions --------------------------------------------------------
    def action_build(self) -> None:
        self._ask_build()

    def action_start(self) -> None:
        self._ask_start()

    def action_stop(self) -> None:
        self.stop()

    def action_open_build(self) -> None:
        self.open_build()

    def on_action_chip_pressed(self, message) -> None:
        chip_id = message.chip.id or ""
        if chip_id == "engine-build":
            self.action_build()
        elif chip_id == "engine-start":
            self.action_start()
        elif chip_id == "engine-stop":
            self.action_stop()
        elif chip_id == "engine-open-build":
            self.open_build()
        else:
            return
        message.stop()

    def open_build(self) -> None:
        if self._build_screen is not None and self._build_screen.is_mounted:
            return
        screen = BuildScreen(self)
        self._build_screen = screen
        self.app.push_screen(screen, self._build_screen_closed)

    def _build_screen_closed(self, result=None) -> None:
        self._build_screen = None

    def _ask_build(self) -> None:
        current = self.current_plan
        if current is None:
            self.reload()
            current = self.current_plan
        body = "Configure and build the engine now?"
        if current is not None:
            body = (
                f"Configure and build {current.arch or 'the engine'} in "
                f"{current.build_dir}? Output goes to the Build log."
            )
        self.app.push_screen(
            Dialog("Build the engine?", body, confirm="Build", cancel="Cancel"),
            self._build_answer,
        )

    def _build_answer(self, answer: bool | None) -> None:
        if answer:
            self.open_build()
            self.build(confirm=True, background=True)

    def _ask_start(self) -> None:
        build = catalog.load_build(self._lab_paths())
        exe = build.engine_path if build.engine_exists else "the built engine"
        self.app.push_screen(
            Dialog(
                "Start the engine?",
                f"Start {exe} with --serve at context 131072?",
                confirm="Start",
                cancel="Cancel",
            ),
            self._start_answer,
        )

    def _start_answer(self, answer: bool | None) -> None:
        if answer:
            self.start(confirm=True)

    def build(self, confirm: bool = False, background: bool = False) -> ActionResult:
        if not confirm:
            return ActionResult(False, "Build was not started; it needs confirmation.")
        if self.current_plan is None:
            self.reload()
        current = self.current_plan
        assert current is not None
        if self.settings is not None and not str(self.settings.jobs).strip().isdigit():
            return ActionResult(False, _sentence("Jobs must be a whole number"))
        if current.blockers:
            return ActionResult(
                False, _sentence("Build blocked: " + current.blockers[0])
            )
        if background:
            self._set_note("Build started. Output is in the Build log.")
            self.run_worker(self._build_job, thread=True, exclusive=True, name="build")
            return ActionResult(True, "Build started.", data=current)
        return self._build_job()

    def start(self, confirm: bool = False) -> ActionResult:
        if not confirm:
            return ActionResult(False, "Start was not started; it needs confirmation.")
        if self.current_plan is None:
            self.reload()
        assert self.current_plan is not None
        build = catalog.load_build(self._lab_paths())
        exe = build.engine_path if build.engine_exists else self.current_plan.exe_path
        if not Path(exe).is_file():
            return ActionResult(
                False, _sentence(f"The engine file is missing at {exe}; build first")
            )
        argv = [exe, "--serve", "--max-context", "131072"]
        try:
            self.runner.start(
                argv,
                self._log_line,
                cwd=str(self._lab_paths().dev_root),
            )
        except Exception as exc:  # noqa: BLE001 - report, never crash the page
            return ActionResult(
                False, _sentence(f"The engine could not start: {exc}")
            )
        self.query_one(ActionsPanel).set_state(self.current_plan, True)
        self._set_note("Engine running.")
        return ActionResult(True, "Engine started.", data=argv)

    def stop(self) -> ActionResult:
        if not self.runner.running:
            return ActionResult(False, "The engine is not running.")
        try:
            self.runner.stop()
        except Exception as exc:  # noqa: BLE001
            return ActionResult(
                False, _sentence(f"The engine could not stop: {exc}")
            )
        current = self.current_plan
        if current is not None:
            self.query_one(ActionsPanel).set_state(current, False)
        self._set_note("Engine stopped.")
        return ActionResult(True, "Engine stopped.")

    # --- the build itself ----------------------------------------------
    def _build_job(self) -> ActionResult:
        current = self.current_plan
        if current is None:
            return ActionResult(False, "The build plan is not ready.")
        lab = self._lab_paths()
        if self.settings is None:
            self.settings = build_config.load(lab, self._host().cores)
        self._clear_log()
        try:
            code = self.runner.run(
                current.command,
                self._log_line,
                cwd=str(lab.dev_root),
                env=self._env(),
            )
            if code != 0:
                return self._build_failed("Configure", code)
            self._log_line("Configure finished with exit code 0.")
            code = self.runner.run(
                current.build,
                self._log_line,
                cwd=str(lab.dev_root),
                env=self._env(),
            )
            if code != 0:
                return self._build_failed("Build", code)
            self._log_line("Build finished with exit code 0.")
            build_config.record_success(lab, self.settings, current)
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            message = _sentence(f"The build could not run: {exc}")
            self._ui(self._finish_failed, message)
            return ActionResult(False, message)
        message = "Build finished; the engine is up to date."
        self._ui(self._finish_ok, message)
        return ActionResult(True, message, data=current)

    def _build_failed(self, stage: str, code: int) -> ActionResult:
        message = _sentence(f"{stage} failed with exit code {code}")
        self._ui(self._finish_failed, message)
        return ActionResult(False, message, data=code)

    def _finish_ok(self, message: str) -> None:
        self.reload()
        self._set_note(message)

    def _finish_failed(self, message: str) -> None:
        self._set_note(message)

    @staticmethod
    def _env() -> dict[str, str]:
        import os

        env = dict(os.environ)
        env.pop("CL", None)
        return env

    # --- small UI bridges ----------------------------------------------
    def _page_log(self) -> BuildLogPanel:
        return self.query_one(BuildLogPanel)

    def _append_log(self, line: str) -> None:
        self.build_lines.append(line)
        if len(self.build_lines) > 500:
            self.build_lines = self.build_lines[-500:]
        try:
            self._page_log().append(line)
        except Exception:  # noqa: BLE001 - page may not be mounted yet
            pass
        if self._build_screen is not None and self._build_screen.is_mounted:
            self._build_screen.append_log(line)

    def _clear_log_now(self) -> None:
        self.build_lines.clear()
        try:
            self._page_log().clear()
        except Exception:  # noqa: BLE001
            pass
        if self._build_screen is not None and self._build_screen.is_mounted:
            self._build_screen.clear_log()

    def _log_line(self, line: str) -> None:
        self._ui(self._append_log, line)

    def _clear_log(self) -> None:
        self._ui(self._clear_log_now)

    def _apply_note(self, text: str) -> None:
        self.query_one(ActionsPanel).set_note(text)

    def _set_note(self, text: str) -> None:
        self._ui(self._apply_note, text)

    def _sync_chip(self) -> None:
        update = getattr(self.app, "_update_chip", None)
        if callable(update):
            update()

    def _ui(self, func, *args) -> None:
        """Call a widget method on the UI thread, from either thread."""
        if threading.current_thread() is threading.main_thread():
            func(*args)
        else:
            self.app.call_from_thread(func, *args)


__all__ = ["EnginePage"]
