"""Shell lifecycle: preferences, server sync, adoption, quit and shutdown.

One owner for the running model's life.  The blocking half of a stop runs on a
worker; the tick only decides when to ask again.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from textual.worker import WorkerState

from .. import brand, catalog
from ..actions import ActionResult
from ..components import Dialog
from ..pages.onboarding import (
    BootScreen,
    OnboardingScreen,
    PageScreen,
    should_show,
)
from ..pages.task import LoadScreen, UnloadScreen
from ..tokens import palette
from ..tokens.theme import refresh_seconds

# At most one adoption attempt per window, on a worker.
_ADOPT_SECONDS = 5.0


class LifecycleMixin:
    def _read_prefs(self) -> None:
        """settings.json before the first frame: run_logs, tick and theme."""
        info = catalog.load_settings(self.lab_paths)
        text = str(info.run_logs or "").strip().lower()
        self.run_logs = True if not text else text not in ("false", "0", "off", "no")
        boot = info.raw.get("boot_anim")
        boot_text = "" if boot is None else str(boot).strip().lower()
        self.boot_anim = boot_text not in ("false", "0", "off", "no")
        try:
            tick = int(str(info.tick).strip())
        except (TypeError, ValueError):
            tick = int(refresh_seconds())
        self.refresh_tick = float(max(1, min(5, tick)))
        saved_theme = str(info.raw.get("theme") or "").strip()
        if saved_theme in palette.THEME_ORDER:
            self._theme_name = saved_theme
        # A normal close leaves the server running by default: the control
        # plane is not the server's owner.  An explicit setting makes either
        # behaviour automatic (V-CORE-05).
        keep = info.raw.get("keep_running_on_exit")
        keep_text = "" if keep is None else str(keep).strip().lower()
        self._keep_explicit = keep is not None
        self._keep_running = keep_text in ("true", "1", "on", "yes")

    @property
    def keep_running(self) -> bool:
        """Whether a normal close leaves the server.  A write is a real choice."""
        return bool(getattr(self, "_keep_running", False))

    @keep_running.setter
    def keep_running(self, value: bool) -> None:
        self._keep_running = bool(value)
        self._keep_explicit = True

    def _open_first_run(self) -> None:
        """The boot card, then the checklist once; never headless by default."""
        requested = (
            (not self.is_headless)
            if self._splash_arg is None
            else bool(self._splash_arg)
        )
        self.splash_wanted = bool(requested and self.boot_anim)
        if self.splash_wanted:
            try:
                self.push_screen(BootScreen(), self._boot_closed)
                return
            except Exception:  # noqa: BLE001 - a boot card never stops the lab
                pass
        self._open_onboarding()

    def _boot_closed(self, _result=None) -> None:
        """The boot card is gone: the lab opens at Build, on the tab row."""
        try:
            self._apply_page("engine")
            self._apply_level("nav")
        except Exception:  # noqa: BLE001 - the shell is already built
            pass
        self.call_after_refresh(self._sync_selection_hint)
        self._open_onboarding()

    def _open_onboarding(self) -> None:
        headless = bool(self.is_headless)
        # An injected lab home is already a decision: a test, an embedded run
        # or a portable launcher owns its paths, so the first-run card must
        # never replace them with the machine default.
        if getattr(self, "_lab_paths_given", False) and not self._onboarding_forced:
            return
        try:
            if self.onboarding_wanted and should_show(self.lab_paths):
                if not headless or self._onboarding_forced:
                    self.push_screen(OnboardingScreen(self.lab_paths))
        except Exception:  # noqa: BLE001 - a first-run card never stops the lab
            pass

    def apply_lab_paths(self, lab: catalog.LabPaths) -> None:
        """A saved path change feeds every page; no page keeps the old home."""
        self.lab_paths = lab
        for key in self._pages():
            widget = self._page_widget(key)
            reload = getattr(widget, "reload", None)
            if not callable(reload):
                continue
            try:
                reload()
            except Exception:  # noqa: BLE001 - a missing file is not fatal
                continue
        self._update_chrome()

    def _refresh_visible(self) -> None:
        # One chrome pass per tick: every row is cache-compared, so unchanged
        # text costs a string compare, not a repaint.  The page owns its own
        # file IO; only a page that asks for TICK_RELOAD pays for it, and a
        # pushed screen pays for nothing behind it.
        self._adopt_on_tick()
        self._sync_server_screen()
        if not self.screen.has_class("-too-small") and not self._view_on_top():
            current = self._page_widget(self.current_page)
            if bool(getattr(current, "TICK_RELOAD", False)):
                self._reload_page(self.current_page)
        self._update_chip()
        self._update_chrome()

    def _model_state(self) -> tuple[bool, str]:
        try:
            alive = bool(self.server.is_alive())
        except Exception:  # noqa: BLE001 - a dead service is not a running model
            alive = False
        if not alive:
            return False, ""
        name = ""
        try:
            name = str(self.server.model_name or "")
        except Exception:  # noqa: BLE001 - the name is a nicety
            name = ""
        return True, name or "the running model"

    def _server_state(self) -> str:
        try:
            return self._live_state(self.server.snapshot())
        except Exception:  # noqa: BLE001 - a fake service has no snapshot
            return ""

    @staticmethod
    def _live_state(snapshot) -> str:  # noqa: ANN001 - a service Snapshot
        """What the engine is doing now: its run phase, not the last probe.

        The health probe only runs when a page asks for it, so ``state`` can
        still say ``stopped`` while the model loads.  The phase is read from
        the run feed on every tick, so it is the honest word for the chip and
        for the load view.
        """
        state = str(getattr(snapshot, "state", "") or "").lower()
        phase = str(getattr(snapshot, "phase", "") or "").lower()
        if phase and state not in ("failed", "unloading"):
            return phase
        return state

    def _adopt_on_tick(self) -> None:
        """The tick's half of adoption: throttle, start one worker, read nothing.

        The port probe and the process tools run in ``_adopt_work``; this
        method only decides whether to ask again (V-SRV-01).
        """
        now = time.monotonic()
        if self._adopt_busy or now - self._adopt_at < _ADOPT_SECONDS:
            return
        self._adopt_at = now
        self._adopt_busy = True
        try:
            self.run_worker(
                self._adopt_work,
                thread=True,
                name="adopt",
                group="adopt",
                exit_on_error=False,
            )
        except Exception:  # noqa: BLE001 - no worker loop: try next tick
            self._adopt_busy = False

    def _adopt_work(self) -> None:
        message = ""
        try:
            message = self._adopt_orphan_server()
        except Exception:  # noqa: BLE001 - an adoption never fails a tick
            message = ""
        try:
            self.call_from_thread(self._adopt_done, message)
        except Exception:  # noqa: BLE001 - the app may be closing
            self._adopt_busy = False

    def _adopt_done(self, message: str) -> None:
        self._adopt_busy = False
        if not message:
            return
        show = getattr(self, "show_toast", None)
        if callable(show):
            try:
                show(message)
            except Exception:  # noqa: BLE001 - the note is a nicety
                pass

    def _adopt_orphan_server(self) -> str:
        """Take over a server an earlier lab started and then lost, once.

        The lab can die while its server runs (2026-12-06: a NameError in this process).  The server keeps the
        model loaded and the port bound, and the next lab cannot see or stop it.  The service adopts its own
        serve/server.py found on the port, so the run shows again and the Stop control works.

        Only this lab's own server is adopted, never a stranger on the port, and only when this lab owns no
        process of its own: a start in flight is left alone.  Returns the one sentence to show, or "".
        """
        if self._adopted_server:
            # The adopted server may have ended since (a stop, a crash, a new
            # headless run): then the next server on the port is a new one to
            # take over.  Keeping the flag set forever hid every later model.
            try:
                if self.server.is_alive():
                    return ""
            except Exception:  # noqa: BLE001 - a missing service is not a live one
                return ""
            self._adopted_server = False
        adopt = getattr(self.server, "adopt", None)
        if not callable(adopt):
            return ""
        try:
            result = adopt()
        except Exception:  # noqa: BLE001 - an adoption never fails a tick
            return ""
        if getattr(result, "ok", False):
            self._adopted_server = True
            return str(getattr(result, "message", "") or "took over the running server")
        return ""

    def _sync_server_screen(self) -> None:
        """Keep the pushed views in step with the service, without a wait wall.

        A load and an unload each get their own animated view once.  Leaving
        either is allowed, and the run bar then carries the same state.
        """
        if self._modal_open() or self._pushed("setup") or self._pushed("task"):
            return
        state = self._server_state()
        if state in ("loading", "starting"):
            self._dismiss_pushed("unload")
            self._unload_shown = False
            # A load gets the load view, never the run log.  The log begins
            # with engine staging lines, and showing them as the launch view
            # made the model start look like a crash dump.  The Server log is
            # opened after the run is ready.
            if not self._load_dismissed:
                self._open_load_screen()
        elif state == "unloading":
            # One unload view, pushed once: a user who leaves it keeps the
            # run bar's word instead of being trapped in a view that returns.
            self._load_dismissed = ""
            self._dismiss_pushed("load")
            if not self._unload_shown:
                self._open_unload_screen()
        else:
            self._dismiss_pushed("unload")
            self._unload_shown = False
            # Reset the "left it" mark only when this load is over; a launch
            # still preparing must not reopen a view the user already left.
            # A load that finished on its own hands the user to the run's log:
            # the Server tab is the live surface, and it opens on that run's
            # own server log.  A view the user left stays left.
            if (
                state == "ready"
                and self._load_dismissed == "ready"
                and self.current_page == "launchers"
            ):
                self._load_dismissed = ""
                self._dismiss_pushed("load")
                self.land_on_page("server")
                self._show_run_log()
            elif state in ("ready", "failed") or self._pushed_phase in (
                "loading",
                "starting",
                "unloading",
            ):
                self._load_dismissed = ""
        self._pushed_phase = state

    def _show_run_log(self) -> bool:
        """Land the launch on the Server page's log tail; False when none yet.

        The live tail of the run's own server log is the only view a load
        needs, so a start goes straight to it, with no Enter or l press.  A
        log that does not exist yet is not an error here: the caller falls
        back to the load overlay until the engine writes its first line.
        """
        page = self._page_widget("server")
        if page is None:
            return False
        try:
            return bool(page.land_on_run_log())
        except Exception:  # noqa: BLE001 - a missing log is the overlay's job
            return False

    def _open_load_screen(self, title: str = "") -> None:
        """Push the one load view; a user who left it is never trapped again."""
        if self._pushed("load") is not None:
            return
        if not title:
            try:
                title = str(self.server.model_name or "")
            except Exception:  # noqa: BLE001
                title = ""
        try:
            screen = LoadScreen.for_launch(self.server, {}, title)
        except Exception:  # noqa: BLE001 - no overlay never stops a start
            return
        self.push_screen(
            PageScreen(screen, screen_key="load"), self._load_closed
        )
        self._update_hint()

    def _load_closed(self, result: Any = None) -> None:
        """The load view is gone: keep it gone until this load ends.

        A readiness sentence means the screen closed itself, so the shell may
        hand the user to the Server log.  Any other exit is the user leaving,
        and no later tick reopens a view they chose to close.
        """
        text = str(result or "")
        self._load_dismissed = "ready" if " is ready" in text else "load"

    def open_unload_view(self) -> None:
        """Show the unload view on demand; a stop also opens it by itself."""
        self._open_unload_screen()

    def _open_unload_screen(self) -> None:
        if self._pushed("unload") is not None:
            self._unload_shown = True
            return
        title = ""
        port = 8080
        try:
            snapshot = self.server.snapshot()
            title = str(snapshot.model or "")
            port = int(snapshot.port or 8080)
        except Exception:  # noqa: BLE001 - a fake service
            pass
        try:
            from ..services.server import port_is_open
        except Exception:  # noqa: BLE001 - no probe still shows the state
            port_is_open = None
        screen = UnloadScreen(
            title or "the model",
            port,
            probe=port_is_open,
        )
        screen.SCREEN_KEY = "unload"
        self._unload_shown = True
        self.push_screen(PageScreen(screen, screen_key="unload"))
        self._update_hint()

    def action_stop_model(self) -> None:
        if self._modal_open():
            return
        running, name = self._model_state()
        # X is always the offload key: it asks, even with nothing left to
        # stop, so a failed start's state and a stuck port can be cleared.
        self.push_screen(
            Dialog(
                "Unload the model?" if running else "Clear the failed run?",
                f"Stop {name}? The engine unloads and the card is free."
                if running
                else "No server is running now; this clears the failed run's state.",
                confirm="Unload" if running else "Clear",
                cancel="Keep" if running else "Cancel",
            ),
            self._stop_answer,
        )

    def _stop_answer(self, answer: object) -> None:
        if answer:
            self._announce_unloading()
            self._stop_in_background()

    def _announce_unloading(self) -> None:
        """Say the unload started now, not when the blocking stop returns.

        The stop probes the port and then waits up to 15 s for the child to end, on a worker.  Until the worker
        answered, the screen showed nothing and the user could not tell a slow unload from a dead button
        (2026-12-06: ten seconds of nothing, then the model was gone).  The service records the intent the moment
        the answer is given, so the one shared word turns to "unloading" at once and the unload view opens.
        """
        mark = getattr(self.server, "begin_unload", None)
        if callable(mark):
            try:
                mark()
            except Exception:  # noqa: BLE001 - the note is a nicety, never a failed stop
                pass
        self._sync_server_screen()
        self._reload_page(self.current_page)
        self._update_chip()

    def _stop_in_background(self) -> None:
        # H11: the probe and the terminate/wait can take up to ~15 s, so the
        # X and Ctrl+C paths run the blocking half on a thread worker and the
        # page updates when it finishes.  Quit stays synchronous: the app is
        # closing, and _stop_on_exit frees the server at exit.
        try:
            asyncio.get_running_loop()
            self.run_worker(
                self._stop_call,
                thread=True,
                name="stop",
                group="stop",
                exclusive=True,
                exit_on_error=False,
            )
            return
        except Exception:  # noqa: BLE001 - no worker loop: stop here
            pass
        self._stop_running()

    def _stop_running(self) -> None:
        """Stop now, on this thread: the quit path must finish before exit."""
        self._stopped(self._stop_call())

    def _stop_call(self) -> ActionResult:
        """The blocking half: a live stop, else H2's clear of a failed run."""
        running, _name = self._model_state()
        try:
            if not running:
                clear = getattr(self.server, "clear_failure", None)
                if callable(clear):
                    return clear()
            return self.server.stop()
        except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
            return ActionResult(False, f"the stop failed: {exc}")

    def _stopped(self, result: ActionResult) -> None:
        message = str(getattr(result, "message", "") or "stopped")
        self.show_toast(message)
        self._sync_server_screen()
        # A finished offload must not leave the Server log looking alive.  The
        # log is the live surface of a running model; once the port and the
        # engine are gone the launcher list is the honest place to stand.
        try:
            state = str(getattr(self.server.snapshot(), "state", "") or "").lower()
        except Exception:  # noqa: BLE001 - an unreadable state is not a reason to stay
            state = "stopped"
        if state not in (
            "loading",
            "starting",
            "prefill",
            "answering",
            "ready",
            "unloading",
        ) and self.current_page in ("server", "logs"):
            self.land_on_page("launchers")
        self._reload_page(self.current_page)
        self._update_chip()

    def on_worker_state_changed(self, event) -> None:  # noqa: ANN001 - Textual event
        if str(getattr(event.worker, "name", "")) != "stop":
            return
        if event.state is WorkerState.SUCCESS and event.worker.result is not None:
            self._stopped(event.worker.result)
        elif event.state is WorkerState.ERROR:
            self._stopped(ActionResult(False, f"the stop failed: {event.worker.error}"))

    def selected_text(self) -> str:
        """The text under the mouse selection, or an empty string."""
        try:
            return str(self.screen.get_selected_text() or "")
        except Exception:  # noqa: BLE001 - a screen without selection support
            return ""

    def action_ctrl_c(self) -> None:
        """Copy a selection and stay; only an empty selection asks to stop or quit.

        The terminal sends Ctrl+C for a copy as well as for an interrupt, so the
        selected text wins.  Nothing is ever stopped or quit while text is
        selected (K08, control law 8).
        """
        selection = self.selected_text()
        if selection:
            self.copy_to_clipboard(selection)
            self.show_toast(f"copied {len(selection)} characters")
            return
        if self._modal_open():
            return
        running, name = self._model_state()
        if running:
            self.push_screen(
                Dialog(
                    "Stop the model?",
                    f"Ctrl+C stops {name}. The lab stays open; q quits it.",
                    confirm="Stop",
                    cancel="Keep",
                ),
                self._stop_answer,
            )
            return
        self._ask_quit_simple()

    def action_ask_quit(self) -> None:
        if self._modal_open():
            return
        running, name = self._model_state()
        if not running:
            self._ask_quit_simple()
            return
        # Leave running is the default, and always offered: a healthy server
        # outlives the control plane.  The setting only changes which choice is
        # first, so a user who wants stop-on-quit pays one extra key.
        choices = [
            ("Leave running", "quit_leave"),
            ("Stop and quit", "stop_quit"),
            ("Cancel", "cancel"),
        ]
        if not self.keep_running and getattr(self, "_keep_explicit", False):
            choices = [
                ("Stop and quit", "stop_quit"),
                ("Leave running", "quit_leave"),
                ("Cancel", "cancel"),
            ]
        body = (
            f"{name} is running. Leave it running (the default), stop it and "
            "quit, or stay in the lab."
        )
        self.push_screen(
            Dialog(
                f"Quit {brand.FAMILY}?",
                body,
                choices=choices,
            ),
            self._quit_answer,
        )

    def _ask_quit_simple(self) -> None:
        self.push_screen(
            Dialog(
                f"Quit {brand.FAMILY}?",
                "Nothing is running. The engine and server are not touched.",
                confirm="Quit",
                cancel="Cancel",
            ),
            self._quit_answer,
        )

    def _quit_answer(self, answer: object) -> None:
        if answer == "quit_leave":
            self._exit_leaving()
            return
        if answer in (True, "stop_quit"):
            self._stop_requested = True
            self._stop_running()
            self.exit()
            return

    def _stop_on_exit(self) -> None:
        """A normal close leaves the server running unless the user said stop.

        The default is "leave it" (V-CORE-05): the server is a separate
        process with its own supervisor.  An adopted server is never stopped
        by a close, only by an explicit stop.
        """
        try:
            self.lane.close(drain=False, timeout=0.5)
        except Exception:  # noqa: BLE001 - a closing lab must not raise
            pass
        if self._leave_engine_running or self.keep_running:
            return
        if not getattr(self, "_keep_explicit", False):
            return
        if self._adopted_server and not self._stop_requested:
            return
        try:
            if self.server.is_alive():
                self.server.stop()
        except Exception:  # noqa: BLE001 - a closing lab must not raise
            pass

    def _exit_leaving(self) -> None:
        self._leave_engine_running = True
        self.exit()

    def set_run_logs(self, on: bool) -> None:
        """Show or hide the Logs tab; the page stays mounted in the host.

        Turning logs on also makes their folder, so the first run has a home
        for its log file instead of failing to write one.
        """
        self.run_logs = bool(on)
        if self.run_logs:
            self._make_logs_dir()
        try:
            self.query_one("#nav-logs").display = self.run_logs
        except Exception:  # noqa: BLE001 - before the first frame
            pass
        if not self.run_logs and self.current_page == "logs":
            self._apply_page("engine")
        self._update_chrome()

    def _make_logs_dir(self) -> None:
        """Create the run-log folder on demand; a failed mkdir never blocks."""
        try:
            logs = getattr(self.lab_paths, "logs_dir", None)
            if logs is not None:
                logs.mkdir(parents=True, exist_ok=True)
        except Exception:  # noqa: BLE001 - no folder is a missing log, not a crash
            pass

    def apply_refresh_tick(self, seconds: float) -> None:
        """Restart the visible refresh from the saved tick, never below 1 s."""
        try:
            period = float(max(1.0, min(5.0, float(seconds))))
        except (TypeError, ValueError):
            return
        self.refresh_tick = period
        if self._refresh_timer is not None:
            self._refresh_timer.stop()
            self._refresh_timer = None
        try:
            self._refresh_timer = self.set_interval(
                period, self._refresh_visible, name="visible-refresh"
            )
        except Exception:  # noqa: BLE001 - before mount the next mount reads it
            self._refresh_timer = None

