"""Owner order 2026-12-02: boot, load and unload as three calm screens.

Every test drives the widget's own tick or the shell's sync; nothing sleeps for
real progress.  The fakes are stand-ins for the server service, never a live
engine or server.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from rich.cells import cell_len
from textual.app import App, ComposeResult

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.onboarding import BootScreen  # noqa: E402
from hyperlab.pages.task.load import LoadScreen  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev, home, home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


class FakeServer:
    """The four things the shell and the load view read, and nothing else."""

    def __init__(
        self,
        state: str = "loading",
        lines: list[str] | None = None,
        model: str = "Qwen3.6-35B-A3B",
        started_at: float | None = None,
        port: int = 8080,
    ) -> None:
        self.state = state
        self.lines = list(lines or [])
        self.model_name = model
        self.started_at = started_at
        self.port = port

    def snapshot(self):  # noqa: ANN201 - a tiny stand-in with the same fields
        return SimpleNamespace(
            state=self.state,
            model=self.model_name,
            port=self.port,
            started_at=self.started_at,
            detail="",
        )

    def feed_lines(self, _limit: int = 80) -> list[str]:
        return list(self.lines)


class Host(App):
    """One widget at one size, with the lab themes registered."""

    CSS = """
    .page { width: 1fr; height: 1fr; }
    .page-head { height: 1; }
    """
    BINDINGS: list = []

    def __init__(self, widget) -> None:
        super().__init__()
        self.widget = widget
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.widget


def screen_lines(app) -> list[str]:  # noqa: ANN001
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


# --------------------------------------------------------------------------
# Boot: HYPERSTRATA and the version below it.  No bar, nothing else.
# --------------------------------------------------------------------------
def test_boot_shows_only_the_word_and_the_version(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=True, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.05)
            assert isinstance(app.screen, BootScreen)
            body = str(app.screen.query_one("#boot-canvas").render().plain)
            rows = body.splitlines()
            used = [row for row in rows if row.strip()]
            art = [row for row in used if "\u2588" in row]
            # The mark reveals a row at a time; by 0.05 s it is block art, not
            # the plain word, and it never grows past its five rows.
            assert 1 <= len(art) <= 5, used
            assert app.version_text() in body
            # A fixed wait never draws a bar that pretends to measure it.
            assert "[" not in body and "\u2591" not in body
            # The old boot script is gone: no engine checks, no words.
            for word in ("core", "storage", "link", "loopback", "load"):
                assert word not in body.lower(), word
            # One calm column: every line starts on the same cell.
            starts = {len(row) - len(row.lstrip()) for row in used}
            assert len(starts) == 1, used

    run(check())


def test_boot_still_ends_by_itself_and_on_a_key(tmp_path: Path) -> None:
    from hyperlab.pages.onboarding.boot import AUTO_SECONDS, TICK_SECONDS

    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=True, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.05)
            boot = app.screen
            assert isinstance(boot, BootScreen)
            for _ in range(int(AUTO_SECONDS / TICK_SECONDS) + 1):
                boot._tick()  # noqa: SLF001 - drive the clock, never sleep
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"

    run(check())


# --------------------------------------------------------------------------
# Load: name, one honest indicator, the engine's own lines; closes on ready.
# --------------------------------------------------------------------------
def test_load_shows_the_name_percent_and_the_stage_log_at_80x24() -> None:
    lines = [
        "load: 42% (weights)",
        "engine: reading layer 12 of 48",
        "engine: expert cache warm",
    ]
    screen = LoadScreen.for_launch(FakeServer(lines=lines), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.1)
            screen.reload()
            await pilot.pause()
            text = "\n".join(screen_lines(pilot.app))
            assert "Qwen" in text
            assert "42%" in text
            # The log names the stages the lines prove, in plan order.
            assert "mapping the weights" in text
            assert "loading the experts" in text
            # Raw engine spam is not the intro's job.
            assert "reading layer 12 of 48" not in text
            assert "expert cache warm" not in text
            assert cell_len(max(screen_lines(pilot.app), key=cell_len)) <= 80

    run(check())


def test_the_busy_indicator_moves_but_never_invents_a_percentage() -> None:
    screen = LoadScreen.for_launch(
        FakeServer(lines=["warming the experts"]), {"title": "Qwen"}, "Qwen"
    )

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.1)
            first = screen.state
            assert first.percent is None
            assert "%" not in first.progress
            assert "warm" in first.progress
            assert first.busy
            screen._tick()  # noqa: SLF001 - one frame, no sleep
            await pilot.pause()
            second = screen.state
            assert second.busy != first.busy

            # A real engine percentage wins, and the busy frame disappears.
            screen.model.lines = ["load: 61% (weights)"]
            pointed = screen.state
            assert pointed.percent == 61
            assert "61%" in pointed.progress
            assert pointed.busy == ""

    run(check())


def test_the_health_probe_never_wedges_while_the_server_is_still_starting() -> None:
    """With logging off, health is the only way the load view hears the engine is up.

    The bug of 2026-12-06: `_ask_health` set `_probing` True and `_probe` delivered an answer only for
    "ready" or "failed".  A server still "starting" delivered nothing, so `_probing` stayed True and no
    later tick ever asked again - the screen sat on "waiting for the engine to report" with the model
    already loaded, until the 180 s give-up.  A starting answer must release the latch and be re-asked.
    """
    asked: list[str] = []
    answers = iter([
        SimpleNamespace(state="starting", detail="waiting for the server"),
        SimpleNamespace(state="loading", detail="/health 200  loaded false"),
        SimpleNamespace(state="ready", detail="/health 200  Qwen", ok=True),
    ])

    class HealthServer:
        model_name = "Qwen"
        port = 8080
        started_at = 1.0

        def snapshot(self):
            return SimpleNamespace(state="loading", model="Qwen", port=8080,
                                   started_at=1.0, detail="")

        def feed_lines(self, _limit: int = 80):
            return []

        def check_health(self):
            asked.append("health")
            return next(answers)

    async def check() -> None:
        screen = LoadScreen.for_launch(HealthServer(), {"title": "Qwen"}, "Qwen")
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.05)
            # Three probes, each on a fresh tick: the latch must release after every non-final answer.
            for _ in range(3):
                assert screen._probing is False, "the latch wedged after a probe"
                screen._ask_health()
                await pilot.pause(0.15)
            await pilot.pause(1.0)
            assert len(asked) >= 3, f"health was not re-asked: {asked}"
            assert screen.closed is True, "the ready answer never closed the view"

    run(check())


def test_load_closes_itself_when_ready_or_failed() -> None:
    async def check() -> None:
        state = FakeServer(state="starting", lines=["load: 10% (weights)"])
        closed_ok = LoadScreen.for_launch(state, {"title": "Qwen"}, "Qwen")
        async with Host(closed_ok).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.05)
            state.state = "ready"
            closed_ok._tick()  # noqa: SLF001
            await pilot.pause(1.0)
            assert closed_ok.closed is True
            assert closed_ok.last_message.startswith("Qwen is ready")

    async def check_bad() -> None:
        state = FakeServer(state="starting", lines=["load: 10% (weights)"])
        closed_bad = LoadScreen.for_launch(state, {"title": "Qwen"}, "Qwen")
        async with Host(closed_bad).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.05)
            state.state = "failed"
            state.detail = "the engine exited (code 1)"
            closed_bad._tick()  # noqa: SLF001
            await pilot.pause()
            assert closed_bad.closed is True
            assert "the start failed" in closed_bad.last_message

    run(check())
    run(check_bad())


# --------------------------------------------------------------------------
# Leaving the load view: the lab stays usable and never re-pushes it.
# --------------------------------------------------------------------------
def test_escape_leaves_the_load_and_the_lab_keeps_working(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    server = FakeServer(state="loading", lines=["load: 5% (weights)"])

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app._sync_server_screen()
            await pilot.pause()
            assert app.active_screen_key() == "load"
            await pilot.press("escape")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"
            # Still loading: the view is not pushed back at the user.
            app._sync_server_screen()
            await pilot.pause()
            assert app._pushed("load") is None
            # And the lab answers a tab key again.
            await pilot.press("2")
            await pilot.pause()
            assert app.current_page == "models"

    run(check())


def test_a_load_never_lands_on_the_run_log(tmp_path: Path) -> None:
    """The launch view is the load screen even when the log already exists.

    The server log opens with engine staging lines, so making it the launch
    surface turned a normal start into what looked like a crash dump.  This
    pins the Server log to the ready transition, never to the load.
    """
    lab = make_lab(tmp_path)
    server = FakeServer(state="loading", lines=["load: 5% (weights)"])
    log = lab.logs_dir / "qwen-test.log"
    log.write_text(" load   reading the weights\n", encoding="utf-8")
    server.log_path = lambda: log  # type: ignore[attr-defined]

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        calls: list[int] = []
        app._show_run_log = lambda: calls.append(1) or True  # noqa: SLF001
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app._sync_server_screen()
            await pilot.pause()
            assert calls == []
            assert app.active_screen_key() == "load"
            assert app.current_page != "server"

    run(check())


def test_a_tab_key_leaves_the_load_and_switches_tabs(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    server = FakeServer(state="loading", lines=["load: 5% (weights)"])

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.action_show_page("launchers")
            await pilot.pause()
            app._sync_server_screen()
            await pilot.pause()
            assert app.active_screen_key() == "load"
            before = app.current_page
            await pilot.press("tab")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"
            assert app.current_page != before

    run(check())


# --------------------------------------------------------------------------
# Unload: never a screen; the run bar tells the story.
# --------------------------------------------------------------------------
def test_unload_pushes_its_view_once(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    server = FakeServer(state="unloading", lines=[], model="Qwen")

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app._sync_server_screen()
            # The stop gets its own animated view, pushed straight away.
            assert app._pushed("unload") is not None
            await pilot.pause()
            app._update_chrome()
            bar = str(app.query_one("#run-bar").render().plain)
            assert "unloading" in bar
            assert "[x] unload" in bar

            server.state = "stopped"
            app._sync_server_screen()
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"
            app._update_chrome()
            bar = str(app.query_one("#run-bar").render().plain)
            assert bar.startswith("stopped"), bar
            assert "no model loaded" in bar, bar
            assert "x unload" not in bar

            # The view also opens on demand.
            app.open_unload_view()
            assert app.active_screen_key() == "unload"

    run(check())


# --------------------------------------------------------------------------
# Run bar: model, word, percent or stage, elapsed, x unload; click asks.
# --------------------------------------------------------------------------
def test_run_bar_at_a_glance_says_model_percent_and_elapsed(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    server = FakeServer(
        state="loading",
        lines=["load: 42% (weights)"],
        model="Qwen3.6-35B-A3B",
        started_at=time.monotonic() - 5,
    )

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app._update_chrome()
            bar = str(app.query_one("#run-bar").render().plain)
            assert "loading" in bar
            assert "Qwen3.6-35B-A3B" in bar
            assert "42%" in bar
            elapsed = [part for part in bar.split() if part.isdigit()]
            assert elapsed and int(elapsed[-1]) >= 5
            assert " s" in bar
            assert "[x] unload" in bar
            assert cell_len(bar) <= 80

            server.lines = ["warming the experts"]
            app._update_chrome()
            bar = str(app.query_one("#run-bar").render().plain)
            assert "42%" not in bar
            assert "stage: warm" in bar

            server.state = "stopped"
            app._update_chrome()
            bar = str(app.query_one("#run-bar").render().plain)
            assert bar.startswith("stopped"), bar
            assert "no model loaded" in bar, bar
            assert "x unload" not in bar

    run(check())


def test_run_bar_drops_whole_parts_and_never_clips_a_word(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    server = FakeServer(
        state="loading",
        lines=["load: 12% (weights)"],
        model="Qwen3.6-35B-A3B-Cyber-Tiel-Coder-Extra-Long-Name",
        started_at=time.monotonic() - 12,
    )

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            line = app._run_bar_line(80)
            assert cell_len(line.plain) <= 80
            assert "[x] unload" in line.plain
            assert not line.plain.endswith("\u2026")
            assert "loading" in line.plain

    run(check())


def test_the_run_bar_never_invents_a_stage_name(tmp_path: Path) -> None:
    """The bar and the load view share one word; a stage comes from a real line."""
    lab = make_lab(tmp_path)
    server = FakeServer(
        state="loading",
        lines=["server: serve/server.py --engine hyper --port 8080"],
        model="Fake model",
        started_at=time.monotonic() - 3,
    )

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app._update_chrome()
            bar = str(app.query_one("#run-bar").render().plain)
            assert "loading" in bar, bar
            assert "preparing the run" not in bar, bar
            # The start's own note names the stage it is on; a word it does not
            # carry is never shown.
            assert "stage: server" in bar, bar
            assert "stage: resolve" not in bar, bar

    run(check())


def test_clicking_the_run_bar_asks_the_unload_question(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.click("#run-bar")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"

    run(check())


# --------------------------------------------------------------------------
# Repairs from the 2026-12-02 audit: clock, clear, workers, blocked dialogs.
# --------------------------------------------------------------------------
def test_the_run_bar_elapsed_uses_the_services_own_clock(tmp_path: Path) -> None:
    """H1: started_at is monotonic (server.py), so the bar must be too."""
    lab = make_lab(tmp_path)
    server = FakeServer(state="loading", lines=["load: 42% (weights)"])

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            # The clock starts where the measurement starts: mounting the app
            # is not part of the run, and a fixed ceiling would measure the PC.
            server.started_at = time.monotonic() - 5
            seconds = app._run_seconds()
            assert 5 <= seconds < 6, seconds

    run(check())


class FailedServer(FakeServer):
    """A server that failed at launch and can be cleared."""

    def __init__(self) -> None:
        super().__init__(state="failed")
        self.cleared = 0

    def is_alive(self) -> bool:
        return False

    def clear_failure(self):  # noqa: ANN201 - ActionResult from the service
        self.cleared += 1
        self.state = "stopped"
        return ActionResult(True, "cleared the failed run")


def test_clearing_a_failed_run_reaches_the_service(tmp_path: Path) -> None:
    """H2: the X dialog's Clear really drops the failure state."""
    lab = make_lab(tmp_path)
    server = FailedServer()

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            assert "Clear the failed run?" in str(
                app.screen.query_one(".dialog-title").render()
            )
            await pilot.press("y")
            for _ in range(100):
                await pilot.pause()
                if server.cleared and "cleared the failed run" in app._toast_text():
                    break
            assert server.cleared == 1
            assert server.state == "stopped"
            assert type(app.screen).__name__ == "Screen"
            assert "cleared the failed run" in app._toast_text()

    run(check())


class SlowStopServer(FakeServer):
    """A stop that holds the caller until the test releases it."""

    def __init__(self) -> None:
        super().__init__(state="ready")
        self.entered = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def is_alive(self) -> bool:
        return True

    def stop(self):  # noqa: ANN201 - ActionResult from the service
        self.entered.set()
        self.release.wait(timeout=5)
        self.finished.set()
        self.state = "stopped"
        return ActionResult(True, "stopped the server (pid 1)")


def test_stopping_never_blocks_the_ui_thread(tmp_path: Path) -> None:
    """H11: stop runs on a worker; the UI returns before the call finishes."""
    lab = make_lab(tmp_path)
    server = SlowStopServer()

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = server
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app._stop_answer(True)
            assert not server.finished.is_set()
            for _ in range(200):
                if server.entered.is_set():
                    break
                await pilot.pause()
            assert server.entered.is_set()
            # The UI thread came back while the service call is still running.
            assert not server.finished.is_set()
            assert "stopped the server" not in app._toast_text()
            server.release.set()
            for _ in range(200):
                await pilot.pause()
                if server.finished.is_set() and app._toast_text():
                    break
            assert server.finished.is_set()
            assert "stopped the server" in app._toast_text()

    run(check())


def test_a_blocked_dialog_skips_the_page_reload(tmp_path: Path) -> None:
    """H8: the refresh tick does no page IO while a modal is on top."""
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = FakeServer(state="stopped")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            # Only the test drives the tick here, so the count is exact.
            app._refresh_timer.stop()
            page = app._page_widget(app.current_page)
            # A page pays for a timed reload only when it asks for one.
            page.TICK_RELOAD = True
            reloads: list = []
            page.reload = lambda: reloads.append(1)
            app._refresh_visible()
            assert len(reloads) == 1
            await pilot.press("x")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            app._refresh_visible()
            assert len(reloads) == 1
            await pilot.press("n")
            await pilot.pause()
            app._refresh_visible()
            assert len(reloads) == 2

    run(check())

