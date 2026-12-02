"""Build screen layout at small, medium and wide terminal sizes.

The Build screen is a report, not a second form: the live log must keep room,
the settings summary must carry real values and no input, and nothing may spill
outside the terminal at the smallest supported size.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import pytest
from textual.widgets import Input, Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyperlab import catalog, plan  # noqa: E402
from hyperlab.pages.engine.page import EnginePage  # noqa: E402
from hyperlab.services.process import FakeRunner  # noqa: E402
from hyperlab.services import build_config, cpu_topology, engines  # noqa: E402
from test_e2e_flow import (  # noqa: E402
    PageApp,
    fake_host,
    fake_probe,
    fake_topology,
    make_lab,
)

SIZES = ((80, 24), (100, 30), (160, 48))


@pytest.fixture(autouse=True)
def fake_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    lab = make_lab(tmp_path)
    monkeypatch.setattr(catalog, "paths", lambda: lab)
    monkeypatch.setattr(plan, "detect_host", lambda: fake_host())
    monkeypatch.setattr(engines, "probe_version", fake_probe)
    monkeypatch.setattr(cpu_topology, "read_topology", lambda: fake_topology())
    return lab


def _inside_scroll(widget) -> bool:
    parent = widget.parent
    while parent is not None:
        styles = getattr(parent, "styles", None)
        if styles is not None and str(styles.overflow_y) in ("auto", "scroll"):
            return True
        parent = parent.parent
    return False


def _mount(lab, width: int, height: int):
    async def check() -> None:
        page = EnginePage(server=None, id="page-engine", classes="page")
        app = PageApp(page, lab)
        app.current_page = "engine"
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.reload()
            page.open_build()
            await pilot.pause()
            screen = app.screen
            assert screen.__class__.__name__ == "BuildScreen"

            # Live log keeps real room at every size, including 80x24.
            log = screen.query_one("#build-log-screen")
            assert log.region.height >= 3, (width, height, log.region)

            # The log is the largest visible pane; settings and commands sit
            # below it in one scrollable summary.
            detail = screen.query_one("#build-screen-detail")
            assert log.region.y < detail.region.y
            assert screen.log_panel.region.height > detail.region.height
            assert detail.styles.overflow_y == "auto"

            # Settings are a read-only report with the real lane and jobs.
            assert not list(screen.query(Input))
            assert "86" in str(screen.query_one("#build-lanes", Static).render())
            assert "6" in str(screen.query_one("#build-jobs", Static).render())

            # Commands stay real text inside the scrollable summary.
            configure = str(screen.query_one("#engine-configure", Static).render())
            assert configure.splitlines()[0] == "cmake"
            assert "--target" in str(
                screen.query_one("#engine-build-cmd", Static).render()
            )

            # The header fits the width; nothing leaves the terminal unless it
            # lives inside a scroll container.
            for widget in screen.walk_children():
                if not widget.display:
                    continue
                region = widget.region
                if region.width == 0 and region.height == 0:
                    continue
                assert region.right <= width, (type(widget).__name__, region)
                if not _inside_scroll(widget):
                    assert region.bottom <= height, (type(widget).__name__, region)

    asyncio.run(check())


@pytest.mark.parametrize("width,height", SIZES)
def test_build_screen_keeps_the_log_readable(fake_world, width, height) -> None:
    _mount(fake_world, width, height)

def _open_build_screen(lab):
    async def check():
        page = EnginePage(server=None, id="page-engine", classes="page")
        app = PageApp(page, lab)
        app.current_page = "engine"
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.reload()
            page.open_build()
            await pilot.pause()
            yield page, app, pilot

    return check()


def test_enter_on_the_build_screen_goes_back_instead_of_building(fake_world) -> None:
    """Enter used to start a full tuned build with no question.

    The screen never named Enter, and Enter after a finished build started a
    second build.  Enter is Back now; b builds and t builds tuned.
    """

    async def check() -> None:
        page = EnginePage(server=None, id="page-engine", classes="page")
        app = PageApp(page, fake_world)
        app.current_page = "engine"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.reload()
            page.open_build()
            await pilot.pause()
            assert app.screen.__class__.__name__ == "BuildScreen"
            await pilot.press("enter")
            await pilot.pause()
            assert app.screen.__class__.__name__ != "BuildScreen"
            assert page.build_running is False

    asyncio.run(check())


class _GateRunner(FakeRunner):
    """The real build code, with a configure that waits until the test opens."""

    def __init__(self, gate) -> None:
        super().__init__()
        self.gate = gate
        self.configure_calls = 0

    def run(self, command, on_line=None, cwd=None, env=None) -> int:
        text = " ".join(str(part) for part in command)
        if "cmake" in text and "-S" in text:
            self.configure_calls += 1
            self.gate.wait(10)
        return super().run(command, on_line, cwd=cwd, env=env)


class _FailingRunner(FakeRunner):
    """Configure returns 2; every other command succeeds."""

    def run(self, command, on_line=None, cwd=None, env=None) -> int:
        text = " ".join(str(part) for part in command)
        if "cmake" in text and "-S" in text:
            return 2
        return super().run(command, on_line, cwd=cwd, env=env)


def test_a_reopened_build_screen_cannot_start_a_second_build(fake_world) -> None:
    """Esc then Enter started a second cmake in the same folder.

    The guard lived on the screen object, and a reopened screen is a new one.
    """
    gate = threading.Event()
    runner = _GateRunner(gate)

    async def check() -> None:
        page = EnginePage(server=None, id="page-engine", classes="page")
        app = PageApp(page, fake_world)
        app.current_page = "engine"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.runner = runner
            page.reload()
            page.open_build()
            await pilot.pause()
            first = app.screen
            first.action_build()
            for _ in range(200):
                if runner.configure_calls:
                    break
                await pilot.pause(0.01)
            assert runner.configure_calls == 1, "the first build never reached configure"
            await pilot.press("escape")
            await pilot.pause()
            page.open_build()
            await pilot.pause()
            second = app.screen
            assert second is not first
            second.action_build()
            await pilot.pause()
            assert runner.configure_calls == 1, "a reopened screen started a second build"
            gate.set()

    asyncio.run(check())


def test_a_failed_build_puts_its_reason_on_the_screen(fake_world) -> None:
    """The Build screen said only ``stopped``; the cause lived on the page."""
    from textual.widgets import RichLog

    async def check() -> None:
        page = EnginePage(server=None, id="page-engine", classes="page")
        app = PageApp(page, fake_world)
        app.current_page = "engine"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.runner = _FailingRunner()
            page.reload()
            page.open_build()
            await pilot.pause()
            screen = app.screen
            screen.action_build()
            for _ in range(200):
                if page._build_state == "failed":
                    break
                await pilot.pause(0.01)
            assert page._build_state == "failed"
            assert screen.progress.failed is True
            assert "configure failed" in screen.progress.detail.lower()
            log = screen.query_one("#build-log-screen", RichLog)
            text = "\n".join(str(line) for line in log.lines)
            assert "[error] configure failed" in text.lower()
            assert page.build_running is False, "the page must not stay running"

    asyncio.run(check())


def test_tab_puts_the_keyboard_on_the_settings_below_the_log(fake_world) -> None:
    """At 80x24 the settings were unreachable: every key scrolled the log."""

    async def check() -> None:
        page = EnginePage(server=None, id="page-engine", classes="page")
        app = PageApp(page, fake_world)
        app.current_page = "engine"
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.reload()
            page.open_build()
            await pilot.pause()
            screen = app.screen
            detail = screen.query_one("#build-screen-detail")
            assert detail.max_scroll_y > 0, "the settings must overflow at 80x24"
            await pilot.press("tab")
            await pilot.pause()
            assert screen._detail_has_focus() is True
            screen.action_log_page_down()
            await pilot.pause()
            assert detail.scroll_offset.y > 0

    asyncio.run(check())
