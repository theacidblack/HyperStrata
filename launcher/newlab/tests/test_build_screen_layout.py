"""Build screen layout at small, medium and wide terminal sizes.

The Build screen is a report, not a second form: the live log must keep room,
the settings summary must carry real values and no input, and nothing may spill
outside the terminal at the smallest supported size.
"""

from __future__ import annotations

import asyncio
import sys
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
