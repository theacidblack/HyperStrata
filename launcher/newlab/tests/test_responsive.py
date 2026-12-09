"""Every page at every supported size: the shell fills and the body fits."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest
from textual.widgets import ContentSwitcher

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.tokens import breakpoints  # noqa: E402

SIZES = tuple(
    (columns, rows, breakpoints.width_class(columns).name)
    for columns, rows in breakpoints.SIZES
)
# Every page fits these sizes; the sweep starts at 120x36.
PAGES = (
    "engine",
    "models",
    "launchers",
    "server",
    "architecture",
    "logs",
    "settings",
)


def run(coro):
    return asyncio.run(coro)


def stop_shell_timers(app) -> None:
    """Cancel a pending layout or refresh tick before the test tears down."""
    for name in ("_layout_timer", "_refresh_timer"):
        timer = getattr(app, name, None)
        if timer is not None:
            timer.stop()
            setattr(app, name, None)


async def wait_for(pilot, predicate, timeout: float = 0.45) -> bool:
    """Poll the screen until ``predicate`` holds, at most half a second."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if predicate():
                return True
        except Exception:  # noqa: BLE001 - the widget may still be building
            pass
        if time.monotonic() >= deadline:
            return False
        await pilot.pause(0.01)


@pytest.mark.parametrize("page", PAGES)
def test_page_fills_the_width_at_every_size(page: str) -> None:
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await wait_for(pilot, lambda: app.query_one("#page-host"))
            app.action_show_page(page)
            assert await wait_for(
                pilot,
                lambda: app.query_one("#page-host", ContentSwitcher).current
                == f"page-{page}",
            )

            for columns, rows, width_class in SIZES:
                await pilot.resize_terminal(columns, rows)
                widget = app.query_one(f"#page-{page}")
                assert await wait_for(
                    pilot,
                    lambda: (
                        app.size.width == columns
                        and app.size.height == rows
                        and app.screen.has_class(f"-{width_class}")
                        and widget.region.width == columns
                        and not app.screen.has_class("-too-small")
                    ),
                ), (page, columns, app.screen.classes, widget.region)
                detail = (page, columns, widget.region, app.size)
                assert widget.region.right <= columns, detail
                assert not app.screen.has_class("-too-small"), detail
                # No Textual scrollbar is drawn at any size, on any page.
                assert app.query_one("#page-host").styles.scrollbar_size_vertical == 0
                assert app.query_one("#page-host").styles.scrollbar_size_horizontal == 0
                assert widget.styles.scrollbar_size_vertical == 0, (page, columns)

            stop_shell_timers(app)

    run(check())


def test_shell_fills_the_width_at_every_size() -> None:
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await wait_for(pilot, lambda: app.query_one("#page-host"))
            for columns, rows, _width_class in SIZES:
                await pilot.resize_terminal(columns, rows)
                assert await wait_for(
                    pilot,
                    lambda: (
                        app.size.width == columns
                        and app.query_one("#page-host").region.width == columns
                        and app.query_one("#header-rule").region.width == columns
                    ),
                ), (columns, app.query_one("#page-host").region)
            stop_shell_timers(app)

    run(check())


def test_too_small_shows_one_message() -> None:
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(80, 24)) as pilot:
            await wait_for(pilot, lambda: app.screen.has_class("-compact"))
            await pilot.resize_terminal(60, 20)
            assert await wait_for(pilot, lambda: app.screen.has_class("-too-small"))
            assert app.query_one("#too-small").display
            # One message only: the hint row is owned by code, not CSS, so it
            # must hide itself too instead of painting over the message.
            assert not app.query_one("#hint-row").display
            shown = [
                strip.text.strip()
                for strip in app.screen._compositor.render_strips()
                if strip.text.strip()
            ]
            assert shown == ["HyperStrata needs at least 80x24."], shown
            stop_shell_timers(app)

    run(check())


def test_resize_is_debounced() -> None:
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await wait_for(pilot, lambda: app.screen.has_class("-regular"))
            await pilot.resize_terminal(80, 24)
            assert await wait_for(pilot, lambda: app.screen.has_class("-compact"))
            stop_shell_timers(app)

    run(check())
    source = (NEWLAB_DIR / "hyperlab" / "shell" / "chrome.py").read_text(encoding="utf-8")
    resize_body = source.split("def on_resize", 1)[1].split("def _schedule_layout", 1)[0]
    assert "_schedule_layout" in resize_body
    assert "set_timer" in source


def test_the_footer_rows_follow_the_height_class() -> None:
    """Height is not cosmetic: it decides how much of the key map fits."""
    assert breakpoints.footer_rows(24) == breakpoints.FOOTER_ROWS["short"] == 2
    assert breakpoints.footer_rows(36) == breakpoints.FOOTER_ROWS["normal"] == 4
    assert breakpoints.footer_rows(60) == breakpoints.FOOTER_ROWS["tall"] == 6


def test_visible_page_refresh_timer_is_one_second_or_more() -> None:
    from hyperlab.tokens.theme import refresh_seconds

    assert refresh_seconds() >= 1.0
