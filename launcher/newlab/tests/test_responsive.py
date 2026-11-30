"""Every page at every supported size, with the expected panel columns."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from textual.widgets import ContentSwitcher

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from strata_lab.app import StrataLab  # noqa: E402
from strata_lab.components import NavItem  # noqa: E402

SIZES = (
    (80, 24, "compact", 1),
    (100, 30, "regular", 2),
    (120, 36, "regular", 2),
    (160, 50, "wide", 3),
    (240, 70, "ultra", 4),
    (320, 90, "ultra", 4),
)
PAGES = ("engine", "models", "server", "heat", "logs", "settings")
KEYS = dict(zip(PAGES, "123456"))


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_at_every_size(page: str) -> None:
    async def check() -> None:
        app = StrataLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(KEYS[page])
            await pilot.pause()
            assert app.query_one("#page-host", ContentSwitcher).current == f"page-{page}"

            for columns, rows, width_class, panels in SIZES:
                await pilot.resize_terminal(columns, rows)
                await pilot.pause(0.3)

                assert app.screen.has_class(f"-{width_class}"), (page, columns)
                grid = app.query_one(f"#page-{page} .panel-grid")
                assert grid.styles.grid_size_columns == panels, (page, columns)
                assert grid.region.right <= columns, (page, columns)
                assert grid.virtual_size.width <= grid.size.width, (page, columns)
                assert not app.screen.has_class("-too-small")

                item = app.query(NavItem).first()
                glyph_only = str(item.content) == item.glyph
                assert glyph_only is (columns < 100), (page, columns)

    run(check())


def test_too_small_shows_one_message() -> None:
    async def check() -> None:
        app = StrataLab()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.resize_terminal(60, 20)
            await pilot.pause(0.3)
            assert app.screen.has_class("-too-small")
            assert app.query_one("#too-small").display

    run(check())


def test_resize_is_debounced() -> None:
    async def check() -> None:
        app = StrataLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.3)
            await pilot.resize_terminal(80, 24)
            await pilot.pause(0.3)
            assert app.screen.has_class("-compact")

    run(check())
    source = (NEWLAB_DIR / "strata_lab" / "app.py").read_text(encoding="utf-8")
    resize_body = source.split("def on_resize", 1)[1].split("def _schedule_layout", 1)[0]
    assert "_schedule_layout" in resize_body
    assert "set_timer" in source


def test_visible_page_refresh_timer_is_one_second_or_more() -> None:
    from strata_lab.tokens.theme import refresh_seconds

    assert refresh_seconds() >= 1.0
