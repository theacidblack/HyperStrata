"""The 2026-12-03 TUI pass: one status row, tighter sections, honest words.

Each test fails on the change it guards.  They mount the real shell or one
page with a temporary LAB_HOME; no model, server or sensor is started.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (NEWLAB_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_engine_wiring import make_paths  # noqa: E402

from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components import KvRow  # noqa: E402

# Every test here drives the whole shell.  The fast lane leaves it out.
pytestmark = pytest.mark.slow


def run(coro):
    return asyncio.run(coro)


def screen_lines(app) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def screen_text(app) -> str:
    return "\n".join(screen_lines(app))


def stop_timers(app) -> None:
    for name in ("_layout_timer", "_refresh_timer"):
        timer = getattr(app, name, None)
        if timer is not None:
            timer.stop()
            setattr(app, name, None)


async def wait_until(pilot, predicate, timeout: float = 1.0) -> bool:
    """Poll a condition instead of sleeping a fixed time.

    A fixed pause is a race: the test passed alone and failed in the batch
    when the machine was busy.  This waits only as long as the fact takes.
    """
    import time

    deadline = time.monotonic() + timeout
    while True:
        try:
            if predicate():
                return True
        except Exception:  # noqa: BLE001 - the widget may still be building
            pass
        if time.monotonic() >= deadline:
            return False
        await pilot.pause(0.02)


def seed_models(lab) -> None:
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "qwen-test",
                        "name": "Qwen test",
                        "title": "Qwen test",
                        "family": "qwen36",
                        "arch": "qwen35moe",
                        "gguf": "",
                        "ctx": "131072",
                        "kv": "q4_0",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_a_section_header_is_followed_by_its_first_row(tmp_path: Path) -> None:
    """No blank line between a CAPS header and the rows it names."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            row = app.query_one("#row-fact-profile", KvRow)
            head = row.parent.query_one(".section-head")
            assert head.region.y + 1 == row.region.y, (head.region, row.region)
            stop_timers(app)

    run(check())


def test_the_status_row_is_one_line_and_takes_the_first_line(tmp_path: Path) -> None:
    """A page may return three lines; the shell shows the first, never three."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.1)
            app._paint_hint_text("first\nsecond\nthird")
            widget = app.query_one("#hint-row")
            assert widget.region.height == 1
            assert str(widget.render()).strip() == "first"
            stop_timers(app)

    run(check())


def test_the_status_row_reports_the_scroll_position_on_a_long_page(
    tmp_path: Path,
) -> None:
    """Settings is taller than 80x24; the one row says how much is below."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            app.action_show_page("settings")
            # The one row is repainted by the next shell tick, so allow a
            # couple of seconds under a loaded machine instead of racing it.
            assert await wait_until(
                pilot, lambda: "below" in app.selection_hint, timeout=3.0
            ), app.selection_hint
            hint = app.selection_hint
            assert "PgUp/PgDn" in hint, hint
            assert app.query_one("#hint-row").region.height == 1
            stop_timers(app)

    run(check())


def test_an_empty_models_page_still_names_scan_and_new(tmp_path: Path) -> None:
    """With no rows, Enter is gone but the keys that add a model stay."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            app.action_show_page("models")
            await pilot.pause(0.3)
            footer = app.hint_text().lower()
            assert "folder" in footer and "new" in footer, footer
            assert "no items" not in footer
            stop_timers(app)

    run(check())


def test_the_logs_footer_says_back_not_back_to_the_list(tmp_path: Path) -> None:
    """Esc leaves the page when the list is shown; the old label lied."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            app.action_show_page("logs")
            await pilot.pause(0.3)
            footer = app.hint_text().lower()
            assert "back to the list" not in footer, footer
            assert "esc back" in footer, footer
            stop_timers(app)

    run(check())


def test_the_server_empty_state_says_one_sentence_once(tmp_path: Path) -> None:
    """No model: one state line and one next step, not three copies."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            app.action_show_page("server")
            await pilot.pause(0.3)
            body = screen_text(app)
            assert body.count("No model is running.") == 1, body
            assert body.count("Choose a model on Launchers") == 1, body
            assert "No model is loaded." not in body, body
            stop_timers(app)

    run(check())


def test_the_engine_hides_a_build_folder_row_with_no_value(tmp_path: Path) -> None:
    """An empty selectable row is not a control."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.3)
            row = app.query_one("#row-engine-dir")
            assert not row.display, "no build folder yet, so the row must be hidden"
            stop_timers(app)

    run(check())


def test_every_settings_label_stays_on_one_line(tmp_path: Path) -> None:
    """A label that wraps onto a second line breaks the value column."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            app.action_show_page("settings")
            await pilot.pause(0.3)
            for label in app.query("#page-settings .kv .label"):
                if not label.display:
                    continue
                assert label.region.height == 1, (str(label.render()), label.region)
            stop_timers(app)

    run(check())


def test_an_unchanged_chrome_row_is_not_repainted(tmp_path: Path) -> None:
    """The one-second tick must not rewrite identical chrome text."""
    from unittest.mock import patch

    from textual.widgets import Static

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            app._update_chrome()
            calls: list[str] = []
            original = Static.update

            def spy(widget, content):  # noqa: ANN001 - a test wrapper
                calls.append(str(widget.id))
                return original(widget, content)

            with patch.object(Static, "update", spy):
                app._update_chrome()
                app._update_chrome()
            assert calls == [], calls
            stop_timers(app)

    run(check())


def test_no_page_prints_the_retired_no_items_legend(tmp_path: Path) -> None:
    """The footer always names real keys, even when a list is empty."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            for page in app.visible_pages():
                app.action_show_page(page)
                await pilot.pause(0.15)
                body = screen_text(app)
                assert "no items" not in body.lower(), page
            stop_timers(app)

    run(check())
