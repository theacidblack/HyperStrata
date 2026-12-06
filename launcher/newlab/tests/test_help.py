"""K05: the help screen is scrollable, sectioned and fits 80x24.

The rows come from ``hyperlab.keymap``, the same module the hint bar and
every page's bindings read (K04).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import keymap  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def screen_lines(app) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def assert_on_screen(app, columns: int, rows: int) -> None:
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        # Content may scroll below the fold; nothing may leave the width.
        assert region.right <= columns, (type(widget).__name__, region)
    for line in screen_lines(app):
        assert len(line) <= columns, line


def test_question_mark_opens_help_and_escape_closes_it() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "HelpScreen"
            await pilot.press("escape")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ != "HelpScreen"

    run(check())


def test_help_has_a_global_section_and_one_per_screen() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pages = pilot.app.visible_pages()
            await pilot.press("question_mark")
            await pilot.pause()
            body = "\n".join(pilot.app.screen._lab_lines)
            assert "GLOBAL" in body
            for page in pages:
                title = keymap.SCREEN_TITLES[page].upper()
                assert title in body, page
            # A later section is off-screen at the start of a small terminal.
            assert pilot.app.screen._lab_top == 0

    run(check())


def test_help_fits_the_box_and_leads_with_the_open_page() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            pilot.app.action_show_page("launchers")
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            help_screen = pilot.app.screen
            lines = help_screen._lab_lines
            width = help_screen._lab_width
            # Every row was wrapped to the box, so the terminal never reflows
            # one and splits the key from its words.
            assert width > 0
            assert max(len(line) for line in lines) <= width
            # A wrapped row keeps its words under the description column.
            assert any(line.startswith(" " * 22) for line in lines)
            # The open page leads; the global law follows it.
            titles = [line for line in lines if line and not line.startswith(" ")]
            assert titles[0] == "LAUNCHERS"
            assert titles[1] == "GLOBAL"
            # The shell keys b and del, and the launcher's ctrl+r, are on the
            # first screen of a small terminal, not scrolled away.
            shown = "\n".join(help_screen.visible_lines())
            assert "  b " in shown and "task view" in shown
            assert "  del " in shown and "remove" in shown
            assert "  ctrl+r " in shown and "restore" in shown

    run(check())


def test_help_scrolls_by_row_page_and_ends() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            help_screen = pilot.app.screen
            assert help_screen.max_offset() > 0
            await pilot.press("s")
            await pilot.pause()
            assert help_screen._lab_top == 1
            await pilot.press("pagedown")
            await pilot.pause()
            assert help_screen._lab_top == 1 + help_screen.room()
            await pilot.press("home")
            await pilot.pause()
            assert help_screen._lab_top == 0
            await pilot.press("end")
            await pilot.pause()
            assert help_screen._lab_top == help_screen.max_offset()
            await pilot.press("w")
            await pilot.pause()
            assert help_screen._lab_top == help_screen.max_offset() - 1

    run(check())


def test_help_and_the_shell_fit_80x24() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert_on_screen(pilot.app, 80, 24)
            await pilot.press("question_mark")
            await pilot.pause()
            assert_on_screen(pilot.app, 80, 24)
            help_screen = pilot.app.screen
            assert len(help_screen.visible_lines()) <= help_screen.room()
            # The close key is always on the last row, never clipped away.
            lines = screen_lines(pilot.app)
            assert any("esc close" in line for line in lines)

    run(check())


def test_hint_bar_and_help_read_the_same_key_map() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(240, 60)) as pilot:
            await pilot.pause()
            for page in pilot.app.visible_pages():
                pilot.app.action_show_page(page)
                await pilot.pause()
                hint = pilot.app.hint_text()
                # The footer is the page's own keys, help last.
                for key, what in keymap.hint_pairs(
                    page, 240, has_items=pilot.app._page_has_items(page)
                ):
                    assert f"{key} {what}" in hint, (page, key, hint)
                assert "? keys" in hint
            await pilot.press("question_mark")
            await pilot.pause()
            body = "\n".join(pilot.app.screen._lab_lines)
            for page in pilot.app.visible_pages():
                # The help is deduplicated: one row per key family, and a key
                # already named by a pair label (d in a/d) is not repeated.
                for label, _what in keymap._dedupe_rows([
                    (row.label, row.what) for row in keymap.screen_keys(page)
                ]):
                    assert f"  {label}" in body, (page, label)

    run(check())


def test_hint_bar_names_the_page_own_keys(tmp_path: Path) -> None:
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_engine_wiring import make_paths

    lab = make_paths(tmp_path)
    lab.logs_dir.mkdir(parents=True, exist_ok=True)
    (lab.logs_dir / "a.log").write_text("info  hello\n", encoding="utf-8")

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("engine")
            await pilot.pause()
            engine_hint = app.hint_text()
            app.action_show_page("logs")
            await pilot.pause()
            logs_hint = app.hint_text()
            assert engine_hint != logs_hint
            assert engine_hint == keymap.hint("engine", 120)
            assert "build" in engine_hint and "follow" in logs_hint

    run(check())


def test_help_lists_the_pushed_screens_and_their_keys() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            body = "\n".join(pilot.app.screen._lab_lines)
            for key in keymap.PUSHED_SCREENS:
                assert keymap.SCREEN_TITLES[key].upper() in body, key
            for row in keymap.screen_keys("setup"):
                assert f"  {row.label}" in body, row.label
            for row in keymap.screen_keys("task"):
                assert f"  {row.label}" in body, row.label
            # The model editor is a host view, not a tab, so it needs its own
            # section or its keys would never be written down anywhere.
            assert "MODEL EDITOR" in body
            for row in keymap.screen_keys("editor"):
                assert f"  {row.label}" in body, row.label
            # The global law names q and b too.
            assert "  q" in body and "  b" in body

    run(check())


def test_hint_bar_names_the_open_screen_not_the_page_beneath() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            await pilot.press("2")
            await pilot.pause()
            await pilot.press("enter")  # engage Models; o opens Setup
            await pilot.pause()
            await pilot.press("o")
            await pilot.pause()
            assert pilot.app.active_screen_key() == "setup"
            hint = pilot.app.hint_text()
            # The footer now belongs to the open screen: Setup names its whole
            # working set, Enter first with its own word.
            assert "scan" in hint
            assert "remove folder" in hint
            # No page key from the Models page leaks under Setup.
            assert "preset" not in hint
            await pilot.press("question_mark")
            await pilot.pause()
            body = "\n".join(pilot.app.screen._lab_lines)
            assert "SETUP" in body and "scan" in body and "save" in body
            await pilot.press("escape")
            await pilot.pause()
            assert pilot.app.active_screen_key() == "setup"
            await pilot.press("escape")
            await pilot.pause()
            assert pilot.app.active_screen_key() == "models"
            assert "scan" not in pilot.app.hint_text()

    run(check())


def test_help_footer_names_every_close_and_scroll_key() -> None:
    """The box tells the reader how to close and scroll, and uses real digits."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            help_screen = pilot.app.screen
            hint = str(help_screen.query_one("#help-hint").render().plain)
            assert "esc close" in hint
            assert "? close" in hint
            assert "w/s scroll" in hint
            body = "\n".join(help_screen._lab_lines)
            # The digit rows come from the bar, Settings included, so the old
            # blanket "1-9" rule is gone.
            assert "1-9" not in body
            for number, page in enumerate(pilot.app.visible_pages(), start=1):
                name = keymap.SCREEN_TITLES[page]
                assert f"  {number}" in body, (number, name)
                assert name in body, (number, name)

    run(check())


def test_help_lists_each_key_family_once() -> None:
    """d is not repeated after a/d, and K is not repeated after k."""
    rows = keymap._dedupe_rows([
        (row.label, row.what) for row in keymap.screen_keys("engine")
    ])
    labels = [label for label, _what in rows]
    assert "d" not in labels, labels
    assert "K" not in labels, labels
    assert "a/d" in labels and "k" in labels


def test_an_empty_page_drops_enter_and_keeps_the_verbs_that_work(
    tmp_path: Path,
) -> None:
    """No log file: Enter is gone, follow and search still work."""
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_engine_wiring import make_paths

    lab = make_paths(tmp_path)
    lab.logs_dir.mkdir(parents=True, exist_ok=True)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("logs")
            await pilot.pause()
            hint = app.hint_text()
            assert "no items" not in hint
            assert "enter open" not in hint, hint
            for verb in ("f follow", "/ search"):
                assert verb in hint, (verb, hint)

    run(check())
