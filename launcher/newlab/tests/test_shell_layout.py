"""The exact shell: header, tab bar, run bar, rule, hints, bottom row."""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

from rich.cells import cell_len

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import keymap  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def screen_lines(app) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def bar_text(app) -> str:
    return str(app.query_one("#tab-bar").render().plain)


def cell_slice(text: str, start: int, end: int) -> str:
    """The characters whose cells fall inside ``[start, end)``."""
    kept: list[str] = []
    x = 0
    for char in text:
        width = cell_len(char)
        if x >= start and x + width <= end:
            kept.append(char)
        x += width
    return "".join(kept)


def _style_rgb(style: str) -> tuple[int, int, int] | None:
    """The colour of one span, from either the hex or the rgb() form."""
    text = str(style or "")
    match = re.search(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", text)
    if match:
        return tuple(int(part) for part in match.groups())  # type: ignore[return-value]
    match = re.search(r"#([0-9A-Fa-f]{6})", text)
    if match:
        value = match.group(1)
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    return None


def tab_is_marked(app, number: int | None, name: str) -> bool:
    wanted = f" {number} {name} " if number is not None else f" {name} "
    theme = str(getattr(app, "theme", palette.DEFAULT_THEME) or palette.DEFAULT_THEME)
    accent_rgb = _style_rgb(palette.css_colour(theme, "accent"))
    text = app.query_one("#tab-bar").render()
    start = 0
    while True:
        index = text.plain.find(wanted, start)
        if index < 0:
            return False
        end = index + len(wanted)
        for span in text.spans:
            if span.start <= index and span.end >= end:
                style = str(span.style)
                # Selection is accent text, never a painted fill.
                if _style_rgb(style) == accent_rgb and "bold" in style.lower():
                    return True
        start = index + 1


def test_the_chrome_rows_are_exact() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            assert app.query_one("#header-line").region.y == 0
            assert app.query_one("#tab-bar").region.y == 1
            assert app.query_one("#run-bar").region.y == 2
            assert app.query_one("#header-rule").region.y == 3
            assert app.query_one("#page-host").region.y == 4
            assert app.query_one("#hint-bar").region.y == 35
            # The clock row is gone: no second footer row, nothing at the bottom.
            assert len(app.query("#bottom-line")) == 0

    run(check())


def test_the_sidebar_and_status_sentence_are_gone() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            assert len(app.query("#nav")) == 0
            assert len(app.query("#status-line")) == 0
            header = str(app.query_one("#header-line").render().plain)
            assert header.startswith("HYPERSTRATA  /  ")
            assert "Build" not in header

    run(check())


def test_the_header_shows_the_version_and_no_clock(tmp_path: Path) -> None:
    """The owner asked for the build version up there, and no date or time."""
    import json

    from test_engine_wiring import make_paths

    async def check() -> None:
        lab = make_paths(tmp_path)
        lab.lab_home.mkdir(parents=True, exist_ok=True)
        lab.build_file.write_text(
            json.dumps({"version": "0.2.0", "lane": "86"}), encoding="utf-8"
        )
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            header = str(app.query_one("#header-line").render().plain)
            assert "0.2.0 experimental" in header, header
            # Nothing shaped like a weekday or a time survives in the chrome.
            for widget in app.query("#header-line, #hint-bar"):
                text = str(widget.render().plain)
                for stamp in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"):
                    assert stamp not in text, text
                assert not re.search(r"\b\d{1,2}:\d{2}\b", text), text

    run(check())


def test_the_tab_bar_has_every_canonical_name_and_settings_at_the_right() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            bar = bar_text(pilot.app)
            for number, name in enumerate(
                (
                    "Build",
                    "Models",
                    "Launchers",
                    "Server",
                    "Architecture",
                ),
                start=1,
            ):
                assert f" {number} {name} " in bar, (number, name, bar)
            # Settings is a numbered page like the rest, pinned at the right.
            assert " 6 Settings " in bar
            assert " Engine " not in bar
            # Logs folded into Server and no longer owns a tab.
            assert " Logs " not in bar
            assert bar.index(" 6 Settings ") > bar.index(" 5 Architecture ")

    run(check())


def test_the_current_tab_is_marked_with_accent_text() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            main = [page for page in app.visible_pages() if page != "settings"]
            for number, page in enumerate(main, start=1):
                app.action_show_page(page)
                await pilot.pause()
                name = keymap.SCREEN_TITLES[page]
                assert tab_is_marked(app, number, name), (page, bar_text(app))
            app.action_show_settings()
            await pilot.pause()
            assert tab_is_marked(app, 6, "Settings")

    run(check())


def test_the_run_bar_starts_with_no_model() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            line = str(pilot.app.query_one("#run-bar").render().plain)
            # The off state says what is true and what the next key does.
            assert line.startswith("stopped"), line
            assert "no model loaded" in line, line
            assert "S starts one" in line, line
            # There is nothing to unload, so the key is not offered.
            assert "x unload" not in line
            pilot.app.action_show_page("launchers")
            await pilot.pause()
            line = str(pilot.app.query_one("#run-bar").render().plain)
            assert line.startswith("stopped"), line
            assert "S starts one" in line, line

    run(check())


def test_hint_bar_fits_at_80x24_and_120x36() -> None:
    async def check() -> None:
        for columns, rows in ((80, 24), (120, 36)):
            async with HyperLab().run_test(size=(columns, rows)) as pilot:
                await pilot.pause()
                app = pilot.app
                pairs = keymap.hint_pairs("engine", columns)
                assert pairs[-1] == ("?", "keys")
                # Every rendered footer row fits; a page key is never clipped.
                wrapped = keymap.wrap_pairs(pairs, columns)
                for row in wrapped:
                    line = "   ".join(f"{key} {what}" for key, what in row)
                    assert cell_len(line) <= columns, (columns, line)
                for line in screen_lines(app):
                    assert cell_len(line) <= columns, (columns, line)

    run(check())


def test_hint_wraps_whole_pairs_instead_of_dropping_them() -> None:
    pairs = keymap.hint_pairs("engine")
    rows = keymap.wrap_pairs(pairs, 60, max_rows=3)
    assert rows and rows[-1][-1] == ("?", "keys")
    assert sum(len(row) for row in rows) == len(pairs)
    line = keymap.hint("engine", 60)
    assert line.endswith("? keys")
    assert keymap.hint_pairs("engine")[-1] == ("?", "keys")


def test_every_screen_shows_its_own_keys_and_the_help_last() -> None:
    """The footer belongs to the page (owner order 2026-12-02)."""
    seen = {}
    for screen in ('engine', 'models', 'launchers', 'server',
                   'architecture', 'logs', 'settings'):
        pairs = keymap.hint_pairs(screen, 120)
        assert pairs[-1] == ("?", "keys"), screen
        seen[screen] = tuple(pairs)
        # Every pair is whole; the shell wraps rather than cutting one.
        rows = keymap.wrap_pairs(pairs, 60, max_rows=3)
        assert rows, screen
        for row in rows:
            assert row, screen
    assert seen["launchers"] != seen["engine"]
    launcher_keys = [key for key, _what in seen["launchers"]]
    assert "enter" in launcher_keys and "k" not in launcher_keys
    # Stop is the shell's one key, named in the global help.
    assert any(key == "x" for key, _what in keymap.GLOBAL_ROWS)
    # The footer is the page's whole working set, not two tokens.
    assert len(seen["launchers"]) > 6, seen["launchers"]
    engine_keys = [key for key, _what in seen["engine"]]
    assert "B" in engine_keys and "S" in engine_keys
    for screen, pairs in seen.items():
        keys = [key for key, _what in pairs]
        assert keys[0] == "w/s" and "esc" in keys and keys[-1] == "?", screen
        assert len(keys) == len(set(keys)), (screen, keys)
        # Primary verbs lead the secondary ones: Build is before any extra.
        if screen == "engine":
            assert keys.index("B") < keys.index("esc")
    # A page with many verbs really does show more than the old pair.
    assert len([key for key in engine_keys if key not in ("w/s", "?", "esc")]) >= 3


def test_letter_accelerators_live_only_in_the_help() -> None:
    for screen in ("models", "launchers", "logs"):
        footer_keys = [key for key, _what in keymap.hint_pairs(screen, 120)]
        assert "B" not in footer_keys
        assert "S" not in footer_keys
    # The Build page owns B and S; they are its primary verbs.
    engine_keys = [key for key, _what in keymap.hint_pairs("engine", 120)]
    assert "B" in engine_keys and "S" in engine_keys
    help_text = "\n".join(keymap.help_lines(["engine"]))
    assert "B" in help_text and "build" in help_text.lower()


def test_no_stray_text_outside_the_content_rectangle() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            for page in app.visible_pages():
                app.action_show_page(page)
                await pilot.pause()
                host = app.query_one("#page-host")
                assert host.styles.overflow_x == "hidden", page
                assert host.styles.scrollbar_size_vertical == 0, page
                assert host.styles.scrollbar_size_horizontal == 0, page
                assert host.virtual_size.width <= host.size.width, (page, host.virtual_size)
                for widget in app.screen.walk_children():
                    if not widget.display:
                        continue
                    region = widget.region
                    if region.width == 0 and region.height == 0:
                        continue
                    assert region.right <= app.size.width, (page, type(widget).__name__, region)
                for line in screen_lines(app):
                    assert cell_len(line) <= app.size.width, (page, line)

    run(check())


def test_an_empty_stack_pop_is_silent() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app = pilot.app
            app.pop_screen()
            await pilot.pause()
            assert len(app.screen_stack) == 1
            assert "Can't pop screen" not in app.toast_text()

    run(check())


def test_splash_screen_is_pushed_on_start_and_a_key_closes_it() -> None:
    async def check() -> None:
        app = HyperLab(splash=True)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.1)
            assert app.screen.__class__.__name__ == "BootScreen"
            await pilot.press("z")
            await pilot.pause(1.2)
            assert app.screen.__class__.__name__ == "Screen"
            assert app.current_page == "engine"
            assert app.focus_level == "nav"

    run(check())

def test_hint_bar_wraps_and_rolls_instead_of_truncating() -> None:
    """The footer wraps; when the rows run out it rolls, it never trims a pair."""
    for width in (60, 80, 100, 120):
        for screen in ("engine", "models", "logs", "settings"):
            pairs = keymap.hint_pairs(screen, width)
            assert pairs[-1] == ("?", "keys"), (screen, width)
            rows, (page, pages) = keymap.footer_view(pairs, width, max_rows=3)
            assert 0 <= page < pages, (screen, width, page, pages)
            assert 1 <= len(rows) <= 3, (screen, width)
            for row in rows:
                line = "   ".join(f"{key} {what}" for key, what in row)
                assert cell_len(line) <= width, (screen, width, line)
            # No overflow marker is ever jammed onto a row: every pair shown
            # is a real key from the map (a page may bind "+" itself).
            shown = {pair for row in rows for pair in row}
            assert shown <= set(pairs), (screen, width, shown - set(pairs))
    # A dense page at two rows rolls: every pair is reachable page by page.
    pairs = keymap.hint_pairs("settings", 60)
    seen: list[tuple[str, str]] = []
    _rows, (page, pages) = keymap.footer_view(pairs, 60, max_rows=2)
    assert pages >= 2
    for index in range(pages):
        rows, (shown, _pages) = keymap.footer_view(pairs, 60, max_rows=2, offset=index * 2)
        assert shown == index
        seen.extend(pair for row in rows for pair in row)
    assert seen == pairs
    first = keymap.hint_pairs("engine", 40)[0]
    assert first == ("w/s", "move")

def test_the_selection_hint_follows_the_page_and_clears_when_empty(
    tmp_path: Path,
) -> None:
    """A hint belongs to the page under it; a switch never leaves it behind."""
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_engine_wiring import make_paths

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path), splash=False, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            on_settings = app.selection_hint
            assert "below" in on_settings, "Settings reports the rows below"

            app.action_show_page("models")
            await pilot.pause()
            # No model exists in this lab: nothing is selected, so the row is
            # cleared instead of keeping the Settings sentence.
            assert app.selection_hint == ""
            assert not app.query_one("#hint-row").display

            app.action_show_page("settings")
            await pilot.pause()
            assert "below" in app.selection_hint, "the hint comes back with the page"
            assert app.query_one("#hint-row").display

    run(check())


def test_the_small_window_footer_wraps_and_rolls() -> None:
    """A short window spends two rows, keeps every row whole, and marks its page."""
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app = pilot.app
            app.action_show_page("settings")
            await pilot.pause()
            pairs = keymap.hint_pairs("settings", 80)
            rendered = str(app.query_one("#hint-bar").render().plain)
            lines = rendered.splitlines()
            assert len(lines) <= 2, rendered
            # Every painted row is made of real pairs from the map, fits the
            # width, and a page marker (2/3) rides on a full map.
            known = {" ".join(pair) for pair in pairs}
            for line in lines:
                assert cell_len(line) <= 80, line
                cells = [cell for cell in line.split("   ") if cell]
                for cell in cells:
                    if "/" in cell and cell.replace("/", "").isdigit():
                        continue  # the page marker
                    assert cell in known, (cell, known)
            # The bar keeps its whole height: nothing is hidden behind a max-height.
            assert app.query_one("#hint-bar").region.height >= len(lines)

    run(check())


def test_a_click_on_a_tab_label_opens_that_tab() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            spots = {key: (start, end) for start, end, key in pilot.app.tab_positions()}
            assert "server" in spots and "settings" in spots
            start, _end = spots["server"]
            await pilot.click("#tab-bar", offset=(start + 1, 0))
            await pilot.pause()
            assert pilot.app.current_page == "server"
            start, _end = spots["settings"]
            await pilot.click("#tab-bar", offset=(start + 1, 0))
            await pilot.pause()
            assert pilot.app.current_page == "settings"

    run(check())


def test_tab_hit_regions_are_the_painted_cells(monkeypatch) -> None:
    """V-RSP-03: a wide glyph must not shift a click onto the next tab."""
    monkeypatch.setitem(keymap.SCREEN_TITLES, "models", "\uff2d\uff4f\uff44\uff45\uff4c\uff53")

    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pilot.app._update_chrome()
            bar = bar_text(pilot.app)
            regions = {key: (start, end) for start, end, key in pilot.app.tab_positions()}
            start, end = regions["models"]
            assert cell_slice(bar, start, end) == " 2 \uff2d\uff4f\uff44\uff45\uff4c\uff53 "
            # Each value is (start, end); the dict key already names the tab.
            for _key, (start, end) in regions.items():
                assert end <= cell_len(bar)
                assert cell_slice(bar, start, end).strip()

    run(check())


def test_the_narrow_bar_keeps_every_tab_with_short_names() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            bar = bar_text(pilot.app)
            for name in ("Build", "Models", "Launch", "Server", "Arch", "Settings"):
                assert f" {name} " in bar, (name, bar)
            assert len(pilot.app.visible_pages()) == 6

    run(check())

def test_the_hint_bar_names_the_keys_that_actually_work() -> None:
    """Tab row: tab keys. Page: page keys. A level never shows the other's."""
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            assert app.focus_level == "nav"
            assert app.hint_text() == keymap.hint("tab-row", 120)
            assert "open" in app.hint_text() and "build" not in app.hint_text()
            # A digit opens the tab and engages it in one key.
            await pilot.press("0")
            await pilot.pause()
            assert app.current_page == "settings"
            assert app.focus_level == "page"
            assert app.hint_text() == keymap.hint("settings", 120)
            await pilot.press("escape")
            await pilot.pause()
            assert app.focus_level == "nav"
            assert app.hint_text() == keymap.hint("tab-row", 120)

    run(check())


def test_the_chrome_stays_fixed_when_the_body_scrolls() -> None:
    async def check() -> None:
        for size, page_key in (((120, 36), "engine"),):
            async with HyperLab().run_test(size=size) as pilot:
                await pilot.pause(0.4)
                app = pilot.app
                app.action_show_page(page_key)
                await pilot.pause()
                before = {
                    name: app.query_one(f"#{name}").region
                    for name in ("header-line", "tab-bar", "run-bar", "hint-bar")
                }
                body = app.query_one(f"#page-{page_key}")
                start = body.scroll_offset.y
                body.scroll_relative(y=6, animate=False)
                await pilot.pause()
                assert body.scroll_offset.y >= start, page_key
                after = {
                    name: app.query_one(f"#{name}").region
                    for name in ("header-line", "tab-bar", "run-bar", "hint-bar")
                }
                assert after == before, page_key
                assert app.screen.styles.overflow_y == "hidden"
                assert app.query_one("#page-host").styles.overflow_y == "hidden"

    run(check())


def test_a_dead_adopted_server_is_adopted_again() -> None:
    """The control center must find the next headless model, not only the first.

    Adoption was once per lab lifetime: after the adopted server ended, a new
    one on the port was invisible and could not be stopped.
    """
    from hyperlab.actions import ActionResult

    class FakeServer:
        def __init__(self) -> None:
            self.alive = False
            self.calls = 0

        def is_alive(self) -> bool:
            return self.alive

        def adopt(self) -> ActionResult:
            self.calls += 1
            self.alive = True
            return ActionResult(True, "took over")

    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app = pilot.app
            fake = FakeServer()
            app.server = fake
            app._adopted_server = True  # an earlier server was adopted
            app._adopt_orphan_server()  # it is dead now: adopt the next one
            assert fake.calls == 1
            app._adopt_orphan_server()  # alive: never adopt twice
            assert fake.calls == 1

    run(check())
