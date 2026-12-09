"""Logs page: list peaks, open/close, copy, export, clear and remove."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from textual.app import App, ComposeResult

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.logs.page import LogsPage, export_name  # noqa: E402
from hyperlab.pages.logs.panels.log_list.panel import row_text  # noqa: E402
from hyperlab.pages.logs.tail import (  # noqa: E402
    SEARCH_CONTEXT,
    LogFollower,
    format_peak,
    log_peaks,
)
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def run(coro):
    return asyncio.run(coro)


SERVER = "\n".join(
    [
        " load   experts loaded: in 8.4 s",
        " ready  http://127.0.0.1:8080/v1",
        " read      8,192 /   8,192     12.4 s     661 tok/s",
        " answer      41 /     512      0.5 s    81.3 tok/s",
        " req  8,192 0 12,410 ms 733 tok/s 94.5 tok/s",
    ]
)


def write_logs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "m1.log").write_text(SERVER, encoding="utf-8")
    (folder / "m1.engine.log").write_text("hyper: loaded in 8.4 s\n", encoding="utf-8")
    (folder / "m1.previous.log").write_text("old run\n", encoding="utf-8")
    (folder / "m2.log").write_text("second model\n", encoding="utf-8")
    stamps = {"m1.log": 5000, "m1.engine.log": 6000, "m1.previous.log": 4000, "m2.log": 3000}
    for name, stamp in stamps.items():
        os.utime(folder / name, (stamp, stamp))


class LogsApp(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    """
    BINDINGS: list = []

    def __init__(self, page: LogsPage) -> None:
        super().__init__()
        self.logs_page = page
        self.current_page = "logs"
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.logs_page


def mount(page: LogsPage, size: tuple[int, int] = (120, 36)):
    return LogsApp(page).run_test(size=size)


def page_for(folder: Path, **kwargs) -> LogsPage:
    follower = LogFollower(folder)
    follower.select()
    return LogsPage(follower, id="page-logs", classes="page", **kwargs)


# --------------------------------------------------------------------------
# Peaks and the list
# --------------------------------------------------------------------------
def test_peaks_read_the_same_four_line_shapes(tmp_path: Path) -> None:
    write_logs(tmp_path)
    prefill, decode = log_peaks(tmp_path / "m1.log")
    assert prefill == 733
    assert decode == 94.5
    assert format_peak(prefill) == "733.0"
    assert format_peak(decode) == "94.5"
    assert format_peak(None) == "-"

    pair = tmp_path / "pair.log"
    pair.write_text("request prompt 10 cached 0 output 5 prefill 900.0 tok/s decode 120.0 tok/s\n")
    assert log_peaks(pair) == (900.0, 120.0)


def test_log_list_rows_name_kind_model_size_and_both_peaks(tmp_path: Path) -> None:
    write_logs(tmp_path)
    follower = LogFollower(tmp_path)
    entries = follower.files()
    assert [entry.name for entry in entries][0] == "m1.engine.log"
    text = row_text(entries[1], "Qwen test", 90)
    assert "Qwen test" in text
    assert "run" in text and "733" in text and "94.5" in text
    engine = row_text(entries[0], "Qwen test", 90)
    assert "engine" in engine


def test_each_list_kind_gets_one_role_for_its_word() -> None:
    """A failed run is the only red kind; build and previous each say their own."""
    from hyperlab.pages.logs.panels.log_list.panel import kind_role
    from hyperlab.pages.logs.tail import LogFile

    def entry(name: str) -> LogFile:
        return LogFile(Path(name), name, name.split(".")[0], "server", 1, 0.0)

    assert kind_role(entry("run.log")) == "muted"
    assert kind_role(entry("run.log"), failed=True) == "bad"
    assert kind_role(entry("run.previous.log")) == "warn"
    assert kind_role(entry("build-1.log")) == "accent"
    # An engine log is never painted as a failed server run.
    assert kind_role(entry("run.engine.log"), failed=True) == "muted"


def test_the_logs_first_screen_is_the_run_list_newest_first(tmp_path: Path) -> None:
    """The page is a list of runs; Enter opens one and Esc returns to the list."""
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            assert page.open_viewer is False
            assert page.list_panel.display
            assert not page.panel.display
            names = [entry.name for entry in page.follower.files()]
            assert names[0] == "m1.engine.log", names
            assert page.follower.index() == 0

            await pilot.press("enter")
            await pilot.pause()
            assert page.open_viewer is True
            assert page.panel.display
            assert not page.list_panel.display

            await pilot.press("escape")
            await pilot.pause()
            assert page.open_viewer is False
            assert page.list_panel.display
            assert not page.panel.display

    run(check())



def test_copy_sends_the_whole_file_through_the_clipboard(tmp_path: Path) -> None:
    write_logs(tmp_path)
    copied: list[str] = []
    page = page_for(tmp_path, clipboard=copied.append)
    result = page.copy_selected()
    assert result.ok
    assert copied and copied[0] == (tmp_path / "m1.engine.log").read_text(encoding="utf-8")


def test_export_adds_numbered_suffixes_on_a_clash(tmp_path: Path) -> None:
    write_logs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    page = page_for(tmp_path)
    first = page.export_selected(str(out))
    second = page.export_selected(str(out))
    third = page.export_selected(str(out))
    assert first.ok and second.ok and third.ok
    assert (out / "m1.engine.log").is_file()
    assert (out / "m1.engine-2.log").is_file()
    assert (out / "m1.engine-3.log").is_file()
    assert export_name(tmp_path / "m1.engine.log", out).name == "m1.engine-4.log"


# --------------------------------------------------------------------------
# Clear / remove and the running refusal
# --------------------------------------------------------------------------
def test_clear_and_remove_refuse_while_that_model_runs(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path, running_ids=lambda: {"m1"})
    page.follower.select("m1.log")
    assert page.remove_now().ok is False
    assert (tmp_path / "m1.log").is_file()
    assert page.clear_logs().ok is False
    assert len(list(tmp_path.glob("*.log"))) == 4


def test_remove_then_clear_delete_the_files(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path, running_ids=lambda: set())
    page.follower.select("m2.log")
    assert page.remove_now().ok
    assert not (tmp_path / "m2.log").exists()
    assert page.clear_logs().ok
    assert list(tmp_path.glob("*.log")) == []


def test_c_and_delete_ask_first(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path, running_ids=lambda: set())

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("c")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert len(list(tmp_path.glob("*.log"))) == 4

            await pilot.press("delete")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            assert len(list(tmp_path.glob("*.log"))) == 3

    run(check())


# --------------------------------------------------------------------------
# Viewer open / close, per-file h l and layout
# --------------------------------------------------------------------------
def test_enter_opens_escape_closes_and_h_l_step_files(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            assert page.open_viewer is False
            await pilot.press("enter")
            await pilot.pause()
            assert page.open_viewer is True
            first = page.follower.path
            await pilot.press("l")
            await pilot.pause()
            assert page.follower.path != first
            await pilot.press("h")
            await pilot.pause()
            assert page.follower.path == first
            await pilot.press("escape")
            await pilot.pause()
            assert page.open_viewer is False

    run(check())


def test_the_follow_timer_runs_only_in_the_viewer_while_following(
    tmp_path: Path,
) -> None:
    """V-SRV-10: no 0.2 s wake-up in the list, or while follow is off."""
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.2)
            assert page._timer is None  # noqa: SLF001 - the list needs no tick
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.2)
            assert page._timer is not None  # noqa: SLF001
            page.follow(False)
            await pilot.pause(0.2)
            assert page._timer is None  # noqa: SLF001 - paused, nothing to poll
            page.follow(True)
            await pilot.pause(0.2)
            assert page._timer is not None  # noqa: SLF001
            page.display = False
            await pilot.pause(0.2)
            assert page._timer is None  # noqa: SLF001
            page.display = True
            await pilot.pause(0.2)
            assert page._timer is not None  # noqa: SLF001
            page.back()
            await pilot.pause(0.2)
            assert page._timer is None  # noqa: SLF001 - back in the list

    run(check())


def test_logs_page_renders_at_120x36_and_80x24(tmp_path: Path) -> None:
    write_logs(tmp_path)

    async def check(size: tuple[int, int]) -> None:
        page = page_for(tmp_path)
        async with mount(page, size) as pilot:
            await pilot.pause(0.3)
            page.open_file(tmp_path / "m1.log")
            await pilot.pause()
            body = page.query_one("#logs-view")
            assert body.region.right <= size[0]
            assert body.virtual_size.width <= body.size.width
            page.action_close()
            await pilot.pause()
            head = page.query_one("#log-list-head")
            assert head.region.right <= size[0]
            for strip in pilot.app.screen._compositor.render_strips():
                assert len(strip.text.rstrip()) <= size[0], strip.text

    run(check((120, 36)))
    run(check((80, 24)))
    run(check((100, 30)))
    run(check((160, 48)))


def test_the_list_header_has_no_empty_column(tmp_path: Path) -> None:
    """PREFILL and DECODE carry a value or a dash, never nothing, at both widths."""
    from hyperlab.pages.logs.panels.log_list.panel import _name_width, list_header

    write_logs(tmp_path)

    async def check(size: tuple[int, int]) -> None:
        page = page_for(tmp_path)
        async with mount(page, size) as pilot:
            await pilot.pause(0.2)
            page.reload()
            await pilot.pause(0.1)
            width = page.list_panel._width()
            header = str(page.query_one("#log-list-head").render())
            for word in ("MODEL", "KIND", "PREFILL", "DECODE", "WHEN"):
                assert word in header, (size, word, header)
            assert "SIZE" not in header
            assert header == list_header(width), (size, header, list_header(width))

            name = _name_width(width)
            prefill_at = name + 1 + 8 + 1
            decode_at = prefill_at + 8 + 1
            assert page.list_panel.rows, size
            for text in page.list_panel.rows:
                assert text[prefill_at:prefill_at + 8].strip(), (size, text)
                assert text[decode_at:decode_at + 8].strip(), (size, text)
            body = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "PREFILL" in body, size
            assert "DECODE" in body, size

    run(check((120, 36)))
    run(check((80, 24)))


def test_no_log_files_prints_the_old_sentence_not_a_table(tmp_path: Path) -> None:
    empty = tmp_path / "logs"
    empty.mkdir()
    page = page_for(empty)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert not page.query_one("#log-list-head").display
            assert page.query_one("#logs-empty").display
            assert not page.query_one("#log-list-count").display
            assert str(page.query_one("#logs-empty").render()) == "No log yet."
            assert "Start a model from Launchers" in str(
                page.query_one("#logs-empty-note").render()
            )

    run(check())


# --------------------------------------------------------------------------
# Repair round: the viewer scrolls, the poll keeps the offset, focus survives
# --------------------------------------------------------------------------
def big_log(folder: Path, lines: int = 600) -> Path:
    path = folder / "big.log"
    path.write_text(
        "\n".join(f"line {index} answer 41 / 512 0.5 s 81.3 tok/s" for index in range(lines)),
        encoding="utf-8",
    )
    return path


def test_the_viewer_scrolls_with_the_keys_and_the_poll_keeps_the_offset(
    tmp_path: Path,
) -> None:
    write_logs(tmp_path)
    path = big_log(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.3)
            follower = page.follower
            assert follower.rows_back == 0

            assert page.move_cursor(-1) is True
            await pilot.pause()
            assert follower.rows_back == 1
            assert follower.path == path

            assert page.move_cursor(1) is True
            await pilot.pause()
            assert follower.rows_back == 0

            assert page.page_move(-1) is True
            await pilot.pause()
            rows = page.panel.page_rows()
            assert follower.rows_back == rows

            assert page.cursor_home() is True
            await pilot.pause()
            assert follower.rows_back == len(follower.load().lines) - 1
            offset = follower.rows_back
            page.panel.poll()
            await pilot.pause(0.3)
            assert follower.rows_back == offset, "a poll reset the offset"

            assert page.cursor_end() is True
            await pilot.pause()
            assert follower.rows_back == 0 and follower.follow is True

    run(check())


def test_a_click_keeps_the_page_focus_so_its_keys_still_work(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.click("#logs-list", offset=(3, 3))
            await pilot.pause(0.2)
            assert page.has_focus
            selected = page.follower.index()
            assert selected == 3, "the click did not select the row under it"

            await pilot.press("enter")
            await pilot.pause(0.3)
            assert page.open_viewer is True
            assert page.has_focus

            before = page.follower.follow
            await pilot.press("f")
            await pilot.pause(0.2)
            assert page.follower.follow is not before

            await pilot.press("escape")
            await pilot.pause(0.3)
            assert page.open_viewer is False
            assert page.has_focus

    run(check())


def test_delete_after_a_click_asks_before_it_unlinks(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path, running_ids=lambda: set())

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.click("#logs-list", offset=(3, 1))
            await pilot.pause(0.2)
            before = sorted(item.name for item in tmp_path.glob("*.log"))
            await pilot.press("delete")
            await pilot.pause(0.2)
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause(0.2)
            assert sorted(item.name for item in tmp_path.glob("*.log")) == before

    run(check())


def test_opening_the_list_reads_peaks_only_for_the_rows_on_screen(
    tmp_path: Path, monkeypatch
) -> None:
    import hyperlab.pages.logs.panels.log_list.panel as list_panel

    calls: list[Path] = []
    original = list_panel.log_peaks

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(list_panel, "log_peaks", counted)
    for index in range(60):
        (tmp_path / f"run-{index}.log").write_text(
            f" req 1 0 1 ms 661 tok/s 81.3 tok/s\nline {index}\n", encoding="utf-8"
        )
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 24)) as pilot:
            await pilot.pause(0.2)
            page.reload()
            for _ in range(60):
                if calls:
                    break
                await pilot.pause(0.05)
            await pilot.pause(0.3)
            assert calls, "no peak was read at all"
            assert len(set(calls)) < 60, len(set(calls))
            assert len(calls) <= 40, len(calls)

    run(check())


def test_level_search_and_follow_are_visible_on_screen(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.2)
            page.search("tok/s")
            await pilot.pause(0.2)
            head = str(page.query_one("#log-file-line").render())
            assert "SEARCH" in head and "tok/s" in head, head
            assert "level all (v)" in head, head
            page.cycle_level()
            await pilot.pause(0.2)
            head = str(page.query_one("#log-file-line").render())
            assert "level warn+err (v)" in head, head

            page.set_level("request")
            page.follow(False)
            await pilot.pause(0.2)
            status = str(page.query_one("#log-status").render())
            assert "paused" in status, status

            page.action_close()
            await pilot.pause(0.2)
            note = page.query_one("#log-list-note")
            text = str(note.render())
            assert note.display
            assert "level" in text and "search" in text and "follow" in text, text

    run(check())


def test_a_level_with_no_line_says_so_instead_of_empty(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(tmp_path / "m2.log")
            page.set_level("warn+err")
            await pilot.pause(0.2)
            text = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "no line at this level" in text, text
            assert "lines hidden" in text, text
            assert "The file is empty." not in text, text

    run(check())


# --------------------------------------------------------------------------
# Owner bug: the timer must not blink the page or reset navigation
# --------------------------------------------------------------------------
def test_a_tick_appends_only_and_keeps_scroll_focus_and_navigation(
    tmp_path: Path,
) -> None:
    write_logs(tmp_path)
    path = tmp_path / "huge.log"
    path.write_text("\n".join("x" * 1000 for _ in range(4200)), encoding="utf-8")
    assert path.stat().st_size > 4 * 1024 * 1024
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.3)
            body = page.query_one("#logs-view")

            assert page.move_cursor(-1) is True
            await pilot.pause(0.2)
            offset = page.follower.rows_back
            assert offset == 1

            calls = {"write": 0, "clear": 0}
            real_write, real_clear = body.write, body.clear

            def counted_write(*args, **kwargs):
                calls["write"] += 1
                return real_write(*args, **kwargs)

            def counted_clear(*args, **kwargs):
                calls["clear"] += 1
                return real_clear(*args, **kwargs)

            body.write = counted_write  # type: ignore[method-assign]
            body.clear = counted_clear  # type: ignore[method-assign]

            page.panel.poll()

            for _ in range(4):
                page.panel.poll()
                await pilot.pause(0.1)
            assert calls == {"write": 0, "clear": 0}, calls
            assert page.follower.rows_back == offset
            assert page.has_focus
            assert "paused" in str(page.query_one("#log-status").render())

            # Navigation keeps working while the timer runs.
            assert page.move_cursor(-1) is True
            await pilot.pause(0.4)
            assert page.follower.rows_back == offset + 1
            assert page.has_focus

            # The list is not rewritten either when nothing changed.  Any peek
            # worker from the open file must finish first, or its own reload
            # lands between the two counted ones.
            page.action_close()
            await pilot.app.workers.wait_for_complete()
            await pilot.pause(0.2)
            # A peak peek may post its own repaint from a thread; let the last
            # one land so the two counted reloads below start from a clean state.
            for _ in range(20):
                if page.list_panel._signature is not None:  # noqa: SLF001
                    break
                await pilot.pause(0.05)
            listing = page.query_one("#logs-list")
            writes = {"n": 0}
            real_list_write = listing.write

            def list_write(*args, **kwargs):
                writes["n"] += 1
                return real_list_write(*args, **kwargs)

            listing.write = list_write  # type: ignore[method-assign]
            page.list_panel.reload()
            page.list_panel.reload()
            assert writes["n"] == 0, writes

    run(check())


# --------------------------------------------------------------------------
# A file that vanishes mid-view is not a live log
# --------------------------------------------------------------------------
def test_a_vanished_log_says_gone_and_never_follows(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.3)
            (tmp_path / "m1.log").unlink()
            page.panel.poll(force=True)
            await pilot.pause(0.2)

            status = str(page.query_one("#log-status").render())
            assert "gone" in status, status
            assert "following" not in status, status

            body = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "gone" in body, body

    run(check())


# --------------------------------------------------------------------------
# Owner UX pass 1d: search filters, filters clear, traceback, wrap, list facts
# --------------------------------------------------------------------------
def ui_log(folder: Path) -> Path:
    """120 lines with one error at 100 and three long lines."""
    lines = [f"hyper: step {index} of 120" for index in range(120)]
    lines[99] = "ERROR: RuntimeError while reading the weights"
    lines[40] = "answer " + "z" * 500 + " END-OF-LONG-LINE"
    path = folder / "ui.log"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_search_filters_the_view_to_hits_with_context(tmp_path: Path) -> None:
    write_logs(tmp_path)
    path = ui_log(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.2)

            result = page.search("RuntimeError")
            await pilot.pause(0.2)
            assert result.ok
            view = page.follower.load()
            assert view.match_count == 1
            assert view.follow is False
            assert 0 < len(view.window) <= 2 * SEARCH_CONTEXT + 1, view.window
            assert any("RuntimeError" in line for line in view.window)
            head = str(page.query_one("#log-file-line").render())
            assert "SEARCH" in head and "line 100" in head, head

            body = page.query_one("#logs-view")
            shown = "\n".join(strip.text for strip in body.lines)
            assert "RuntimeError" in shown, shown
            assert "step 1 of 120" not in shown, shown

    run(check())


def test_a_search_with_no_line_says_no_match_on_screen(tmp_path: Path) -> None:
    write_logs(tmp_path)
    path = ui_log(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.2)

            result = page.search("nothing-here-at-all")
            await pilot.pause(0.2)
            assert result.ok is False
            head = str(page.query_one("#log-file-line").render())
            assert "NO MATCH" in head, head
            body = page.query_one("#logs-view")
            shown = "\n".join(strip.text for strip in body.lines)
            assert "no line matches" in shown, shown
            assert "step 1 of 120" not in shown, shown

    run(check())


def test_next_match_moves_the_view_to_the_next_hit(tmp_path: Path) -> None:
    write_logs(tmp_path)
    lines = [f"hyper: step {index} of 120" for index in range(120)]
    lines[9] = "ERROR at the first place"
    lines[109] = "ERROR at the second place"
    path = tmp_path / "hits.log"
    path.write_text("\n".join(lines), encoding="utf-8")
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.2)
            assert page.search("ERROR").ok
            await pilot.pause(0.2)
            body = page.query_one("#logs-view")
            shown = "\n".join(strip.text for strip in body.lines)
            assert "first place" in shown and "second place" not in shown, shown

            assert page.step_match(1).ok
            await pilot.pause(0.2)
            shown = "\n".join(strip.text for strip in body.lines)
            assert "second place" in shown and "first place" not in shown, shown

    run(check())


def test_search_and_level_belong_to_the_file_they_were_set_on(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.2)
            page.search("tok/s")
            page.set_level("request")
            await pilot.pause(0.2)
            assert page.follower.search == "tok/s"
            assert page.follower.level == "request"

            page.step_file(1)
            await pilot.pause(0.2)
            assert page.follower.search == ""
            assert page.follower.level == "all"
            head = str(page.query_one("#log-file-line").render())
            assert "SEARCH" not in head, head
            assert "level all (v)" in head, head

    run(check())


def test_traceback_rows_stay_error_until_the_blank_line(tmp_path: Path) -> None:
    write_logs(tmp_path)
    path = tmp_path / "trace.log"
    path.write_text(
        "\n".join(
            [
                "ERROR: model architecture refused (inkling2_loop)",
                "Traceback (most recent call last):",
                '  File "serve/server.py", line 812, in <module>',
                "    raise SystemExit(start_engine(cfg))",
                "RuntimeError: engine exited with code 1",
                "",
                "ordinary line after it",
            ]
        ),
        encoding="utf-8",
    )
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.2)
            body = page.query_one("#logs-view")
            shown = "\n".join(strip.text for strip in body.lines)
            assert "ERROR File" in shown, shown
            assert "ERROR raise" in shown, shown
            assert "ERROR RuntimeError" in shown, shown
            assert "INFO  ordinary line after it" in shown, shown

    run(check())


def test_a_long_line_can_be_wrapped_and_its_end_read(tmp_path: Path) -> None:
    write_logs(tmp_path)
    path = ui_log(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.open_file(path)
            await pilot.pause(0.2)
            body = page.query_one("#logs-view")

            async def until(want: bool) -> str:
                # The view is repainted on the panel's own tick, so wait for the
                # state instead of assuming one pause is enough.
                for _ in range(40):
                    if body.wrap is want:
                        break
                    await pilot.pause(0.05)
                assert body.wrap is want, body.wrap
                return "\n".join(strip.text for strip in body.lines)

            # Wrapping is the default: a log line is evidence, read in full.
            shown = await until(True)
            assert "END-OF-LONG-LINE" in shown, shown

            page.action_wrap()
            shown = await until(False)
            assert "END-OF-LONG-LINE" not in shown, shown

            await pilot.press("W")
            shown = await until(True)
            assert "END-OF-LONG-LINE" in shown, shown

    run(check())


def test_the_list_says_how_many_and_marks_the_failed_run(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path, failed_ids=lambda: {"m2"})

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause(0.2)
            count = page.query_one("#log-list-count")
            assert count.display
            assert str(count.render()) == "4 logs, newest first"
            rows = page.list_panel.rows
            m2 = [row for row in rows if row.startswith("m2")]
            assert m2 and "failed" in m2[0], rows
            others = [row for row in rows if not row.startswith("m2")]
            assert all("failed" not in row for row in others), rows

    run(check())


def test_a_too_small_window_hides_the_page_body(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.screen.add_class("-too-small")
            page.reload()
            await pilot.pause(0.1)
            assert not page.list_panel.display
            assert not page.panel.display

            page.screen.remove_class("-too-small")
            page.reload()
            await pilot.pause(0.1)
            assert page.list_panel.display
            assert not page.panel.display

    run(check())


def test_a_60x20_window_hides_the_page_body_on_its_own(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (60, 20)) as pilot:
            await pilot.pause(0.3)
            assert not page.list_panel.display
            assert not page.panel.display
            text = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "MODEL" not in text, text
            assert "PREFILL" not in text, text

    run(check())


def test_each_run_row_names_its_context_and_a_dash_without_one(
    tmp_path: Path,
) -> None:
    """One row tells when, model, both peaks and the context the run used."""
    import json

    logs = tmp_path / "logs"
    write_logs(logs)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "m1.json").write_text(
        json.dumps({"args": ["--model", "m1.gguf", "--max-context", "131072"]}),
        encoding="utf-8",
    )

    async def check(size: tuple[int, int]) -> None:
        current = page_for(logs)
        async with mount(current, size) as pilot:
            await pilot.pause(0.3)
            current.reload()
            await pilot.pause(0.2)
            header = str(current.query_one("#log-list-head").render())
            assert "CTX" in header, header
            rows = current.list_panel.rows
            m1 = [row for row in rows if row.startswith("m1")]
            assert m1, rows
            assert all("131,072" in row for row in m1), m1
            m2 = [row for row in rows if row.startswith("m2")]
            assert m2 and m2[0].rstrip().endswith("-"), rows
            body = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "131,072" in body, body
            for strip in pilot.app.screen._compositor.render_strips():
                assert len(strip.text.rstrip()) <= size[0], strip.text

    run(check((120, 36)))
    run(check((80, 24)))


def test_an_opened_log_from_another_pc_shows_one_note_in_the_header(
    tmp_path: Path,
) -> None:
    """V-OS-02: the viewer says the config is foreign once, and still reads."""
    import json
    from types import SimpleNamespace

    logs = tmp_path / "logs"
    write_logs(logs)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    other = tmp_path / "other-pc" / "HyperStrata" / "dev"
    config = run_dir / "m1.json"
    config.write_text(json.dumps({"cwd": str(other)}), encoding="utf-8")
    page = page_for(logs)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.app.lab_paths = SimpleNamespace(
                dev_root=tmp_path / "dev",
                lab_home=tmp_path / "lab",
                logs_dir=logs,
            )
            page.open_file(logs / "m1.log")
            head = ""
            for _ in range(40):
                head = str(page.query_one("#log-file-line").render())
                if "another PC" in head:
                    break
                await pilot.pause(0.05)
            assert "another PC" in head, head
            assert str(other) in head, head
            assert head.count("another PC") == 1, head
            # The note sits above the lines; it does not stop the read.
            assert page.query_one("#logs-view").lines

            # A config that points inside this lab says nothing.
            config.write_text(
                json.dumps({"cwd": str(tmp_path / "dev")}), encoding="utf-8"
            )
            page.panel.poll(force=True)
            await pilot.pause(0.1)
            head = str(page.query_one("#log-file-line").render())
            assert "another PC" not in head, head

    run(check())


# --------------------------------------------------------------------------
# Resize: the header repaints at the new width and the selection stays seen
# --------------------------------------------------------------------------
def test_a_resize_repaints_every_column_at_the_new_width(tmp_path: Path) -> None:
    """Wide -> narrow: PREFILL, DECODE, WHEN and CTX stay on the header."""
    from hyperlab.pages.logs.panels.log_list.panel import (
        _name_width,
        list_header,
    )

    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause(0.2)
            await pilot.resize_terminal(80, 24)
            await pilot.pause(0.4)
            width = page.list_panel._width()
            header = str(page.query_one("#log-list-head").render())
            assert header == list_header(width), (header, list_header(width))
            for word in ("MODEL", "KIND", "PREFILL", "DECODE", "WHEN", "CTX"):
                assert word in header, (word, header)
            assert len(header.rstrip()) <= 80, header
            name = _name_width(width)
            prefill_at = name + 1 + 8 + 1
            decode_at = prefill_at + 8 + 1
            for text in page.list_panel.rows:
                assert text[prefill_at:prefill_at + 8].strip(), text
                assert text[decode_at:decode_at + 8].strip(), text
            body = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "PREFILL" in body and "DECODE" in body, body

    run(check())


def test_a_shorter_window_keeps_the_selected_row_on_screen(
    tmp_path: Path,
) -> None:
    """A height-only resize rescrolls the list; the cursor is never lost."""
    for index in range(30):
        path = tmp_path / f"run-{index:02d}.log"
        path.write_text("answer 41 / 512 0.5 s 81.3 tok/s\n", encoding="utf-8")
        os.utime(path, (1000 + index, 1000 + index))
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.4)
            page.reload()
            await pilot.pause(0.2)
            page.cursor_end()
            await pilot.pause(0.2)
            selected = page.follower.index()
            assert selected == 29
            await pilot.resize_terminal(120, 24)
            await pilot.pause(0.4)
            body = page.query_one("#logs-list")
            top = int(body.scroll_offset.y)
            assert top <= selected < top + int(body.size.height), (
                top,
                body.size.height,
                selected,
            )

    run(check())


# --------------------------------------------------------------------------
# Viewer states: no file, unreadable, and the one status line
# --------------------------------------------------------------------------
def test_an_empty_log_folder_opens_on_its_next_action_not_1_of_0(
    tmp_path: Path,
) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.action_open()
            await pilot.pause(0.2)
            assert page.open_viewer is True
            for entry in tmp_path.glob("*.log"):
                entry.unlink()
            page.panel.poll(force=True)
            await pilot.pause(0.2)
            head = str(page.query_one("#log-file-line").render())
            assert "1 of 0" not in head, head
            body = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "No log file in the log folder" in body, body
            assert "Start a model from Launchers" in body, body

    run(check())


def test_a_log_that_cannot_be_read_says_so_on_screen(tmp_path: Path) -> None:
    """A failed read is the error state, never the empty-file sentence."""
    write_logs(tmp_path)

    def denied(path, max_lines=400):
        raise PermissionError(13, "Permission denied")

    follower = LogFollower(tmp_path, reader=denied)
    follower.select("m1.log")
    page = LogsPage(follower, id="page-logs", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.2)
            status = str(page.query_one("#log-status").render())
            assert "cannot be read" in status, status
            assert "Permission denied" in status, status
            body = "\n".join(
                strip.text for strip in pilot.app.screen._compositor.render_strips()
            )
            assert "The log cannot be read" in body, body
            assert "The file is empty." not in body, body

    run(check())


def test_the_viewer_status_names_the_file_once_without_the_pause(
    tmp_path: Path,
) -> None:
    """The pause is on the viewer's own line; the shell row must not repeat it."""
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.2)
            page.move_cursor(-1)
            await pilot.pause(0.2)
            hint = page.selection_hint()
            assert hint == "reading m1.log", hint
            assert "paused" not in hint.lower(), hint
            assert "paused" in str(page.query_one("#log-status").render())

    run(check())


# --------------------------------------------------------------------------
# Every key on the map is a real action on this page, and only once
# --------------------------------------------------------------------------
def test_the_logs_keys_it_names_are_the_keys_it_binds() -> None:
    from hyperlab import keymap
    from hyperlab.pages.logs.page import LogsPage as Page

    bindings = {str(row.key): row.action for row in Page.BINDINGS}
    named = {
        row.key: row.action
        for row in keymap.screen_keys("logs")
        if row.key not in keymap.RESERVED_APP_KEYS
    }
    assert bindings == named
    assert [str(row.key) for row in Page.BINDINGS].count("W") == 1
    # x stops the model and Del belongs to the shell; neither is a Logs verb.
    assert "x" not in bindings
    for action in bindings.values():
        assert callable(getattr(Page, f"action_{action}", None)), action
    assert set(bindings).isdisjoint(keymap.RESERVED_APP_KEYS)


def test_slash_and_e_open_their_prompt_on_the_keys(tmp_path: Path) -> None:
    write_logs(tmp_path)
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("slash")
            await pilot.pause(0.2)
            assert type(page.app.screen).__name__ == "SearchPrompt"
            await pilot.press("escape")
            await pilot.pause(0.2)
            await pilot.press("e")
            await pilot.pause(0.2)
            assert type(page.app.screen).__name__ == "FolderPrompt"
            await pilot.press("escape")
            await pilot.pause(0.2)

    run(check())


def test_the_letter_verbs_fire_on_their_own_keys(tmp_path: Path) -> None:
    """v, n, p, r and y are real keys, not just callable methods."""
    write_logs(tmp_path)
    copied: list[str] = []
    page = page_for(tmp_path, clipboard=copied.append)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            before = page.follower.level
            await pilot.press("v")
            await pilot.pause(0.2)
            assert page.follower.level != before

            notes: list[str] = []
            page.notify = lambda message, **kwargs: notes.append(str(message))  # type: ignore[method-assign]
            await pilot.press("n")
            await pilot.pause(0.2)
            assert any("match" in note for note in notes), notes
            await pilot.press("p")
            await pilot.pause(0.2)
            assert len(notes) >= 2, notes

            reloads: list[bool] = []
            real_reload = page.reload

            def counted_reload() -> None:
                reloads.append(True)
                real_reload()

            page.reload = counted_reload  # type: ignore[method-assign]
            await pilot.press("r")
            await pilot.pause(0.2)
            assert reloads, "r did not reload the page"

            await pilot.press("y")
            await pilot.pause(0.2)
            assert copied, "y did not copy the selected log"

    run(check())


def test_the_viewer_appends_the_window_delta_instead_of_repainting() -> None:
    """V-SRV-13: a full 400-line window that slides by one appends one row."""
    from hyperlab.pages.logs.panels.log_stream.panel import LogStreamPanel

    panel = LogStreamPanel(object())
    panel._total = 400  # noqa: SLF001 - the paint model is the test's subject
    panel._source_lines = [f"line-{index}" for index in range(1, 401)]  # noqa: SLF001
    window = [f"line-{index}" for index in range(2, 402)]
    assert panel._delta(window) == ["line-401"]  # noqa: SLF001
    # The caller records the painted window; the same window is then no work.
    panel._source_lines = window  # noqa: SLF001
    assert panel._delta(window) == []  # noqa: SLF001
    # A file that moved more than a window cannot be appended: repaint.
    assert panel._delta([f"line-{index}" for index in range(900, 1300)]) is None  # noqa: SLF001


def test_the_log_caches_are_bounded_and_least_recently_used() -> None:
    """V-SRV-14: one documented size, and a hot entry is not evicted first."""
    from collections import OrderedDict

    from hyperlab.pages.logs.tail import (
        CONTEXT_CACHE_SIZE,
        PEAK_CACHE_SIZE,
        READ_CACHE_SIZE,
        _lru_get,
        _lru_put,
    )

    assert min(READ_CACHE_SIZE, PEAK_CACHE_SIZE, CONTEXT_CACHE_SIZE) >= 8
    cache: OrderedDict = OrderedDict()
    _lru_put(cache, "a", 1, 2)
    _lru_put(cache, "b", 2, 2)
    assert _lru_get(cache, "a") == 1  # a is hot again
    _lru_put(cache, "c", 3, 2)
    assert "b" not in cache and "a" in cache and "c" in cache


def test_the_list_header_keeps_every_column_at_the_real_inner_width() -> None:
    """The page body has a two-cell gutter, so 80 columns leaves 78 cells."""
    from hyperlab.pages.logs.panels.log_list.panel import list_header

    for width in (78, 80, 96, 98, 118, 158):
        header = list_header(width)
        for word in ("MODEL", "KIND", "PREFILL", "DECODE", "WHEN", "CTX"):
            assert word in header, (width, word, header)
        assert len(header) <= width, (width, header)


