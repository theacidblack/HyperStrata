"""Run-log cleaning: one row per fact, no doubled tag, no option-list wall."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from textual.widgets import RichLog

TESTS_DIR = Path(__file__).resolve().parent
NEWLAB_DIR = TESTS_DIR.parent
for folder in (str(NEWLAB_DIR), str(TESTS_DIR)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from hyperlab.pages.server.line_view import RunRow, line_text  # noqa: E402
from hyperlab.pages.server.panels.feed.panel import FeedPanel  # noqa: E402
from hyperlab.pages.server.page import ServerPage  # noqa: E402
from hyperlab.pages.server.run_lines import (  # noqa: E402
    DOT,
    clean_line,
    clean_lines,
    strip_hint,
)
from hyperlab.tokens import palette  # noqa: E402

from test_server_page import mount, service  # noqa: E402


def run(coro):
    return asyncio.run(coro)


ENGINE_START = (
    "[hyper] 2026-12-01 19:36:41 engine started: "
    r"D:\dev\build\hyper.exe --serve --model m.gguf "
    "--max-context 131072 --kv q4_0 --threads 6"
)
REQUEST = (
    "strata serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms "
    "(1989.0 tok/s), 68 generated in 714 ms (95.2 tok/s), drafts accepted 42 of 51"
)


# --------------------------------------------------------------------------
# The tag is written once
# --------------------------------------------------------------------------
def test_the_engine_tag_and_the_stamp_move_out_of_the_body() -> None:
    row = clean_line(ENGINE_START)
    assert isinstance(row, RunRow)
    assert row.clock == "19:36:41"
    assert str(row).startswith("engine started"), row
    assert "hyper.exe" not in str(row)
    assert "ctx 131,072" in str(row) and "kv q4_0" in str(row)


def test_a_server_tag_is_read_as_the_kind_not_repeated_in_the_body() -> None:
    row = clean_line("  load   profile matched  2,017 hot + 166 used of 2,183")
    assert row.kind == "load"
    assert str(row).startswith("profile matched"), row
    assert "load" not in str(row).split()[0]


def test_the_engine_prefix_goes() -> None:
    row = clean_line("hyper: lookup guesses on")
    assert str(row) == "lookup guesses on"
    assert row.kind == "info"


# --------------------------------------------------------------------------
# The request line is the one a reader scans for
# --------------------------------------------------------------------------
def test_a_request_becomes_one_row_with_its_three_rates() -> None:
    row = clean_line(REQUEST)
    assert row.kind == "chat"
    assert str(row) == (
        f"prompt 14,259 tok{DOT}read 1,989 tok/s{DOT}answer 95.2 tok/s{DOT}drafts 42/51"
    ), row


def test_a_request_row_paints_its_numbers_in_the_accent() -> None:
    row = clean_line(REQUEST)
    text = line_text(row, "sand", width=100)
    spans = {span.style for span in text.spans}
    assert palette.colour("sand", "accent") in spans
    assert "CHAT " in text.plain, text.plain


# --------------------------------------------------------------------------
# The three noisy shapes collapse
# --------------------------------------------------------------------------
def test_a_progress_run_is_one_row_at_its_last_percentage() -> None:
    rows = clean_lines(
        [
            "hyper: load: 0% (weights)",
            "hyper: load: 50% (weights)",
            "hyper: load: 100% (weights)",
            "hyper: load: weights mapped in 2.5 s",
            "hyper: load: 0% (warm)",
            "hyper: load: 100% (warm)",
        ]
    )
    texts = [str(row) for row in rows]
    assert texts == [
        "loading weights  100%",
        "weights mapped in 2.5 s",
        "warming experts  100%",
    ], texts
    assert all(row.kind == "load" for row in rows)


def test_the_engine_option_list_is_one_row_not_a_wall() -> None:
    raw = (
        ["hyper: unknown option --mmproj", "usage: hyper --model FILE.gguf"]
        + [f"  --flag-{index} N     what flag {index} does" for index in range(130)]
        + ["environment: STRATA_X=1  something"]
        + ["[hyper] 2026-12-01 19:36:41 engine started: hyper.exe --serve"]
    )
    rows = clean_lines(raw)
    texts = [str(row) for row in rows]
    assert texts[1] == "engine printed its option list  (131 rows; open Logs for the text)", texts
    # The option list is one row, then a blank row, then the next run.
    assert len(rows) == 4, texts
    assert rows[0].kind == "error"
    assert texts[2] == "" and texts[3] == "engine started"


def test_the_strata_help_hint_is_not_a_fact() -> None:
    line = (
        "hyper: STRATA_FATTN: prompt attention through llama.cpp's "
        "flash-attention kernel (STRATA_FATTN=0 turns it off)"
    )
    assert str(clean_line(line)) == (
        "STRATA_FATTN: prompt attention through llama.cpp's flash-attention kernel"
    )
    tail = "tail skip 2: an expert is left out; STRATA_ROUTE_TAIL_SKIP=0 turns it off"
    assert strip_hint(tail) == "tail skip 2: an expert is left out"
    # A cut at a "; " must not leave the opening "(" of a longer clause behind.
    assert strip_hint("used as stored (assumed from the arch 'x'; STRATA_A=1 overrides it)") == (
        "used as stored"
    )


def test_a_windows_error_code_in_a_notice_is_not_an_error_row() -> None:
    line = (
        "hyper: 7.6 of the 14.8 GiB of experts outside VRAM held in RAM; "
        "VirtualLock refused the rest (error 1453), so they stay in the file cache"
    )
    row = clean_line(line)
    assert row.kind == "info", row
    assert "VirtualLock" in str(row)


def test_a_long_absolute_path_keeps_only_the_file_name() -> None:
    row = clean_line(
        r"hyper: D:\Models\Qwen.gguf: ssm_a is read as the decay rate, used as stored"
    )
    assert str(row).startswith("Qwen.gguf: ssm_a"), row
    assert "Models" not in str(row)


def test_a_server_row_that_repeats_an_engine_row_is_dropped() -> None:
    rows = clean_lines(
        [
            "hyper: load: reading 3.9 GiB for the card",
            "hyper: expert profile: matched, 2 min, 2017 hot",
            "  load   reading the weights   the first start takes a minute or two",
            "  load   profile matched  2,017 hot + 166 used of 2,183   2.1 d",
            "  info   sampling  temp 0.6  top_p 0.95",
        ]
    )
    texts = [str(row) for row in rows]
    assert not any(text.startswith("reading the weights") for text in texts), texts
    assert not any(text.startswith("profile matched") for text in texts), texts
    assert any(text.startswith("sampling") for text in texts), texts


def test_a_line_this_module_does_not_know_passes_through() -> None:
    row = clean_line("some program said something plain")
    assert str(row) == "some program said something plain"
    assert row.kind == "info"


# --------------------------------------------------------------------------
# The panel feeds the cleaned rows, and scrolls in them
# --------------------------------------------------------------------------
def test_the_feed_window_holds_cleaned_rows_and_scrolls_in_them(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    svc.task_lines = [
        "hyper: load: 0% (weights)",
        "hyper: load: 100% (weights)",
        "hyper: load: weights mapped in 2.5 s",
    ] + [f"line {index}" for index in range(10)]
    panel = FeedPanel(svc)
    rows = panel.window()
    assert str(rows[0]) == "loading weights  100%"
    assert isinstance(rows[-1], RunRow)
    assert panel.rows_back == 0
    # One row was removed, so the scroll counts 12 rows, not 13 lines.
    assert panel.scroll(1) is True
    assert str(panel.window()[-1]) == "line 8"


def test_the_running_page_never_paints_the_raw_prefix_or_the_progress_spam(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        "hyper: load: 0% (weights)",
        "hyper: load: 100% (weights)",
        ENGINE_START,
        REQUEST,
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            body = page.query_one("#server-feed", RichLog)
            shown = "\n".join(strip.text for strip in body.lines)
            assert "hyper:" not in shown, shown
            assert "(weights)" not in shown, shown
            assert "prompt 14,259 tok" in shown, shown
            assert "engine started" in shown, shown
            assert "CHAT" in shown and "LOAD" in shown, shown

    run(check())


def test_the_newest_error_of_an_older_run_does_not_stick(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        "hyper: unknown option --mmproj",
        "[hyper] 2026-12-01 19:36:41 engine started: hyper.exe --serve",
        "hyper: lookup guesses on",
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            note = str(page.query_one("#server-feed-note").render())
            assert "unknown option" not in note, note

    run(check())
