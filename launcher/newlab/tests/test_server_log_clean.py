"""Inference records: one row per request, no engine text, no option-list wall.

The Server page used to print the engine and server logs side by side: a
``hyper:`` tag on every row, ten ``load: N%`` rows saying one thing, and a
failed start that dumped the engine's 130-row option list into the feed.  The
page is now an inference surface: only finished requests (plus a ready marker
and a failure) become rows.  These tests pin that split: a request row carries
the three rates, and engine text stays in the file log.
"""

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

from hyperlab.pages.server.inference import (  # noqa: E402
    Event,
    Request,
    scan,
    summarise,
)
from hyperlab.pages.server.line_view import DOT, request_text  # noqa: E402
from hyperlab.pages.server.page import ServerPage  # noqa: E402
from hyperlab.pages.server.panels.stream.panel import InferencePanel  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402

from test_server_page import mount, request_line, service  # noqa: E402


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
# One record per request
# --------------------------------------------------------------------------
def test_a_request_is_one_record_with_its_measured_numbers() -> None:
    request = scan([REQUEST]).records[0]
    assert isinstance(request, Request)
    assert request.prompt == 14259
    assert request.reused == 0
    assert round(request.read_ms) == 7169
    assert request.prefill == 1989.0
    assert request.output == 68
    assert request.decode == 95.2
    assert request.drafts_ok == 42 and request.drafts_all == 51
    assert round(request.total_ms) == 7883


def test_the_request_row_names_prefill_decode_and_the_total() -> None:
    request = scan([REQUEST]).records[0]
    row = request_text(request, "sand", width=120)[0].plain
    assert "14,259 tok" in row, row
    assert "1,989 t/s" in row, row
    assert "68 tok" in row, row
    assert "95.2 t/s" in row, row
    assert "7.9 s" in row, row
    # The row is a record, not a log line: no engine tag, no raw request text.
    assert "hyper" not in row and "strata serve:" not in row


def test_a_request_row_paints_its_rates_with_the_theme_roles() -> None:
    request = scan([REQUEST]).records[0]
    text = request_text(request, "sand", width=120)[0]
    spans = {span.style for span in text.spans}
    assert palette.colour("sand", "accent") in spans
    assert palette.colour("sand", "accent2") in spans


def test_cache_reuse_and_total_are_a_share_of_the_prompt() -> None:
    request = scan(
        [
            "strata serve: prompt 1000 tokens = 750 reused + 250 read in 100 ms "
            "(2500.0 tok/s), 40 generated in 400 ms (100.0 tok/s)"
        ]
    ).records[0]
    assert request.cache_percent == 75.0
    summary = summarise([request])
    assert summary.cache_percent == 75.0
    assert summary.prefill == 2500.0 and summary.decode == 100.0


# --------------------------------------------------------------------------
# The three noisy shapes never become rows
# --------------------------------------------------------------------------
def test_a_progress_run_is_not_a_row() -> None:
    rows = scan(
        [
            "hyper: load: 0% (weights)",
            "hyper: load: 50% (weights)",
            "hyper: load: 100% (weights)",
            "hyper: load: weights mapped in 2.5 s",
            "hyper: load: 0% (warm)",
            "hyper: load: 100% (warm)",
        ]
    ).records
    assert rows == ()
    assert summarise(rows).requests == 0


def test_the_engine_option_list_collapses_to_the_one_failure() -> None:
    raw = (
        ["hyper: unknown option --mmproj", "usage: hyper --model FILE.gguf"]
        + [f"  --flag-{index} N     what flag {index} does" for index in range(130)]
        + ["environment: STRATA_X=1  something"]
        + [ENGINE_START]
    )
    rows = scan(raw).records
    # One failure row and one ready row; 131 help lines are not the page's job.
    assert [row.word for row in rows] == ["FAILED", "READY"], [str(row) for row in rows]
    joined = "\n".join(str(row) for row in rows)
    assert "--flag-1 " not in joined
    assert "what flag 5 does" not in joined


def test_a_help_hint_is_not_a_fact() -> None:
    row_text = (
        "hyper: STRATA_FATTN: prompt attention through llama.cpp's "
        "flash-attention kernel (STRATA_FATTN=0 turns it off)"
    )
    assert scan([row_text]).records == ()


def test_a_windows_error_code_in_a_notice_is_not_a_failure_row() -> None:
    line = (
        "hyper: 7.6 of the 14.8 GiB of experts outside VRAM held in RAM; "
        "VirtualLock refused the rest (error 1453), so they stay in the file cache"
    )
    assert scan([line]).records == ()


def test_a_line_this_module_does_not_know_is_ignored() -> None:
    assert scan(["some program said something plain"]).records == ()


# --------------------------------------------------------------------------
# The panel and the page
# --------------------------------------------------------------------------
def test_the_stream_window_holds_records_and_scrolls_in_them(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    svc.task_lines = [request_line(index) for index in range(13)]
    panel = InferencePanel(svc)
    rows = panel.window()
    assert len(rows) == 13
    assert isinstance(rows[-1], Request)
    assert panel.rows_back == 0
    assert panel.scroll(1) is True
    assert panel.rows_back == 1


def test_the_running_page_never_paints_the_raw_engine_text(tmp_path: Path) -> None:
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
            body = page.query_one("#server-stream", RichLog)
            shown = "\n".join(strip.text for strip in body.lines)
            assert "hyper:" not in shown, shown
            assert "(weights)" not in shown, shown
            assert "14,259 tok" in shown, shown
            assert "1,989 t/s" in shown and "95.2 t/s" in shown, shown
            # A failure is a row with its word, never a silent drop.
            assert "READY" in shown, shown
            # The raw engine log is still one key away, in this tab.
            page.action_open_logs()
            await pilot.pause()
            assert page.view == "files"

    run(check())


def test_a_failed_request_state_says_failed_with_its_reason(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        request_line(0),
        "error: the engine refused --foo",
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            rows = page.stream.rows()
            failures = [row for row in rows if isinstance(row, Event)]
            assert failures and failures[-1].word == "FAILED"
            note = str(page.query_one("#server-stream-note").render())
            assert "refused --foo" in note, note

    run(check())


def test_the_newest_error_of_an_older_run_does_not_stick(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        "hyper: unknown option --mmproj",
        ENGINE_START,
        "hyper: lookup guesses on",
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            note = str(page.query_one("#server-stream-note").render())
            assert "unknown option" not in note, note

    run(check())
