"""Server and Logs watching surfaces: kinds, fixed columns, n/a, breakpoints."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from textual.widgets import RichLog

TESTS_DIR = Path(__file__).resolve().parent
NEWLAB_DIR = TESTS_DIR.parent
for folder in (str(NEWLAB_DIR), str(TESTS_DIR)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from hyperlab.pages.logs.line_view import (  # noqa: E402
    BODY_ROLE,
    ELLIPSIS,
    KINDS,
    KIND_ROLE,
    kind_of,
    line_text,
    newest_note,
    split_stamp,
)
from hyperlab.pages.server import line_view as server_line_view  # noqa: E402
from hyperlab.pages.server.page import ServerPage  # noqa: E402
from hyperlab.pages.server.summary import (  # noqa: E402
    ACT_LABEL,
    ACT_VALUE,
    LABEL_WIDTH,
    _cell,
    activity_cells,
    context_from_run_file,
    context_text,
    fact_rows,
    percent_text,
    ram_text,
    rate_value,
    render_activity,
    render_facts,
    requests_text,
    vram_text,
)
from hyperlab.services.live import LiveReading  # noqa: E402
from hyperlab.services.sensors import CpuInfo, GpuInfo, HeatSnapshot  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402

from test_logs_page import mount as mount_logs, page_for, write_logs  # noqa: E402
from test_server_page import mount as mount_server, service  # noqa: E402


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------
# Kind markers
# --------------------------------------------------------------------------
def test_every_kind_has_a_sample_and_a_theme_token() -> None:
    samples = {
        "info": "an ordinary line",
        "load": " load   experts loaded: in 8.4 s",
        "ready": " ready  http://127.0.0.1:8080/v1",
        "chat": " read      8,192 /   8,192     12.4 s     661 tok/s",
        "error": "fatal: out of memory",
    }
    assert set(samples) == set(KINDS)
    for kind, sample in samples.items():
        assert kind_of(sample) == kind, sample
    assert set(KIND_ROLE) == set(KINDS)
    for role in KIND_ROLE.values():
        assert role in palette.ROLE_NAMES, role
    # The body roles are tokens too; an unknown one paints nothing.
    for role in BODY_ROLE.values():
        assert role in palette.ROLE_NAMES, role


def test_a_kind_marker_is_painted_with_its_token_role() -> None:
    theme = "violet"
    text = line_text(" ready  http://127.0.0.1:8080/v1", theme)
    at = text.plain.index("READY")
    role = KIND_ROLE["ready"]
    covers = [
        span
        for span in text.spans
        if span.start <= at < span.end and span.style == palette.colour(theme, role)
    ]
    assert covers, text.spans
    # The marker never borrows a hard-coded colour or a decorative one.
    assert all(
        span.style in {palette.colour(theme, role) for role in palette.ROLE_NAMES}
        for span in text.spans
    )


def test_the_newest_strip_uses_the_accent_and_says_follow() -> None:
    theme = "orange"
    note = newest_note(True, theme=theme, detail="12 of 12 lines")
    assert note.plain.startswith("> newest")
    assert "following the end" in note.plain
    assert note.spans[0].style == palette.colour(theme, "accent")
    paused = newest_note(False, "paused 4 rows back", theme, "8 of 12 lines")
    assert "paused" in paused.plain and "8 of 12 lines" in paused.plain


def test_the_server_feed_and_the_logs_viewer_share_one_row_shape() -> None:
    samples = (
        "an ordinary line",
        " load   experts loaded: in 8.4 s",
        " ready  http://127.0.0.1:8080/v1",
        "2026-12-02 23:41:02  read  8,192 / 8,192  12.4 s  661 tok/s",
        "fatal: out of memory",
        "[hyper] prefill  2,000t/s 1s",
        "[hyper] decode   170t/s   2s",
        "[hyper] drafts   182 of 200 91%",
    )
    for sample in samples:
        assert server_line_view.kind_of(sample) == kind_of(sample)
        assert server_line_view.line_text(sample, "sand", width=60).plain == line_text(
            sample, "sand", width=60
        ).plain
    assert server_line_view.KIND_ROLE == KIND_ROLE


def test_a_hyper_line_reaches_the_feed_unchanged() -> None:
    for line in ("[hyper] prefill  2,000t/s 1s",
                 "[hyper] decode   170t/s   2s",
                 "[hyper] drafts   182 of 200 91%"):
        text = server_line_view.line_text(line, "sand", width=80)
        assert text.plain.endswith(line), text.plain


def test_hyper_numbers_use_the_theme_accent_for_all_four_themes() -> None:
    line = "[hyper] decode   170t/s 4s"

    def covers(text, index: int, style: str) -> bool:
        return any(span.start <= index < span.end and span.style == style for span in text.spans)

    for theme in palette.THEME_ORDER:
        text = line_text(line, theme, width=80)
        start = text.plain.index("[hyper]")
        assert covers(text, start, palette.colour(theme, "muted"))
        rate = text.plain.index("170", start)
        assert covers(text, rate, palette.colour(theme, "accent"))
        second = text.plain.index("4s", start)
        assert covers(text, second, palette.colour(theme, "accent"))
        label = text.plain.index("decode", start)
        assert not covers(text, label, palette.colour(theme, "accent"))


# --------------------------------------------------------------------------
# Stable columns and truncation
# --------------------------------------------------------------------------
def test_fact_values_start_in_one_column_whatever_the_digits() -> None:
    def block(value: str):
        rows = fact_rows(
            state="decode",
            model="Qwen test",
            port=8099,
            context=value,
            elapsed="0:01:23",
            endpoint="http://127.0.0.1:8099/",
            newest="answer 41 / 512",
        )
        return render_facts(rows).plain.splitlines()

    short = block("9")
    long = block("131,072")
    for left, right in zip(short, long):
        assert left.index("  ", LABEL_WIDTH - 2) >= 0
        assert len(left[:LABEL_WIDTH]) == len(right[:LABEL_WIDTH])
        assert left[LABEL_WIDTH:].rstrip() or right[LABEL_WIDTH:].rstrip()


def test_activity_values_end_in_one_column_as_rates_change() -> None:
    assert len(_cell("decode", "9.0 tok/s")) == len(_cell("decode", "100 tok/s"))
    assert len(_cell("decode", "9.0 tok/s")) == ACT_LABEL + ACT_VALUE

    def lines(prefill: str, decode: str):
        reading = LiveReading(prefill_rate=float(prefill), decode_rate=float(decode))
        heat = HeatSnapshot(0.0, GpuInfo(), CpuInfo())
        return render_activity(reading, heat, 0, width=100).plain.splitlines()

    narrow = lines("9", "9.0")
    wider = lines("1200", "100")
    assert [len(line) for line in narrow] == [len(line) for line in wider]
    assert narrow[1].index("tok/s") == wider[1].index("tok/s")


def test_a_long_line_is_cut_once_with_an_ellipsis_at_the_panel_width() -> None:
    text = line_text("x" * 400, width=40)
    assert len(text.plain) == 40
    assert text.plain.endswith(ELLIPSIS)
    assert text.plain.count(ELLIPSIS) == 1
    # A clock keeps one width; the date part never leaks into the columns.
    stamp, rest = split_stamp("2026-12-02 23:41:02  INFO hello")
    assert stamp == "23:41:02"
    assert rest.startswith("INFO hello")
    assert len(line_text("2026-12-02 23:41:02  INFO hello").plain[:18]) == 18


# --------------------------------------------------------------------------
# n/a, never a zero
# --------------------------------------------------------------------------
def test_a_number_the_log_never_carried_reads_n_a() -> None:
    reading = LiveReading()
    heat = HeatSnapshot(0.0, GpuInfo(), CpuInfo())
    assert rate_value(reading, "prefill") == "n/a"
    assert rate_value(reading, "decode") == "n/a"
    assert rate_value(reading, "tokens") == "n/a"
    assert rate_value(reading, "kv") == "n/a"
    assert percent_text(None) == "n/a"
    assert vram_text(heat.gpu) == "n/a"
    assert ram_text(heat) == "n/a"
    assert requests_text(None) == "n/a"
    assert context_text(None, None) == "n/a"
    values = [value for _label, value in activity_cells(reading, heat, None)]
    assert all(value == "n/a" for value in values), values
    assert "0" not in values


def test_the_context_comes_from_the_run_config_the_engine_was_given(
    tmp_path: Path,
) -> None:
    run_file = tmp_path / "run.json"
    run_file.write_text(
        json.dumps({"args": ["--model", "m.gguf", "--max-context", "131072"]}),
        encoding="utf-8",
    )
    assert context_from_run_file(run_file) == 131072
    assert context_text(None, run_file) == "131,072"
    assert context_text(65536, run_file) == "65,536"
    assert context_from_run_file(tmp_path / "missing.json") is None


# --------------------------------------------------------------------------
# The page and the breakpoints
# --------------------------------------------------------------------------
def _running_service(tmp_path: Path):
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        " load   experts loaded: in 8.4 s",
        " ready  http://127.0.0.1:8099/v1",
        " read      8,192 /   8,192     12.4 s     661 tok/s",
        " answer      41 /     512      0.5 s    81.3 tok/s",
    ]
    return svc


def test_the_server_page_shows_one_status_line_and_the_log(tmp_path: Path) -> None:
    svc = _running_service(tmp_path)
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount_server(page, (160, 48)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            plain = str(page.query_one("#server-state").render())
            assert len(plain.splitlines()) == 1, plain
            assert "131,072" in plain, plain
            assert "http://127.0.0.1:8099/" in plain, plain
            assert "last engine line" in plain, plain
            assert page.feed_panel.display
            assert page.feed_panel.size.height >= page.size.height // 2

    run(check())


def test_nothing_clips_at_the_four_breakpoints(tmp_path: Path) -> None:
    svc = _running_service(tmp_path)

    async def at(size: tuple[int, int]) -> None:
        page = ServerPage(svc, id="page-server", classes="page")
        async with mount_server(page, size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause(0.2)
            for strip in pilot.app.screen._compositor.render_strips():
                assert len(strip.text.rstrip()) <= size[0], (size, strip.text)
            if size[1] >= 24:
                assert page.query_one("#server-state").region.right <= size[0]

    for size in ((80, 24), (100, 30), (120, 36), (160, 48)):
        run(at(size))


def test_the_log_viewer_marks_kinds_and_wraps_a_long_line(
    tmp_path: Path,
) -> None:
    write_logs(tmp_path)
    long_line = "answer " + "z" * 500
    (tmp_path / "m1.log").write_text(
        (tmp_path / "m1.log").read_text(encoding="utf-8") + "\n" + long_line,
        encoding="utf-8",
    )
    page = page_for(tmp_path)

    async def check() -> None:
        async with mount_logs(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.open_file(tmp_path / "m1.log")
            await pilot.pause(0.2)
            body = page.query_one("#logs-view", RichLog)
            # Wrapping is the default: evidence is read in full.
            assert body.wrap is True
            joined = "\n".join(strip.text for strip in body.lines)
            assert "READY" in joined and "CHAT" in joined
            assert "z" * 50 in joined
            for strip in body.lines:
                assert len(strip.text) <= body.size.width, strip.text
            status = str(page.query_one("#log-status").render())
            assert status.startswith("> newest"), status
            assert "following the end" in status
            page.follow(False)
            await pilot.pause(0.2)
            status = str(page.query_one("#log-status").render())
            assert "paused" in status, status

    run(check())
