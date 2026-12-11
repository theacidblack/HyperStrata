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
    is_request,
    kind_of,
    line_text,
    newest_note,
    split_stamp,
)
from hyperlab.pages.server.inference import (  # noqa: E402
    Event,
    Request,
    scan,
    summarise,
)
from hyperlab.pages.server.line_view import (  # noqa: E402
    WIDE_MIN,
    event_text,
    footer_note,
    request_header,
    request_text,
)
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
    kv_from_run_file,
    percent_text,
    ram_text,
    rate_value,
    render_activity,
    render_facts,
    requests_text,
    serving_text,
    uptime_text,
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
        "error": "fatal: out of memory",
    }
    assert set(samples) == set(KINDS)
    for kind, sample in samples.items():
        assert kind_of(sample) == kind, sample
    # A request line carries no kind word of its own; its body is the request
    # treatment instead, so the gutter stays for states a reader acts on.
    request = " read      8,192 /   8,192     12.4 s     661 tok/s"
    assert kind_of(request) == "info"
    assert is_request(request)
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


def test_the_server_request_row_reads_as_an_inference_record() -> None:
    line = (
        "hyper serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms "
        "(1989.0 tok/s), 68 generated in 714 ms (95.2 tok/s), drafts accepted 42 of 51"
    )
    records = scan([line]).records
    assert len(records) == 1 and isinstance(records[0], Request)
    request = records[0]
    assert request.prompt == 14259 and request.output == 68
    assert request.prefill == 1989.0 and request.decode == 95.2
    assert request.drafts_ok == 42 and request.drafts_all == 51
    assert round(request.total_ms) == 7883
    wide = request_text(request, "sand", width=120)[0].plain
    assert "PROMPT" not in wide  # values, not headers
    assert "14,259 tok" in wide and "1,989 t/s" in wide
    assert "68 tok" in wide and "95.2 t/s" in wide


def test_the_request_header_names_the_same_cells_as_the_row() -> None:
    header = request_header("sand", width=200).plain
    for name in ("PROMPT", "PREFILL", "OUTPUT", "DECODE", "TOTAL", "CACHE", "DRAFTS"):
        assert name in header, header
    # A stop column appears only on a request that printed one.
    assert "STOP" not in header, header
    assert "DRAFTS" not in request_header("sand", width=120).plain
    # The header and a row put the first numeric cell in the same column.
    row = request_text(
        scan(
            [
                "hyper serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms "
                "(1989.0 tok/s), 68 generated in 714 ms (95.2 tok/s)"
            ]
        ).records[0],
        "sand",
        width=200,
    )[0].plain
    assert header.index("PROMPT") + len("PROMPT") == (
        row.index("14,259 tok") + len("14,259 tok")
    )


def test_a_narrow_screen_gets_two_short_rows_not_one_clipped_one() -> None:
    request = scan(
        [
            "hyper serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms "
            "(1989.0 tok/s), 68 generated in 714 ms (95.2 tok/s)"
        ]
    ).records[0]
    rows = request_text(request, "sand", width=80)
    assert len(rows) == 2
    assert all(len(row.plain) <= 80 for row in rows)
    joined = "\n".join(row.plain for row in rows)
    assert "14,259 in" in joined and "68 out" in joined
    assert "prefill 1,989 t/s" in joined and "decode 95.2 t/s" in joined


def test_prefill_decode_slow_and_failure_each_use_their_role() -> None:
    request = scan(
        [
            "hyper serve: prompt 900 tokens = 0 reused + 900 read in 500 ms "
            "(1800.0 tok/s), 60 generated in 3000 ms (20.0 tok/s)"
        ]
    ).records[0]

    def styles(texts) -> set[str]:
        return {span.style for text in texts for span in text.spans}

    for theme in palette.THEME_ORDER:
        normal = request_text(request, theme, width=120, slow=False)
        assert palette.colour(theme, "accent") in styles(normal)
        assert palette.colour(theme, "accent2") in styles(normal)
        slow = request_text(request, theme, width=120, slow=True)
        assert palette.colour(theme, "warn") in styles(slow)
        assert "SLOW" in slow[0].plain
        failed = event_text(Event(at="19:00:00", word="FAILED", text="refused"), theme)
        assert palette.colour(theme, "bad") in styles([failed])

    # The window's own peak marks a slow answer; fewer than three samples do not.
    thin = summarise(scan([]).records)
    assert thin.slow(10.0) is False


def test_an_engine_or_build_line_never_becomes_an_inference_record() -> None:
    lines = [
        "hyper: load: 42% (weights)",
        "hyper: HYPER_FATTN: prompt attention through a kernel",
        "hyper: unknown option --mmproj",
        "loaded in 8.4 s; 2,017 of 2,183 routed experts in VRAM (3.56 GiB), 6 threads",
        "an ordinary sentence",
    ]
    result = scan(lines)
    records = result.records
    # The option error is a failure the owner must see; nothing else is a row.
    assert [type(row).__name__ for row in records] == ["Event"]
    assert records[0].word == "FAILED"
    assert "unknown option" in records[0].text


def test_a_live_tick_is_the_current_activity_not_a_request() -> None:
    result = scan(
        [
            "[hyper] prefill  2,000t/s 1s",
            "[hyper] decode   170t/s   2s",
        ]
    )
    assert result.records == ()
    assert result.current is not None
    assert result.current.word == "decode"
    assert result.current.rate == 170.0
    assert result.current.sentence == "writing the answer 170 t/s"


def test_the_serving_block_never_invents_a_missing_number() -> None:
    empty = summarise(scan([]).records)
    text = serving_text(
        summary=empty,
        now_sentence="",
        model="",
        context="n/a",
        kv="",
        up="",
        width=200,
        detail=2,
    ).plain
    assert "requests none yet" in text
    assert "not measured" in text
    assert "0 tok/s" not in text


def test_a_request_echo_line_and_a_debug_kind_are_read_too() -> None:
    lines = [
        "[hyper] req /v1/chat/completions: msgs=3 tools=0 stream=True",
        "[hyper] request prompt 1200 cached 1000 output 30 prompt_read 50 ms "
        "total 900 ms prefill 4000.0 tok/s decode 33.3 tok/s",
    ]
    request = scan(lines).records[0]
    assert isinstance(request, Request)
    assert request.kind == "/v1/chat/completions"
    assert request.cache_percent == (1000 / 1200 * 100)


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


def test_a_grouped_number_is_painted_whole_never_split_at_its_comma() -> None:
    """A count like 20,932 is never painted as "20" + "932" in two pieces."""
    theme = "sand"
    accent = palette.colour(theme, "accent")
    text = line_text("[hyper] prefill 1,108t/s 20,932/28,040", theme)
    runs = [text.plain[span.start:span.end] for span in text.spans if span.style == accent]
    assert "1,108" in runs, runs
    # A grouped count is all-or-nothing: never a bare fragment of it.
    assert not ({"20", "932", "28", "040"} & set(runs)), runs
    for run in runs:
        assert not run.startswith(",") and not run.endswith(","), runs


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
        "hyper serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms "
        "(1989.0 tok/s), 68 generated in 714 ms (95.2 tok/s)",
    ]
    return svc


def test_the_server_page_shows_the_masthead_the_serving_block_and_the_stream(
    tmp_path: Path,
) -> None:
    svc = _running_service(tmp_path)
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount_server(page, (160, 48)) as pilot:
            await pilot.pause(0.3)
            page.show_live()
            page.reload()
            await pilot.pause()
            plain = str(page.query_one("#server-state").render())
            assert len(plain.splitlines()) == 1, plain
            assert "131,072" in plain, plain
            assert "http://127.0.0.1:8099/" in plain, plain
            assert "no output" in plain, plain
            serving = str(page.query_one("#server-serving").render())
            assert "requests 1" in serving, serving
            # Wide and tall: the measured rates are on screen.
            assert "1,989 tok/s" in serving, serving
            assert "95.2 tok/s" in serving, serving
            assert page.stream.display
            assert page.stream.size.height >= page.size.height // 2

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
            assert "READY" in joined and "CHAT" not in joined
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
