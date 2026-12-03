"""Start and stop on the Server page: a stage line and a moving frame."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from textual.widgets import Static

TESTS_DIR = Path(__file__).resolve().parent
NEWLAB_DIR = TESTS_DIR.parent
for folder in (str(NEWLAB_DIR), str(TESTS_DIR)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from hyperlab.pages.server.page import ServerPage  # noqa: E402
from hyperlab.pages.server.summary import (  # noqa: E402
    BUSY_FRAMES,
    activity_bar,
    activity_text,
    busy_frame,
    load_percent,
    steps_text,
)

from test_server_page import mount, service  # noqa: E402


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------
# The strip itself: pure text
# --------------------------------------------------------------------------
def test_the_busy_frame_moves_one_cell_at_a_time() -> None:
    frames = [busy_frame(tick) for tick in range(len(BUSY_FRAMES))]
    assert frames == list(BUSY_FRAMES)
    assert busy_frame(len(BUSY_FRAMES)) == BUSY_FRAMES[0]


def test_a_percentage_comes_only_from_the_engines_own_line() -> None:
    assert load_percent(["ready  http://127.0.0.1:8080/v1"]) is None
    assert load_percent(["load: 40% (weights)", "load: 100% (weights)"]) == (100, "weights")
    assert load_percent(["load: 55% (warm)"]) == (55, "warm")
    # A number that is not a load percentage is not progress.
    assert load_percent(["the expert cache 2146 -> 2008 experts (3.56 GiB)"]) is None


def test_the_bar_is_plain_text_at_a_fixed_width() -> None:
    assert activity_bar(None) == "[" + "-" * 18 + "]"
    assert len(activity_bar(40)) == 20
    assert activity_bar(0).startswith("[")
    assert activity_bar(100).count("#") == 18


def test_the_steps_line_names_each_early_start_job() -> None:
    steps = [
        ("tokenizer", True),
        ("chat template", True),
        ("server", False),
        ("engine", False),
    ]
    assert steps_text(steps) == (
        "tokenizer ok \u00b7 chat template ok \u00b7 server .. \u00b7 engine .."
    )
    assert steps_text(steps, percent=40).endswith("engine 40%")


def test_the_strip_is_two_rows_and_the_frame_leads() -> None:
    text = activity_text(
        word="loading",
        detail="building the tokenizer pack and the chat template",
        percent=None,
        tick=1,
        steps=[("tokenizer", False)],
        elapsed="3 s",
    )
    assert text.plain.splitlines()[0].startswith(BUSY_FRAMES[1])
    assert "LOADING" in text.plain
    assert "tokenizer" in text.plain.splitlines()[1]
    assert "%" not in text.plain


# --------------------------------------------------------------------------
# The service: the start is visible before the engine exists
# --------------------------------------------------------------------------
def test_the_start_is_visible_during_the_tokenizer_stage(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    seen: list[str] = []

    def stage(argv, on_line, cwd):
        seen.append(svc.snapshot().state)
        on_line("wrote vocab.json")
        return 0

    svc._stage = stage  # noqa: SLF001 - the tokenizer stage stand-in
    vocab = tmp_path / "lab" / "packs" / "qwen-test" / "tokenizer" / "vocab.json"
    gguf = tmp_path / "model.gguf"
    vocab.write_text("{}", encoding="utf-8")
    try:
        import os

        os.utime(vocab, (gguf.stat().st_atime, gguf.stat().st_mtime - 10))
    except OSError:
        pass
    # Drop the template file so the note says what the pack really holds.
    (tmp_path / "lab" / "packs" / "qwen-test" / "tokenizer" / "chat_template.jinja").unlink(
        missing_ok=True
    )

    result = svc.start()
    assert result.ok, result.message
    assert seen == ["starting"], seen
    # The tokenizer stage's own notes are the only lines before the engine runs.
    assert any(line.startswith("tokenizer:") for line in svc.feed_lines())
    steps = dict(svc.load_steps())
    assert steps["tokenizer"] is True
    assert steps["chat template"] is True
    assert steps["server"] is True


def test_a_new_run_rotates_the_old_engine_log(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    old = svc.lab.logs_dir / "qwen-test.engine.log"
    old.write_text("hyper: load: 100% (weights)\nREADY 131072 stop\n", encoding="utf-8")
    result = svc.start()
    assert result.ok, result.message
    rotated = svc.lab.logs_dir / "qwen-test.engine.previous.log"
    assert rotated.is_file(), list(svc.lab.logs_dir.iterdir())
    assert "READY" in rotated.read_text(encoding="utf-8")
    # The feed never reads the previous run's percentage as this run's progress.
    assert load_percent(svc.feed_lines()) is None


def test_the_unload_clock_runs_from_the_stop(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path, clock=lambda: 1000.0)
    assert svc.start().ok
    assert svc.stop().ok
    assert svc.preparing() is False
    assert svc.busy_elapsed_text().endswith("s")


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------
def test_the_page_shows_a_loading_strip_and_animates_it(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    svc._starting = 1000.0  # noqa: SLF001 - the tokenizer stage is running
    svc.task_stage = "tokenizer"  # noqa: SLF001
    svc.task_lines = ["tokenizer: python tools/strata_tokenizer.py --gguf m.gguf"]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            strip = page.query_one("#server-activity", Static)
            assert strip.display is True
            first = str(strip.render())
            assert "LOADING" in first, first
            assert "tokenizer pack" in first, first
            page._frame += 1  # noqa: SLF001 - one animation frame, no sleep
            page.reload()
            await pilot.pause()
            second = str(strip.render())
            assert first.splitlines()[0][:5] != second.splitlines()[0][:5], (
                first,
                second,
            )

    run(check())


def test_the_page_shows_an_unloading_strip(tmp_path: Path) -> None:
    # The port is still held, so the unload stays in view; a free port finishes
    # the unload at once and there is nothing left to animate.
    svc, _events, _calls = service(tmp_path, probe=lambda port: True)
    svc._unloading = True  # noqa: SLF001 - a stop just finished its process
    svc._unload_at = time.monotonic()  # noqa: SLF001
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            strip = page.query_one("#server-activity", Static)
            assert strip.display is True
            shown = str(strip.render())
            assert "UNLOADING" in shown, shown
            assert "free" in shown, shown

    run(check())


def test_a_quiet_page_shows_no_strip(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert page.query_one("#server-activity", Static).display is False
            assert page._busy_timer is None  # noqa: SLF001 - no idle timer

    run(check())
