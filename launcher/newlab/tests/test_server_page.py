"""Server page and service: phase words, inline feed, keys, stages, stop."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from textual.app import App, ComposeResult
from textual.widgets import RichLog, Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from gguf_stub import write_gguf  # noqa: E402
from hyperlab.pages.server.inference import Request  # noqa: E402
from hyperlab.pages.server.page import ServerPage  # noqa: E402
from hyperlab.pages.server.panels.stream.panel import (  # noqa: E402
    InferencePanel,
    PAGE_ROWS,
)
from hyperlab.services.sensors import (  # noqa: E402
    CpuInfo,
    GpuInfo,
    HeatSnapshot,
)
from hyperlab.services.server import (  # noqa: E402
    PortHolder,
    ServerService,
    phase_of,
)
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def run(coro):
    return asyncio.run(coro)


class FakeProcess:
    def __init__(self, events: list, pid: int = 4242) -> None:
        self.events = events
        self.pid = pid
        self.code: int | None = None

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.events.append("terminate")
        self.code = 0

    def wait(self, timeout: float | None = None) -> int | None:
        self.events.append("wait")
        return self.code

    def kill(self) -> None:
        self.events.append("kill")
        self.code = 1


def make_lab(
    tmp_path: Path, *, gguf: bool = True, pack: bool = True
) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True, exist_ok=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    (dev / "tools").mkdir(parents=True, exist_ok=True)
    home = tmp_path / "lab"
    (home / "logs").mkdir(parents=True, exist_ok=True)
    (home / "run").mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(b"engine")
    model_file = tmp_path / "model.gguf"
    if gguf:
        # A real header: the start gate reads the file's architecture, so a
        # four-byte placeholder is refused as "the header cannot be read".
        write_gguf(model_file, "qwen35moe", nextn=1)
    models = home / "models.json"
    models.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "qwen-test",
                        "name": "Qwen test",
                        "title": "Qwen test",
                        "gguf": str(model_file),
                        "port": 8099,
                        "ctx": "131072",
                        "kv": "q4_0",
                        "threads": "6",
                        "batch": "1024",
                        "draft": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    # A ready tokenizer pack, so start() does not run hyper_tokenizer.py.
    # The two stage tests ask for no pack: the stage is what they test.
    if pack:
        tokenizer = home / "packs" / "qwen-test" / "tokenizer"
        tokenizer.mkdir(parents=True, exist_ok=True)
        for pack_name in (
            "vocab.json",
            "token_type.json",
            "tokenizer.json",
            "merges.txt",
        ):
            (tokenizer / pack_name).write_text("{}", encoding="utf-8")
    # These tests were written when every run wrote both logs.  Keep that
    # here; the Settings default is exercised by test_log_switches.py.
    (home / "settings.json").write_text(
        json.dumps({"server_log": True, "engine_log": True}), encoding="utf-8"
    )
    return replace(
        catalog.paths(),
        dev_root=dev,
        lab_home=home,
        runtime_models_file=models,
        models_file=home / "models.repo.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def service(tmp_path: Path, **kwargs) -> tuple[ServerService, list, list]:
    events: list = []
    calls: list = []
    lab = make_lab(tmp_path, gguf=kwargs.pop("gguf", True))

    def factory(argv, cwd, log):
        calls.append((argv, cwd, log))
        return FakeProcess(events)

    options = dict(
        process_factory=factory,
        http=lambda url, timeout: (200, '{"loaded": true}'),
        probe=lambda port: False,
        holder=lambda port: None,
        clock=lambda: 1000.0,
    )
    options.update(kwargs)
    return ServerService(lab, **options), events, calls


def request_line(
    index: int = 0,
    prompt: int = 14259,
    output: int = 68,
    prefill: float = 1989.0,
    decode: float = 95.2,
) -> str:
    """One engine request summary, the shape the server writes to its log."""
    return (
        f"hyper serve: prompt {prompt + index} tokens = 0 reused + "
        f"{prompt + index} read in 7169 ms ({prefill} tok/s), "
        f"{output} generated in 714 ms ({decode} tok/s)"
    )


class ServerApp(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    """
    BINDINGS: list = []

    def __init__(self, page: ServerPage) -> None:
        super().__init__()
        self.server_page = page
        self.shown: list[str] = []
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.server_page

    def action_show_page(self, page: str) -> None:
        self.shown.append(page)


def mount(page: ServerPage, size: tuple[int, int] = (120, 36)):
    return ServerApp(page).run_test(size=size)


# --------------------------------------------------------------------------
# Phase words
# --------------------------------------------------------------------------
def test_phase_words_come_from_the_newest_feed_line() -> None:
    assert phase_of([" load  experts loaded: in 8.4 s"]) == "loading"
    assert phase_of([" ready  http://127.0.0.1:8080/v1"]) == "ready"
    assert phase_of([" read      8,192 /   8,192     12.4 s     661 tok/s"]) == "prefill"
    assert phase_of([" answer      41 /     512      0.5 s    81.3 tok/s"]) == "answering"
    assert phase_of([" done      41      0.5 s    81.3 tok/s"]) == "done"
    assert phase_of(["[hyper] prefill  2,000t/s 1s"]) == "prefill"
    assert phase_of(["[hyper] thinking  120t/s 3s"]) == "answering"
    assert phase_of(["[hyper] decode   170t/s   4s"]) == "answering"
    assert phase_of(["[hyper] drafts   182 of 200 91%"]) == "done"
    assert phase_of(["fatal: out of memory"]) == "failed"
    assert phase_of(["an ordinary line"]) == ""
    # The newest line wins over an older, different state.
    assert phase_of([" ready  http://x/v1", " answer 41 / 512 0.5 s 81.3 tok/s"]) == "answering"


def test_service_phase_reads_the_run_log_and_ends_stopped(tmp_path: Path) -> None:
    svc, events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(" load  experts loaded\n", encoding="utf-8")
    assert svc.phase() == "loading"
    log.write_text(" read 8,192 / 8,192 12.4 s 661 tok/s\n", encoding="utf-8")
    assert svc.phase() == "prefill"
    log.write_text(" answer 41 / 512 0.5 s 81.3 tok/s\n", encoding="utf-8")
    assert svc.phase() == "answering"
    log.write_text(" done 41 0.5 s 81.3 tok/s\n", encoding="utf-8")
    assert svc.phase() == "done"
    log.write_text(" error: the engine stopped\n", encoding="utf-8")
    assert svc.phase() == "failed"
    svc.stop()
    assert "terminate" in events
    assert svc.phase() == "stopped"


# --------------------------------------------------------------------------
# Inline feed
# --------------------------------------------------------------------------
def test_inline_feed_follows_pauses_and_pages(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    svc.task_lines = [request_line(index) for index in range(40)]
    panel = InferencePanel(svc)
    assert panel.paused_text() == ""
    assert len(panel.rows()) == 40
    assert isinstance(panel.window()[-1], Request)

    panel.scroll(5)
    assert panel.paused_text() == (
        "paused 5 from the end   f follows the newest request"
    )
    assert panel.rows_back == 5

    panel.page(1)
    assert panel.rows_back == 5 + PAGE_ROWS
    panel.end()
    assert panel.rows_back == 0 and len(panel.window()) == 40

    panel.home()
    assert panel.rows_back == 40 - PAGE_ROWS
    assert panel.window()[0] is panel.rows()[0]
    panel.toggle_follow()
    assert panel.rows_back == 0


def test_the_stream_parses_only_the_lines_that_were_appended(tmp_path: Path) -> None:
    """A tick costs the new lines, not the whole 4,000-line window."""
    svc, _events, _calls = service(tmp_path)
    svc.task_lines = [request_line(index) for index in range(30)]
    panel = InferencePanel(svc)
    lines = panel.lines()
    added, _reset = panel.advance(lines)
    assert added == 30
    assert panel.summary().requests == 30

    # Nothing new: nothing parsed.
    assert panel.advance(lines) == (0, False)

    # One more request: exactly one record, and the old window is not redone.
    lines = lines + [request_line(30)]
    added, reset = panel.advance(lines)
    assert (added, reset) == (1, False)
    assert panel.summary().requests == 31

    # A window whose head slides off still parses only its new tail.
    slid = lines[5:] + [request_line(31)]
    added, reset = panel.advance(slid)
    assert (added, reset) == (1, False)
    assert panel.summary().requests == 32


def test_the_empty_server_page_is_one_state_and_one_next_step(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    page = ServerPage(svc, id="page-server", classes="page")

    async def check(size: tuple[int, int]) -> None:
        async with mount(page, size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert str(page.query_one("#server-state").render()) == ""
            # New contract: with nothing running the Server tab is the list of
            # every log, not the request feed and not a placeholder over a void.
            assert page.view == "files"
            assert page.query_one("#server-files").display
            assert page.files_page.list_panel.display
            assert not page.stream.display
            for line in page.app.screen._compositor.render_strips():
                assert len(line.text.rstrip()) <= size[0]

    run(check((120, 36)))


def test_a_running_server_shows_the_state_line_and_the_stream(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        " ready  http://127.0.0.1:8099/v1",
        request_line(0),
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            state = str(page.query_one("#server-state").render())
            assert "ready" in state.lower() and "127.0.0.1:8099" in state
            assert not page.query_one("#server-empty").display
            assert page.stream.display
            assert page.stream.window()

    run(check())


def test_a_running_server_is_a_masthead_a_serving_block_and_the_stream(
    tmp_path: Path,
) -> None:
    """Owner order 2026-12-06: serving is a surface, not a log wall."""
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        " load   experts loaded: in 8.4 s",
        " ready  http://127.0.0.1:8099/v1",
        " read      8,192 /   8,192     12.4 s     661 tok/s",
        request_line(0),
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.show_live()
            page.reload()
            await pilot.pause()
            visible = [
                name
                for name in (
                    "#server-state",
                    "#server-serving",
                    "#server-reason",
                    "#server-health",
                    "#server-empty",
                    "#server-empty-note",
                    "#server-actions",
                )
                if page.query_one(name).display
            ]
            assert visible == ["#server-state", "#server-serving"], visible
            state = str(page.query_one("#server-state").render())
            assert len(state.splitlines()) == 1, state
            assert "following" in state, state
            serving = str(page.query_one("#server-serving").render())
            assert "requests" in serving, serving
            assert "now " in serving, serving
            # The serving block carries product facts only; no log text.
            assert "hyper serve:" not in serving, serving
            assert "[hyper]" not in serving, serving
            assert page.stream.display
            assert page.stream.size.height >= page.size.height // 2, (
                page.stream.size.height,
                page.size.height,
            )

    run(check())


def test_a_stopped_server_keeps_its_requests_on_the_page(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        " load   experts loaded: in 8.4 s",
        " ready  http://127.0.0.1:8099/v1",
        request_line(0),
    ]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            svc._process = None  # noqa: SLF001 - the fake child is gone
            page.reload()
            await pilot.pause()
            assert page.stream.display
            assert page.stream.window()
            assert str(page.query_one("#server-state").render()).lower().startswith(
                "stopped"
            )
            assert not page.query_one("#server-empty-wrap").display
            empty = str(page.query_one("#server-empty").render())
            assert "not running" in empty, empty
            assert "Press S" in empty, empty
            note = str(page.query_one("#server-stream-note").render())
            assert "end of the recorded run" in note, note

    run(check())


def test_the_server_hosts_the_files_view_and_keeps_every_log_key(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(
        " ready  http://127.0.0.1:8099/v1\n"
        " error: the engine refused --foo\n",
        encoding="utf-8",
    )
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            # New contract: a running model lands on its own server log inside
            # the Server tab.  There is no live feed to press Enter for.
            assert page.view == "files"
            assert page.query_one("#server-files").display
            assert page.files_page.open_viewer is True
            assert page.app.shown == []

            # `l` returns to the list of every log in this page, not the Logs
            # tab.
            page.action_open_logs()
            await pilot.pause()
            assert page.app.shown == []
            assert page.view == "files"
            assert page.files_page.open_viewer is False
            assert page.query_one("#server-files").display
            assert page.files_page.display
            # One timer: the host's tick, never the child's own (V-SRV-28).
            assert page.files_page._timer is None  # noqa: SLF001

            # The list and viewer keep search, level, follow, export and wrap.
            page.files_page.open_file(log)
            await pilot.pause()
            assert page.files_page.open_viewer is True
            assert page.files_page.panel.wrap is True
            assert page.files_page.search("refused").ok
            assert page.files_page.cycle_level().ok
            assert page.files_page.follow(False).ok

            # Esc from a log returns to the list in one key, through the real
            # key path, not just a direct back() call.
            await pilot.press("escape")
            await pilot.pause()
            assert page.view == "files"
            assert page.files_page.open_viewer is False
            assert page.query_one("#server-files").display

    run(check())


def test_a_live_server_opens_on_its_server_log_tail_without_a_key(
    tmp_path: Path,
) -> None:
    """Owner order: a launch shows the straight server log, no Enter press."""
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(
        " ready  http://127.0.0.1:8099/v1\n"
        " hyper serve: prompt 14259 tokens = 0 reused + 14259 read in 7169 ms\n",
        encoding="utf-8",
    )
    engine = tmp_path / "lab" / "logs" / "qwen-test.engine.log"
    engine.write_text("hyper: load: 12% (weights)\n", encoding="utf-8")
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            # The launch steps straight onto the run's own server log tail.
            assert page.land_on_run_log() is True
            await pilot.pause()
            # No key, no Enter: the tail of the run's own server log is open.
            assert page.view == "files"
            assert page.files_page.open_viewer is True
            assert page.files_page.follower.path == log
            assert page.query_one("#server-files").display
            assert not page.query_one("#server-live").display
            # The engine log is never the tail shown on this page.
            painted = "\n".join(page.files_page.panel._painted or [])  # noqa: SLF001
            assert "(weights)" not in painted, painted
            assert "14259" in painted, painted
            # The log is framed as the run's terminal, not left as a dump.
            bar = page.query_one("#server-term-bar", Static)
            prompt = page.query_one("#server-term-prompt", Static)
            assert bar.display and prompt.display
            bar_text = str(bar.render().plain)
            assert "server://qwen-test" in bar_text
            assert "LIVE" in bar_text
            prompt_text = str(prompt.render().plain)
            assert prompt_text.startswith("❯")
            assert "following the end" in prompt_text

    run(check())


def test_the_log_terminal_fits_80x24(tmp_path: Path) -> None:
    """The command bar and prompt stay one row, inside the narrow window."""
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(
        " ready  http://127.0.0.1:8099/v1\n"
        " read      8,192 /   8,192     12.4 s     661 tok/s\n",
        encoding="utf-8",
    )
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.land_on_run_log()
            page.reload()
            await pilot.pause(0.2)
            bar = page.query_one("#server-term-bar", Static)
            prompt = page.query_one("#server-term-prompt", Static)
            assert bar.display and prompt.display
            assert bar.region.height == 1 and prompt.region.height == 1
            assert len(str(bar.render().plain)) <= 80
            assert len(str(prompt.render().plain)) <= 80
            for strip in pilot.app.screen._compositor.render_strips():
                assert len(strip.text.rstrip()) <= 80, strip.text

    run(check())


def test_the_launch_lands_on_the_log_tail_not_the_request_records(
    tmp_path: Path,
) -> None:
    """The shell's launch step selects the tail view itself, no key handler."""
    from hyperlab.shell.lifecycle import LifecycleMixin

    class Page:
        def __init__(self) -> None:
            self.landed = 0

        def land_on_run_log(self) -> bool:
            self.landed += 1
            return True

    class Shell(LifecycleMixin):
        def __init__(self) -> None:
            self.page = Page()

        def _page_widget(self, page: str | None = None):
            return self.page if page == "server" else None

    shell = Shell()
    assert shell._show_run_log() is True  # noqa: SLF001
    assert shell.page.landed == 1

    class NoLog(Page):
        def land_on_run_log(self) -> bool:
            self.landed += 1
            return False

    no_log_shell = Shell()
    no_log_shell.page = NoLog()
    # No log yet: the caller keeps its load-overlay fallback.
    assert no_log_shell._show_run_log() is False  # noqa: SLF001
    assert no_log_shell.page.landed == 1


def test_rows_wrap_by_default_and_w_turns_wrap_off(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [request_line(0)]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.show_live()
            page.reload()
            await pilot.pause()
            body = page.query_one("#server-stream", RichLog)
            assert page.stream.wrap is True
            assert body.wrap is True
            page.focus()
            await pilot.press("W")
            await pilot.pause()
            assert page.stream.wrap is False
            assert body.wrap is False
            await pilot.press("W")
            await pilot.pause()
            assert page.stream.wrap is True

    run(check())


def test_the_stream_scroll_is_honest_and_keeps_the_error_in_reach(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    lines = [request_line(index) for index in range(40)]
    lines[20] = "error: the engine refused --foo"
    svc.task_lines = lines
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.show_live()
            page.reload()
            await pilot.pause()
            # Following the end: Up scrolls into the stream, it does not leave.
            assert page.at_first_row() is False
            assert "newest:" in page.selection_hint()
            assert page.move_cursor(-1) is True
            assert page.stream.rows_back == 1
            assert "paused 1" in page.selection_hint()
            # The paused strip names the key that resumes the follow.
            assert "paused" in page.stream.paused_text()
            assert "f follows" in page.stream.paused_text()
            page.reload()
            await pilot.pause()
            assert "paused 1" in str(page.query_one("#server-state").render())

            # The oldest page shows no error line, yet the strip still carries it.
            assert page.cursor_home() is True
            assert page.at_first_row() is True
            shown = "\n".join(str(row) for row in page.stream.window())
            assert "--foo" not in shown, shown
            note = str(page.query_one("#server-stream-note").render())
            assert "refused --foo" in note, note
            assert "f follows" in note, note

            # A clean stop keeps the same stream on screen, frozen.
            svc._process = None  # noqa: SLF001 - the fake child is gone
            page.reload()
            await pilot.pause()
            assert str(page.query_one("#server-state").render()).lower().startswith(
                "stopped"
            )
            assert page.stream.display
            assert not page.query_one("#server-empty-wrap").display
            note = str(page.query_one("#server-stream-note").render())
            assert "end of the recorded run" in note, note

    run(check())


def test_the_run_helper_skips_bak_tmp_and_hidden_files(tmp_path: Path) -> None:
    from hyperlab.pages.server.runfiles import newest_run_config, is_run_config

    folder = tmp_path / "run"
    folder.mkdir()
    real = folder / "real-run.json"
    older = folder / "older-run.json"
    backup = folder / "self-test.json.bak"
    leftover = folder / "half-written.json.tmp"
    hidden = folder / ".hidden.json"
    note = folder / "real-run.json.gate.json"
    for path in (real, older, backup, leftover, hidden, note):
        path.write_text("{}", encoding="utf-8")
    os.utime(older, (7000, 7000))
    os.utime(real, (8000, 8000))
    os.utime(backup, (9000, 9000))
    os.utime(leftover, (9500, 9500))
    os.utime(hidden, (9600, 9600))
    os.utime(note, (9700, 9700))

    class Lab:
        run_dir = folder

    assert not is_run_config(backup)
    assert not is_run_config(leftover)
    assert not is_run_config(hidden)
    assert not is_run_config(note)
    assert newest_run_config(Lab()) == real


def test_a_run_config_from_another_pc_is_one_plain_note(tmp_path: Path) -> None:
    """V-OS-02: the foreign root is named under the facts, with the fix."""
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    run_file = svc.snapshot().run_file
    assert run_file is not None
    config = json.loads(Path(run_file).read_text(encoding="utf-8"))
    other = tmp_path / "other-pc" / "HyperStrata" / "dev"
    config["cwd"] = str(other)
    Path(run_file).write_text(json.dumps(config), encoding="utf-8")
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            note = page.query_one("#server-foreign-note")
            for _ in range(80):
                if note.display:
                    break
                await pilot.pause(0.05)
            text = str(note.render())
            assert note.display, text
            assert "another PC" in text, text
            assert str(other) in text, text
            assert "this PC" in text, text
            # It is a note, not a gate: the run and its stream still read.
            assert page.query_one("#server-serving").display
            assert page.stream.display

    run(check())


# --------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------
def test_enter_r_and_x_drive_the_page(tmp_path: Path) -> None:
    svc, events, _calls = service(tmp_path)
    svc.start()
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(" ready  http://127.0.0.1:8099/v1\n", encoding="utf-8")
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("enter")
            await pilot.pause()
            # The run log opens inside Server, not on the Logs tab.
            assert page.app.shown == []
            assert page.view == "files"
            assert page.files_page.open_viewer is True
            assert "opened" in page.last_message

            page.show_live()
            page.focus()
            page.last_message = ""
            await pilot.press("r")
            await pilot.pause()
            assert page.last_message == "refreshed"

            page.action_stop()
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            assert "terminate" in events
            assert svc.snapshot().pid is None

    run(check())


def test_r_takes_over_a_server_the_lab_did_not_start(tmp_path: Path) -> None:
    """A headless server is invisible until a check adopts it; `r` is that check.

    The model runs from a shell or a subagent with no handle here.  Refresh must
    read the port and take the run over, not only repaint an empty page.
    """
    held = PortHolder(
        8099, "python.exe", 5150, '"py" -m serve.server --engine hyper --port 8099'
    )

    class FakeAdopted:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.code: int | None = None

        def poll(self) -> int | None:
            return self.code

        def terminate(self) -> None:
            self.code = 0

        def wait(self, timeout: float | None = None) -> int | None:
            return self.code

        def kill(self) -> None:
            self.code = 1

    svc, _events, _calls = service(
        tmp_path, probe=lambda port: True, holder=lambda port: held
    )
    svc._adopt_handle = FakeAdopted  # noqa: SLF001 - the fake child, as in the service test
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause()
            result = page.refresh_now()
            await pilot.pause()
            assert result.ok is True, result.message
            assert svc.snapshot().pid == 5150
            assert "took over" in page.last_message

    run(check())


def test_page_bindings_keep_o_and_l_and_do_not_take_the_global_keys() -> None:
    bindings = {binding.key: binding.action for binding in ServerPage.BINDINGS}
    assert bindings["o"] == "open_endpoint"
    assert bindings["l"] == "open_logs"
    assert bindings["v"] == "toggle_view"
    assert bindings["enter"] == "open_run_log"
    assert bindings["r"] == "refresh"
    assert bindings["R"] == "restart"
    assert bindings["S"] == "start"
    assert bindings["W"] == "wrap"
    assert {"1", "2", "3", "4", "5", "6", "t", "q", "x", "b", "s", "delete"} .isdisjoint(bindings)


def test_the_facts_health_and_missing_run_log_say_where_things_are(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(
        tmp_path, http=lambda url, timeout: (200, '{"loaded": true, "max_context": 131072}')
    )
    assert svc.start().ok
    svc.task_lines = [" ready  http://127.0.0.1:8099/v1"]

    async def check() -> None:
        wide = ServerPage(svc, id="page-server", classes="page")
        async with mount(wide, (160, 48)) as pilot:
            await pilot.pause(0.3)
            wide.show_live()
            wide.reload()
            await pilot.pause()
            plain = str(wide.query_one("#server-state").render())
            assert "model.gguf" in plain, plain
            assert "131,072" in plain, plain
            assert "http://127.0.0.1:8099/" in plain, plain

        narrow = ServerPage(svc, id="page-server", classes="page")
        async with mount(narrow, (80, 24)) as pilot:
            await pilot.pause(0.3)
            narrow.show_live()
            narrow.reload()
            await pilot.pause()
            # A short window still names the address a client pastes.
            plain = str(narrow.query_one("#server-state").render())
            assert "http://127.0.0.1:8099/" in plain, plain

            narrow.focus()
            await pilot.press("H")
            for _ in range(80):
                if narrow.checking is False:
                    break
                await pilot.pause(0.05)
            health = str(narrow.query_one("#server-state").render())
            assert "ready" in health.lower(), health
            narrow.reload()
            await pilot.pause()
            # The answer survives a tick instead of vanishing with a toast.
            assert "ready" in str(narrow.query_one("#server-state").render()).lower()

            log = svc.log_path()
            log.unlink(missing_ok=True)
            result = narrow.open_run_log()
            # A missing run log is not an error: the page shows every log and
            # the run log opens itself when the file appears.
            assert result.ok is True
            assert str(log) in result.message, result.message
            assert narrow.view == "files"
            assert narrow.files_page.open_viewer is False

    run(check())


def test_reload_reads_the_log_in_a_worker_not_on_the_ui_thread(
    tmp_path: Path,
) -> None:
    """V-SRV-04: the tick paints the cache; the file read has its own thread."""
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [request_line(0)]
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            threads: list[str] = []
            real = page.stream.lines

            def spy():
                threads.append(threading.current_thread().name)
                return real()

            page.stream.lines = spy  # type: ignore[method-assign]
            page.reload()
            await pilot.pause(0.3)
            assert threads, "the read never ran"
            assert all(name != "MainThread" for name in threads), threads
            assert page.stream.rows(), "the worker answer was never painted"

    run(check())


# --------------------------------------------------------------------------
# Launch pipeline and stop
# --------------------------------------------------------------------------
def test_tokenizer_stage_runs_first_then_the_server(tmp_path: Path) -> None:
    stages: list[list[str]] = []
    calls: list = []
    events: list = []
    lab = make_lab(tmp_path, pack=False)

    def stage(argv, on_line, cwd):
        stages.append(list(argv))
        pack = Path(argv[argv.index("--out") + 1]) / "tokenizer"
        pack.mkdir(parents=True, exist_ok=True)
        for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
            (pack / name).write_text("{}", encoding="utf-8")
        if on_line:
            on_line("tokenizer: wrote the pack")
        return 0

    def factory(argv, cwd, log):
        calls.append(argv)
        return FakeProcess(events)

    svc = ServerService(
        lab,
        process_factory=factory,
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: False,
        stage_runner=stage,
        clock=lambda: 5.0,
    )
    result = svc.start()
    assert result.ok, result.message
    assert len(stages) == 1
    assert stages[0][1] == "-u"
    assert stages[0][2].endswith("hyper_tokenizer.py")
    assert stages[0][stages[0].index("--gguf") + 1].endswith("model.gguf")
    assert svc.task_stage == "server"
    run_file = Path(calls[0][calls[0].index("--config") + 1])
    config = json.loads(run_file.read_text(encoding="utf-8"))
    assert config["tokenizer"].endswith("tokenizer")

    # A ready pack skips the stage on the next start.
    svc.stop()
    calls.clear()
    assert svc.start().ok
    assert stages == [stages[0]]


def test_stop_kills_the_tree_and_unloads_until_the_port_is_free(tmp_path: Path) -> None:
    state = {"open": True}
    events: list = []
    lab = make_lab(tmp_path)

    svc = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: FakeProcess(events),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: state["open"],
        holder=lambda port: PortHolder(port, "python.exe", 4242, "python serve/server.py"),
        clock=lambda: 100.0,
    )
    assert not svc.start().ok  # the probe says the port is busy
    state["open"] = False
    assert svc.start().ok
    state["open"] = True
    stopped = svc.stop()
    assert stopped.ok
    assert "terminate" in events
    assert svc.snapshot().state == "unloading"
    state["open"] = False
    svc.check_unload()
    assert svc.snapshot().state == "stopped"


def test_a_foreign_listener_is_refused_and_never_stopped(tmp_path: Path) -> None:
    events: list = []
    lab = make_lab(tmp_path)
    svc = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: FakeProcess(events),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: False,
        clock=lambda: 1.0,
    )
    assert svc.start().ok
    svc._probe = lambda port: True  # noqa: SLF001 - the listener appeared after start
    svc._holder = lambda port: PortHolder(port, "chrome.exe", 777, "chrome.exe")  # noqa: SLF001
    refused = svc.stop()
    assert refused.ok is False
    assert "chrome.exe" in refused.message and "777" in refused.message
    assert "terminate" not in events
    assert svc.is_alive()


def test_start_refuses_a_foreign_listener_with_name_and_pid(tmp_path: Path) -> None:
    calls: list = []
    lab = make_lab(tmp_path)
    svc = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: calls.append(argv),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: True,
        holder=lambda port: PortHolder(port, "python.exe", 7777, "foreign"),
        clock=lambda: 1.0,
    )
    result = svc.start()
    assert result.ok is False
    assert "python.exe" in result.message and "7777" in result.message
    assert calls == []


# --------------------------------------------------------------------------
# Repair round: the tick, health, start and the unload probe on workers
# --------------------------------------------------------------------------
def test_a_full_stream_tick_appends_and_keeps_the_paused_view(tmp_path: Path) -> None:
    """1,500 requests: bounded buffer, one appended row per tick, no rebuild."""
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(
        "".join(request_line(index) + "\n" for index in range(1500)),
        encoding="utf-8",
    )
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page._force_live = True  # noqa: SLF001 - keep the stream surface
            page.view = "live"
            page._apply_view()  # noqa: SLF001 - no second read
            page.reload()
            await pilot.pause(0.4)
            body = page.query_one("#server-stream", RichLog)
            # The record buffer is bounded; the terminal log too.
            assert page.stream.summary().requests == 1500
            assert len(body.lines) == 1200

            written: list = []
            real_write = body.write
            body.write = lambda *args, **kwargs: (  # type: ignore[method-assign]
                written.append(args[0]),
                real_write(*args, **kwargs),
            )[1]
            with log.open("a", encoding="utf-8") as handle:
                handle.write(request_line(1500) + "\n")
            page.reload()
            await pilot.pause(0.2)
            # Incremental: one appended row, never a full repaint.
            assert len(written) == 1, len(written)
            assert "15,759" in written[0].plain, written[0].plain

            # A paused view keeps its position across a tick.
            page.action_feed_up()
            await pilot.pause(0.2)
            scroll = body.scroll_y
            rows_back = page.stream.rows_back
            with log.open("a", encoding="utf-8") as handle:
                handle.write(request_line(1501) + "\n")
            page.reload()
            await pilot.pause(0.2)
            # The paused view did not move.
            assert body.scroll_y == scroll
            assert page.stream.rows_back > rows_back

    run(check())


def test_health_runs_on_a_worker_and_shows_checking_first(tmp_path: Path) -> None:
    def slow_http(url: str, timeout: float):
        # Long enough that a blocking call would be obvious, short enough to keep the test quick.
        time.sleep(2.0)
        return 200, '{"loaded": true, "max_context": 131072}'

    svc, _events, _calls = service(tmp_path, http=slow_http)
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            svc._process = FakeProcess([])  # noqa: SLF001 - a live child, no start cost
            # pilot.press waits for the worker to finish, so time the action itself: the
            # bound proves the request left the UI thread, not the machine's speed.
            started = time.perf_counter()
            page.action_check_health()
            elapsed = time.perf_counter() - started
            assert elapsed < 0.8, elapsed
            state = str(page.query_one("#server-state").render())
            assert "checking" in state.lower(), state
            for _ in range(120):
                if page.checking is False and "health" in page.last_message:
                    break
                await pilot.pause(0.05)
            assert page.last_message.startswith("/health"), page.last_message
            assert "checking" not in str(page.query_one("#server-state").render())

    run(check())


def test_start_returns_at_once_while_the_tokenizer_stage_runs(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, pack=False)
    stages: list = []

    def slow_stage(argv, on_line, cwd):
        stages.append(argv)
        time.sleep(0.4)
        pack = Path(argv[argv.index("--out") + 1]) / "tokenizer"
        pack.mkdir(parents=True, exist_ok=True)
        for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
            (pack / name).write_text("{}", encoding="utf-8")
        if on_line:
            on_line("tokenizer: pack ready")
        return 0

    svc = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: FakeProcess([]),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: False,
        stage_runner=slow_stage,
        clock=lambda: 5.0,
    )
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            started = time.perf_counter()
            await pilot.press("S")
            elapsed = time.perf_counter() - started
            # The stage sleeps 0.4 s; half of it is the gate, and the rest is
            # key dispatch, so a blocked start would be far above both.
            assert elapsed < 0.35, elapsed
            assert page.busy_note, page.busy_note
            assert "loading" in str(page.query_one("#server-state").render())
            for _ in range(60):
                if not page.busy_note:
                    break
                await pilot.pause(0.05)
            assert stages, "the tokenizer stage never ran"
            assert page.last_message.startswith("started"), page.last_message

    run(check())


def test_the_sensor_row_reads_on_a_worker_and_stays_off_the_live_page(
    tmp_path: Path,
) -> None:
    """The tick never runs nvidia-smi, and a run never shows an activity stack."""

    class SlowSampler:
        def __init__(self) -> None:
            self.release = threading.Event()
            self.calls = 0

        def sample(self) -> HeatSnapshot:
            self.calls += 1
            self.release.wait(5.0)
            return HeatSnapshot(1.0, GpuInfo(busy=42.0), CpuInfo(percent=10.0), (), "")

    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [" ready  http://127.0.0.1:8099/v1"]
    sampler = SlowSampler()
    page = ServerPage(svc, sampler=sampler, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            try:
                started = time.perf_counter()
                page.reload()
                elapsed = time.perf_counter() - started
                # The fake sensor is still inside sample(); a blocking read
                # would be here until it is released.
                assert elapsed < 0.5, elapsed
                # The activity row is not part of the live page.
                assert not page.query_one("#server-activity").display
                assert not page.query_one("#server-health").display
                for _ in range(100):
                    if sampler.calls:
                        break
                    await pilot.pause(0.02)
                assert sampler.calls == 1, sampler.calls
            finally:
                sampler.release.set()
            for _ in range(100):
                if page.last_heat is not None:
                    break
                await pilot.pause(0.02)
            assert page.last_heat is not None
            assert page.last_heat.gpu.busy == 42.0
            await pilot.pause()
            # A later tick keeps the value for the stopped view; it never
            # paints an activity block over the log.
            page.reload()
            assert page.last_heat is not None
            assert not page.query_one("#server-activity").display
            state = str(page.query_one("#server-state").render())
            assert "42%" not in state, state

    run(check())


def test_a_stopped_server_tick_does_not_wait_for_the_port_probe(tmp_path: Path) -> None:
    def slow_probe(port: int) -> bool:
        time.sleep(0.4)
        return state["open"]

    state = {"open": False}
    svc, _events, _calls = service(tmp_path, probe=slow_probe)
    assert svc.start().ok
    state["open"] = True
    assert svc.stop().ok  # this stop may probe; the tick must not
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            started = time.perf_counter()
            page.reload()
            elapsed = time.perf_counter() - started
            assert elapsed < 0.05, elapsed
            assert str(page.query_one("#server-state").render()).lower() == "unloading"

    run(check())


def test_a_dead_or_refused_server_shows_the_reason_not_no_model(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text("hyper: unknown option --foo\n", encoding="utf-8")
    svc._process.code = 7  # noqa: SLF001 - the fake child exited
    page = ServerPage(svc, id="page-server", classes="page")

    async def dead() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            state = str(page.query_one("#server-state").render())
            assert state.lower().startswith("failed"), state
            reason = page.query_one("#server-reason")
            assert reason.display
            assert "--foo" in str(reason.render())
            assert str(page.query_one("#server-state").render()) != "No model is running."

    run(dead())

    refused_svc = ServerService(
        make_lab(tmp_path),
        process_factory=lambda argv, cwd, log: FakeProcess([]),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: True,
        holder=lambda port: PortHolder(port, "chrome.exe", 777, "chrome.exe"),
        clock=lambda: 1.0,
    )
    refused_page = ServerPage(refused_svc, id="page-server", classes="page")

    async def refused() -> None:
        async with mount(refused_page) as pilot:
            await pilot.pause(0.3)
            refused_page.focus()
            await pilot.press("S")
            for _ in range(40):
                if not refused_page.busy_note:
                    break
                await pilot.pause(0.05)
            assert "chrome.exe" in refused_page.last_message, refused_page.last_message
            reason = refused_page.query_one("#server-reason")
            assert reason.display
            assert "chrome.exe" in str(reason.render())
            assert str(refused_page.query_one("#server-state").render()).lower() == "failed"

    run(refused())


# --------------------------------------------------------------------------
# Repair wave: visible recovery, one shared word, a line-age signal
# --------------------------------------------------------------------------
def test_a_failed_start_shows_retry_clear_exit_code_and_the_last_line(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    (tmp_path / "lab" / "logs" / "qwen-test.log").write_text(
        "hyper: unknown option --foo\n", encoding="utf-8"
    )
    svc._process.code = 7  # noqa: SLF001 - the fake child exited
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert str(page.query_one("#server-state").render()).lower().startswith(
                "failed"
            )
            reason = str(page.query_one("#server-reason").render())
            assert "exit code 7" in reason, reason
            assert "--foo" in reason, reason
            actions = page.query_one("#server-actions")
            assert actions.display
            assert "S retry" in str(actions.render())
            assert "x clear" in str(actions.render())
            assert page.stream.display
            assert not page.query_one("#server-empty-wrap").display

    run(check())


def test_the_server_state_and_health_use_the_one_shared_word(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            state = str(page.query_one("#server-state").render())
            assert "loading" in state.lower(), state
            assert "starting" not in state.lower(), state
            # The health word lives on the one status line; there is no
            # second status strip while the run is alive.
            health = page.query_one("#server-health")
            assert not health.display
            assert str(health.render()) == ""

    run(check())


def test_a_quiet_run_shows_the_age_of_the_last_engine_output(tmp_path: Path) -> None:
    now = {"t": 100.0}
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [" read      8,192 /   8,192     12.4 s     661 tok/s"]
    page = ServerPage(svc, clock=lambda: now["t"], id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            plain = str(page.query_one("#server-state").render())
            assert "no output 0 s" in plain, plain
            assert "stalled" not in plain, plain
            now["t"] = 116.0
            page.reload()
            await pilot.pause()
            plain = str(page.query_one("#server-state").render())
            assert "no output 16 s" in plain, plain
            assert "stalled" in plain, plain
            # A new engine line resets the age.
            svc.task_lines = [
                " read      8,192 /   8,192     12.4 s     661 tok/s",
                " answer      41 /     512      0.5 s    81.3 tok/s",
            ]
            now["t"] = 118.0
            page.reload()
            await pilot.pause()
            plain = str(page.query_one("#server-state").render())
            assert "no output 0 s" in plain, plain
            assert "stalled" not in plain, plain

    run(check())


def test_the_stall_word_survives_the_narrowest_window(tmp_path: Path) -> None:
    """At 80x24 the old line cut the clock, so a stuck run looked healthy."""
    now = {"t": 100.0}
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    svc.task_lines = [
        " ready  http://127.0.0.1:8099/v1",
        " read      8,192 /   8,192     12.4 s     661 tok/s",
    ]
    page = ServerPage(svc, clock=lambda: now["t"], id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            now["t"] = 116.0
            page.reload()
            await pilot.pause()
            plain = str(page.query_one("#server-state").render())
            assert "no output 16 s" in plain, plain
            assert "stalled" in plain, plain
            assert "http://127.0.0.1:8099/" in plain, plain

    run(check())


# --------------------------------------------------------------------------
# Start failures name the cause and the one next action
# --------------------------------------------------------------------------
def test_a_missing_engine_is_refused_before_the_server_starts(tmp_path: Path) -> None:
    svc, _events, calls = service(tmp_path)
    svc.lab.engine_file.unlink()
    result = svc.start()
    assert result.ok is False
    assert "engine is missing" in result.message, result.message
    assert str(svc.lab.engine_file) in result.message, result.message
    assert "Build page" in result.message, result.message
    assert calls == []
    assert svc.snapshot().state == "failed"


def test_a_missing_model_names_the_file_and_where_to_fix_it(tmp_path: Path) -> None:
    svc, _events, calls = service(tmp_path)
    model = svc.models()[0]
    Path(model["gguf"]).unlink()
    result = svc.start()
    assert result.ok is False
    assert "cannot start" in result.message, result.message
    assert str(model["gguf"]) in result.message, result.message
    assert "Models page" in result.message, result.message
    assert calls == []


def test_a_failed_tokenizer_stage_names_the_tool_and_the_way_out(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path, pack=False)
    calls: list = []

    def stage(argv, on_line, cwd):
        raise FileNotFoundError("tools/hyper_tokenizer.py")

    svc = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: calls.append(argv),
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: False,
        stage_runner=stage,
        clock=lambda: 1.0,
    )
    result = svc.start()
    assert result.ok is False
    assert "tokenizer stage did not run" in result.message, result.message
    assert "hyper_tokenizer.py" in result.message, result.message
    assert "reinstall the lab" in result.message, result.message
    assert calls == []


def test_a_server_that_stops_on_a_busy_port_is_explained_in_words(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)
    assert svc.start().ok
    log = tmp_path / "lab" / "logs" / "qwen-test.log"
    log.write_text(
        "OSError: [WinError 10048] Only one usage of each socket address\n",
        encoding="utf-8",
    )
    svc._process.code = 1  # noqa: SLF001 - the fake child exited
    snap = svc.snapshot()
    assert snap.state == "failed"
    assert "the server stopped" in snap.detail, snap.detail
    assert "port is already in use" in snap.detail, snap.detail
    assert "Models page" in snap.detail, snap.detail


def test_x_clears_a_failed_run_instead_of_asking_to_stop_nothing(
    tmp_path: Path,
) -> None:
    svc, events, _calls = service(tmp_path)
    assert svc.start().ok
    (tmp_path / "lab" / "logs" / "qwen-test.log").write_text(
        "hyper: unknown option --foo\n", encoding="utf-8"
    )
    svc._process.code = 7  # noqa: SLF001 - the fake child exited
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert str(page.query_one("#server-state").render()).lower() == "failed"
            page.focus()
            page.clear_failure()
            await pilot.pause()
            assert type(page.app.screen).__name__ != "Dialog"
            assert str(page.query_one("#server-state").render()).lower() != "failed"
            assert not page.query_one("#server-reason").display
            assert "cleared" in page.last_message, page.last_message
            assert "terminate" not in events

    run(check())


# --------------------------------------------------------------------------
# Design contract 2026-12-03: an empty state and an honest follow key
# --------------------------------------------------------------------------
def test_the_empty_state_is_one_state_and_one_next_step_at_the_small_sizes(
    tmp_path: Path,
) -> None:
    svc, _events, _calls = service(tmp_path)

    async def at(size: tuple[int, int]) -> None:
        page = ServerPage(svc, id="page-server", classes="page")
        async with mount(page, size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert str(page.query_one("#server-state").render()) == ""
            assert str(page.query_one("#server-empty").render()) == "No model is running."
            assert (
                str(page.query_one("#server-empty-note").render())
                == "Choose a model on Launchers, or press S to start the selected one; its requests appear here."
            )
            assert page.query_one("#server-empty-wrap").display
            assert not page.query_one("#server-reason").display
            assert not page.query_one("#server-actions").display
            assert not page.stream.display
            for strip in pilot.app.screen._compositor.render_strips():
                assert len(strip.text.rstrip()) <= size[0], (size, strip.text)

    for size in ((80, 24), (100, 30), (160, 48)):
        run(at(size))


def test_follow_says_why_there_is_nothing_to_follow(tmp_path: Path) -> None:
    svc, _events, _calls = service(tmp_path)
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (100, 30)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            # With nothing running the log list is the surface; there is no
            # request feed to follow and no empty state to explain.
            assert page.view == "files"
            assert page.files_page.list_panel.display

    run(check())


def test_s_while_running_does_not_leave_a_failed_state_behind(tmp_path: Path) -> None:
    svc, events, calls = service(tmp_path)
    assert svc.start().ok
    page = ServerPage(svc, id="page-server", classes="page")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("S")
            await pilot.pause(0.3)
            assert "already running" in page.last_message, page.last_message
            assert page.last_error == ""
            assert len(calls) == 1
            assert "terminate" not in events

            svc.stop()
            page.reload()
            await pilot.pause()
            assert str(page.query_one("#server-state").render()).lower().startswith(
                "stopped"
            )

    run(check())


class LaneServerApp(ServerApp):
    def __init__(self, page: ServerPage) -> None:
        super().__init__(page)
        self.submitted: list[tuple[str, str | None, int]] = []

    def submit(self, name, work, *, key=None, priority=0):
        self.submitted.append((name, key, priority))
        return len(self.submitted)


def test_server_actions_join_the_lane_when_the_app_has_one(tmp_path: Path) -> None:
    svc, events, calls = service(tmp_path)
    page = ServerPage(svc, id="page-server", classes="page")
    app = LaneServerApp(page)

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.stop()
            page.busy_note = ""
            page.start()
            await pilot.pause()
            assert ("server-stop", "server-stop", 10) in app.submitted
            assert ("server-start", "server-start", 0) in app.submitted
            assert events == [] and calls == [], "the UI thread starts nothing"

    run(check())
