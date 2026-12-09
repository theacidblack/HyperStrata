"""The Launchers page: row states, the four verbs, navigation, render."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.components import EmptyState  # noqa: E402
from hyperlab.pages.launchers.page import LaunchersPage  # noqa: E402
from hyperlab.pages.launchers.rows import STATE_WORDS, build_rows  # noqa: E402
from hyperlab.services import sensors  # noqa: E402
from hyperlab.services.server import ServerService  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402

READ = "   read      8,192 /   8,192     12.4 s     661 tok/s"
REQ = "    req    8,192       0     12 ms    661 tok/s    81.3 tok/s"
DONE = "   done       41      0.5 s    81.3 tok/s   drafts 72%   cache 88.4%"


def run(coro):
    return asyncio.run(coro)


def fake_sampler() -> sensors.HeatSampler:
    return sensors.HeatSampler(
        run=lambda argv, timeout: (-1, "", "missing"),
        which=lambda name: None,
        cpu_reader=lambda: (None, "no counter in tests"),
        mem_reader=lambda: (None, None, "no counter in tests"),
        counts=lambda: (None, None),
        clock=lambda: 0.0,
    )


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


def _row(ident: str, gguf: str, title: str | None = None) -> dict:
    return {
        "id": ident,
        "name": title or ident,
        "title": title or ident,
        "gguf": gguf,
        "port": 8099,
        "ctx": "131072",
        "kv": "q4_0",
        "threads": "6",
        "batch": "1024",
        "draft": False,
    }


def make_lab(tmp_path: Path, rows: list[dict] | None = None) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True, exist_ok=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    (dev / "tools").mkdir(parents=True, exist_ok=True)
    home = tmp_path / "lab"
    for name in ("logs", "run"):
        (home / name).mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(b"engine")
    if rows is None:
        rows = [_row("qwen-test", str(tmp_path / "model.gguf"))]
        write_gguf(tmp_path / "model.gguf", "qwen35moe")
    models = home / "models.json"
    models.write_text(json.dumps({"models": rows}), encoding="utf-8")
    # A ready tokenizer pack in the test lab, so a start never runs the real
    # tokenizer tool and never touches the owner's packs folder.
    tokenizer = home / "packs" / "qwen-test" / "tokenizer"
    tokenizer.mkdir(parents=True, exist_ok=True)
    for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
        (tokenizer / name).write_text("{}", encoding="utf-8")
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
        packs_dir=home / "packs",
    )


def service(lab: catalog.LabPaths) -> tuple[ServerService, list, list]:
    events: list = []
    calls: list = []

    def factory(argv, cwd, log):
        calls.append((argv, cwd, log))
        return FakeProcess(events)

    def stage(argv, on_line, cwd):
        pack = Path(argv[argv.index("--out") + 1]) / "tokenizer"
        pack.mkdir(parents=True, exist_ok=True)
        for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
            (pack / name).write_text("{}", encoding="utf-8")
        return 0

    return (
        ServerService(
            lab,
            process_factory=factory,
            http=lambda url, timeout: (200, '{"loaded": true}'),
            probe=lambda port: False,
            holder=lambda port: None,
            clock=lambda: 1000.0,
            stage_runner=stage,
        ),
        events,
        calls,
    )


class LaunchersApp(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    """
    BINDINGS: list = []

    def __init__(self, page: LaunchersPage) -> None:
        super().__init__()
        self.launchers_page = page
        self.current_page = "launchers"
        self.shown: list[str] = []
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.launchers_page

    def action_show_page(self, page: str) -> None:
        self.shown.append(page)


def mount(page: LaunchersPage, size: tuple[int, int] = (120, 36)):
    return LaunchersApp(page).run_test(size=size)


def page_for(svc: ServerService) -> LaunchersPage:
    return LaunchersPage(
        svc, sampler=fake_sampler(), id="page-launchers", classes="page"
    )


# --------------------------------------------------------------------------
# Row states and reasons
# --------------------------------------------------------------------------
def test_each_row_carries_an_honest_state_and_a_reason_only_when_needed(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "loop.gguf", "inkling2_loop")
    (tmp_path / "bad.gguf").write_bytes(b"not a gguf")
    lab = make_lab(
        tmp_path,
        [
            _row("qwen-test", good, "Qwen test"),
            _row("gone", str(tmp_path / "gone.gguf"), "Gone"),
            _row("bad", str(tmp_path / "bad.gguf"), "Bad"),
            _row("loop", str(tmp_path / "loop.gguf"), "Loop"),
        ],
    )
    svc, _events, _calls = service(lab)
    rows = {row.id: row for row in build_rows(svc)}

    assert rows["qwen-test"].state == "ready"
    # A ready row needs no sentence: the state word already said it.
    assert rows["qwen-test"].reason == ""
    assert rows["gone"].state == "missing file"
    assert "not there" in rows["gone"].reason
    assert rows["bad"].state == "not ready"
    assert rows["bad"].reason
    # inkling2_loop is the same family in its loop layout; it runs.
    assert rows["loop"].state == "ready"
    assert rows["loop"].reason == ""


def test_a_half_made_launcher_names_the_key_that_opens_its_editor(
    tmp_path: Path,
) -> None:
    lab = make_lab(
        tmp_path, [_row("gone", str(tmp_path / "gone.gguf"), "Gone model")]
    )
    svc, _events, _calls = service(lab)
    row = build_rows(svc)[0]
    assert row.state == "missing file"
    assert "press enter" in row.reason
    assert "editor" in row.reason


def test_the_last_run_is_stopped_and_a_crash_is_failed(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    (lab.run_dir / "qwen-test.json").write_text("{}", encoding="utf-8")
    svc, _events, _calls = service(lab)
    rows = {row.id: row for row in build_rows(svc)}
    assert rows["qwen-test"].state == "stopped"
    assert "stopped" in rows["qwen-test"].reason

    svc, _events, _calls = service(lab)
    assert svc.start().ok
    svc._process.code = 1  # noqa: SLF001 - the fake server exits
    rows = {row.id: row for row in build_rows(svc)}
    assert rows["qwen-test"].state == "failed"
    assert "exited" in rows["qwen-test"].reason


def test_a_running_row_follows_the_engine_phase(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    log = lab.logs_dir / "qwen-test.log"

    log.write_text(" load  experts loaded: in 8.4 s\n", encoding="utf-8")
    assert build_rows(svc)[0].state == "loading"
    log.write_text(READ + "\n", encoding="utf-8")
    assert build_rows(svc)[0].state == "prefill"
    log.write_text(" answer  41 / 512  0.5 s  81.3 tok/s\n", encoding="utf-8")
    row = build_rows(svc)[0]
    assert row.state == "answering"
    assert row.running
    assert row.reason


def test_the_state_words_are_the_one_vocabulary() -> None:
    # V-DS-03: a page keeps no second state table.  The old expectation pinned
    # a private legacy set; the rule is that the page shows run_feed's words.
    from hyperlab.pages.launchers.rows import STATE_MARKS
    from hyperlab.services import run_feed

    assert STATE_WORDS is run_feed.STATE_WORDS
    for word in ("ready", "loading", "prefill", "answering", "stopped", "failed"):
        assert word in STATE_WORDS
    # Every word the page paints is one of the vocabulary's, never a new one.
    for _glyph, word, _role in STATE_MARKS.values():
        assert word in STATE_WORDS, word


# --------------------------------------------------------------------------
# The four verbs
# --------------------------------------------------------------------------
def test_enter_starts_the_server_with_the_run_config_in_one_action(
    tmp_path: Path,
) -> None:
    """The owner order: one action starts the model, nothing to answer first."""
    lab = make_lab(tmp_path)
    svc, _events, calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("enter")
            await pilot.pause(0.4)
            assert type(page.app.screen).__name__ == "Screen"
            assert len(calls) == 1
            argv = calls[0][0]
            assert Path(argv[1]).name == "server.py"
            assert argv[2:4] == ["--engine", "hyper"]
            assert argv[4] == "--port" and argv[5].isdigit()
            assert argv[6] == "--config"
            assert Path(argv[7]).name == "qwen-test.json"
            assert "started" in page.last_message
            # The sentence names the run config the lab chose for the user.
            assert "run config qwen-test.json" in page.last_message

    run(check())


def test_the_ram_answer_starts_the_model_with_the_confirmation(
    tmp_path: Path,
) -> None:
    """C2: the RAM question's Start must reach start(confirm=True)."""
    lab = make_lab(tmp_path)
    svc, _events, calls = service(lab)
    svc.memory_note = lambda model: (
        "this model needs 21 GB and this PC has 16 GB of RAM"
    )
    seen: list = []
    real_start = svc.start

    def spy_start(model=None, **kwargs):
        seen.append(bool(kwargs.get("confirm")))
        return real_start(model, **kwargs)

    svc.start = spy_start
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            assert "21 GB" in str(page.app.screen.query_one(".dialog-body").render())
            assert calls == []
            await pilot.press("y")
            await pilot.pause(0.4)
            assert seen == [True]
            assert len(calls) == 1, calls
            assert page.last_message.startswith("started")

    run(check())


def test_x_stops_the_server_only_after_the_confirm(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, events, _calls = service(lab)
    assert svc.start().ok
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.action_stop()
            await pilot.pause()
            assert "terminate" not in events
            await pilot.press("y")
            await pilot.pause(0.3)
            assert "terminate" in events
            assert svc.snapshot().pid is None

    run(check())


def test_b_opens_the_selected_run_log(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    (lab.logs_dir / "qwen-test.log").write_text(DONE + "\n", encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("b")
            await pilot.pause()
            assert page.app.shown == ["logs"]
            assert page.last_message == "opened qwen-test.log"

    run(check())


def test_b_says_so_when_the_run_has_no_log(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("b")
            await pilot.pause()
            assert page.app.shown == []
            assert "no run log" in page.last_message

    run(check())


def test_o_reloads_the_list(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("o")
            await pilot.pause()
            assert page.last_message == "refreshed"

    run(check())


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
def test_arrows_home_end_and_the_page_keys_move_one_row_at_a_time(tmp_path: Path) -> None:
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row(f"m{index}", good, f"Model {index}") for index in range(5)]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            assert page.selected_index == 0
            await pilot.press("down", "down")
            await pilot.pause()
            assert page.selected_index == 2
            await pilot.press("end")
            await pilot.pause()
            assert page.selected_index == 4
            await pilot.press("home")
            await pilot.pause()
            assert page.selected_index == 0
            await pilot.press("pagedown")
            await pilot.pause()
            assert page.selected_index == 4
            await pilot.press("pageup")
            await pilot.pause()
            assert page.selected_index == 0
            await pilot.press("up")
            await pilot.pause()
            assert page.selected_index == 0

    run(check())


def test_the_page_bindings_leave_the_global_keys_alone() -> None:
    bindings = {binding.key: binding.action for binding in LaunchersPage.BINDINGS}
    assert bindings["enter"] == "run"
    assert "k" not in bindings, "stop belongs to the shell's one x key"
    assert bindings["b"] == "task_view"
    assert bindings["o"] == "refresh"
    assert bindings["ctrl+r"] == "restore"
    assert bindings["t"] == "presets"
    for key in ("up", "down", "home", "end", "pageup", "pagedown"):
        assert key in bindings
    assert {"1", "2", "3", "4", "5", "6", "q", "r", "x"}.isdisjoint(bindings)


def test_t_opens_the_preset_picker_for_the_selected_launcher(tmp_path: Path) -> None:
    """T sets the launcher from presets on this page, not through the Models page."""
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.2)
            page.reload()
            await pilot.pause(0.2)
            assert page.rows
            await pilot.press("t")
            await pilot.pause(0.2)
            assert pilot.app.screen.__class__.__name__ == "PresetPickerScreen"
            assert pilot.app.screen.row["id"] == page.rows[0].id

    run(check())


# --------------------------------------------------------------------------
# The timer and the layout
# --------------------------------------------------------------------------
def test_the_one_second_timer_runs_only_while_the_page_is_visible(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    (lab.logs_dir / "qwen-test.log").write_text(
        REQ + "\n" + DONE + "\n", encoding="utf-8"
    )
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            assert page._timer is not None  # noqa: SLF001
            assert page._timer._interval == pytest.approx(1.0)  # noqa: SLF001
            page.app.current_page = "engine"
            before = len(page.feed.samples("decode"))
            page._tick()  # noqa: SLF001 - a hidden page samples nothing
            assert len(page.feed.samples("decode")) == before
            page.on_hide(None)
            assert page._timer is None  # noqa: SLF001

    run(check())


def test_a_hidden_page_stops_its_timer_and_a_shown_page_restarts_it(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.2)
            assert page._timer is not None  # noqa: SLF001
            page.display = False
            await pilot.pause(0.2)
            assert page._timer is None  # noqa: SLF001
            page.display = True
            await pilot.pause(0.2)
            assert page._timer is not None  # noqa: SLF001

    run(check())


def test_an_empty_lab_shows_the_empty_state_with_its_reason(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, [])
    svc, _events, _calls = service(lab)

    async def check(size: tuple[int, int]) -> None:
        page = page_for(svc)
        async with mount(page, size) as pilot:
            await pilot.pause(0.2)
            page.reload()
            await pilot.pause(0.1)
            width, height = size
            assert page.rows == []
            assert page.query_one("#launcher-empty").display
            assert not page.query_one("#launcher-table").display
            state = page.query_one("#launcher-empty-state", EmptyState)
            reason = str(state.render()).lower()
            assert "model" in reason
            assert state.region.width > 0 and state.region.height > 0
            assert state.region.right <= page.list_panel.region.right, (size, state.region)
            assert state.region.bottom <= page.list_panel.region.bottom, (size, state.region)
            assert page.region.right <= width and page.region.bottom <= height
            assert page.live_panel.region.right <= width
            assert page.live_panel.region.bottom <= height

    run(check((80, 24)))
    run(check((120, 36)))


def test_the_page_renders_at_120x36_and_80x24(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    (lab.logs_dir / "qwen-test.log").write_text(
        READ + "\n" + REQ + "\n" + DONE + "\n", encoding="utf-8"
    )

    async def check(size: tuple[int, int]) -> None:
        page = page_for(svc)
        async with mount(page, size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, height = size
            assert page.region.right <= width
            assert page.region.bottom <= height
            assert page.list_panel.region.right <= width
            assert page.live_panel.region.right <= width

            list_width, list_body = page.list_panel.geometry()
            list_lines = page.list_panel.build_lines(list_width, list_body)
            assert len(list_lines) <= list_body
            assert all(len(line) <= list_width for line in list_lines)
            assert any("qwen-test" in line or "Qwen test" in line for line in list_lines)

            live_width, live_body = page.live_panel.geometry()
            live_lines = page.live_panel.build_lines(live_width, live_body)
            assert len(live_lines) <= live_body
            assert all(len(line) <= live_width for line in live_lines)
            text = "\n".join(live_lines)
            if width >= 100:
                # The detail block is about the selected launcher, not the
                # whole machine: its file and run facts, no Build/Server copy.
                assert "qwen-test" in text
                assert "file" in text and "ctx" in text and "kv" in text
                assert "ENGINE" not in text
                assert "SERVER" not in text
                assert "PROFILE" not in text
            else:
                shown = [line for line in live_lines if line.strip()]
                assert len(shown) == 1, live_lines
            assert page.query_one("#launchers-note") is not None

    run(check((120, 36)))
    run(check((80, 24)))


def test_the_detail_block_names_the_selected_launcher_and_its_run_facts(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    (lab.logs_dir / "qwen-test.log").write_text(REQ + "\n" + DONE + "\n", encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.list_panel.geometry()
            left = "\n".join(page.list_panel.build_lines(width, body))
            assert left.lstrip().startswith("LAUNCHERS")
            assert "LAUNCHER" in left and "STATE" in left
            live_width, live_body = page.live_panel.geometry()
            live = page.live_panel.build_lines(live_width, live_body)
            text = "\n".join(live)
            # The selected launcher's own facts, in the order the eye needs.
            assert text.index("qwen-test") < text.index("ctx")
            assert "ctx" in text and "q4_0" in text
            assert "file" in text and "model.gguf" in text
            if "tok/s" in text:
                assert text.index("ctx") < text.index("tok/s")

    run(check())


def test_a_long_title_is_the_identity_and_is_never_cut_mid_word(tmp_path: Path) -> None:
    long_name = "Qwen3.8-KAT-AgentWorld-35B-A3B-Coder-Q4_K_M"
    model = tmp_path / "model.gguf"
    write_gguf(model, "qwen35moe", name=long_name)
    lab = make_lab(tmp_path, [_row("long", str(model), long_name)])
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.list_panel.geometry()
            lines = page.list_panel.build_lines(width, body)
            text = "\n".join(lines)
            # The launcher title is the identity; the file lives in the detail.
            assert long_name in text, lines
            assert "model.gguf" not in text, lines
            assert lines[0].strip().startswith("LAUNCHERS"), lines
            assert "1 of 1 files ok" in lines[0], lines
            assert lines[1].startswith("    LAUNCHER")
            assert "STATE" in lines[1]
            # A ready selection does not repeat its reason under the list.
            assert not any(line.startswith("reason") for line in lines)
            live_width, live_body = page.live_panel.geometry()
            live = page.live_panel.build_lines(live_width, live_body)
            detail = "\n".join(live)
            assert "model.gguf" in detail, detail
            assert "file" in detail, detail
            assert not any("samples" in line for line in live)
            # The page's keys now live in the shell's footer, one source.
            from hyperlab import keymap

            hints = keymap.hint("launchers", 120)
            assert "enter run" in hints and "o refresh" in hints
            # Stop is the shell's global x key, documented in ? help, not a
            # launchers page verb; the footer stays the page's own map.
            assert "stop" not in hints
            help_text = "\n".join(keymap.help_lines("launchers", 120))
            assert "x" in help_text and "stop the running model" in help_text
            assert "b" in help_text

    run(check())


def test_an_empty_log_reads_n_a_never_zero(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.live_panel.geometry()
            lines = page.live_panel.build_lines(width, body)
            text = "\n".join(lines)
            # No run yet: the detail names the launcher, it does not invent a
            # second server block or a zero rate.
            assert "qwen-test" in text, text
            assert "ready" in text, text
            assert "no model loaded" not in text
            assert " 0 tok/s" not in text
            assert "tok/s" not in text

    run(check())


# --------------------------------------------------------------------------
# Repair round 1: the control law on the list
# --------------------------------------------------------------------------
def _five(tmp_path: Path):
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row(f"m{index}", good, f"Model {index}") for index in range(5)]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    return lab, svc


def test_w_and_s_move_the_cursor_through_the_shell_hook(tmp_path: Path) -> None:
    """The shell sends w/s to move_cursor; the page must honour it."""
    lab, svc = _five(tmp_path)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            assert page.move_cursor(1) is True
            assert page.selected_index == 1
            assert page.move_cursor(-1) is True
            assert page.selected_index == 0
            assert page.move_cursor(-1) is True
            assert page.selected_index == 0
            assert page.page_move(1) is True
            assert page.selected_index > 0
            assert page.cursor_home() is True
            assert page.selected_index == 0
            assert page.cursor_end() is True
            assert page.selected_index == 4

    run(check())


def test_click_selects_and_a_double_click_launches(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            assert page.selected_index == 0
            await pilot.click("#launcher-table", offset=(5, 2))
            await pilot.pause()
            assert page.selected_index == 0
            assert calls == []
            await pilot.click("#launcher-table", offset=(5, 2), times=2)
            await pilot.pause(0.4)
            assert len(calls) == 1, "a double click is Enter and starts the model"

    run(check())


def test_delete_asks_then_removes_the_row_and_keeps_the_file(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    page = page_for(svc)
    model_file = tmp_path / "model.gguf"

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            assert page.remove_selected() is True
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            assert len(page.rows) == 5
            await pilot.press("y")
            await pilot.pause(0.3)
            assert len(page.rows) == 4
            assert "removed Model 0" in page.last_message
            assert model_file.is_file()
            saved = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))
            assert [row["id"] for row in saved["models"]] == ["m1", "m2", "m3", "m4"]

    run(check())


def test_the_run_view_opens_from_a_running_row(tmp_path: Path) -> None:
    """Enter on the running row returns to its run, as the old lab did."""
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    pushed: list = []
    page = page_for(svc)

    class PushingApp(LaunchersApp):
        def push_page(self, widget, on_close=None) -> None:  # noqa: ANN001
            pushed.append(widget)
            self.push_screen(widget)

    async def check() -> None:
        async with PushingApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert pushed, "a running row must open its run, not a second start"
            assert pushed[0].SCREEN_KEY == "load"

    run(check())

def test_the_shell_w_s_and_delete_reach_the_launch_list(tmp_path: Path, monkeypatch) -> None:
    """The real shell: w/s move the cursor and del asks the page to remove."""
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    lab, svc = _five(tmp_path)
    monkeypatch.setattr(server_module, "_SERVICE", svc)
    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("3")
            await pilot.pause(0.2)
            page = app.query_one("#page-launchers")
            assert page.selected_index == 0
            await pilot.press("s")
            await pilot.pause()
            assert page.selected_index == 1
            await pilot.press("w")
            await pilot.pause()
            assert page.selected_index == 0
            await pilot.press("delete")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()

    run(check())


def test_x_always_asks_before_unloading(tmp_path: Path) -> None:
    """X is pinned to the offload question, even with no process left."""
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.action_stop()
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert type(page.app.screen).__name__ != "Dialog"

    run(check())


def test_a_launch_lands_on_the_server_page_with_a_load_view(
    tmp_path: Path, monkeypatch
) -> None:
    """Owner order: a launch shows its run state and a dedicated load view."""
    lab, svc = _five(tmp_path)
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    monkeypatch.setattr(server_module, "_SERVICE", svc)
    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("3")
            await pilot.pause(0.2)
            await pilot.press("enter")  # engage Launchers
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert app.current_page == "server"
            # The load view belongs to a slow launch; a fake that is already
            # ready dismisses it at once. Either way the run lands on Server,
            # with its own page mounted and the task origin recorded.
            if app.active_screen_key() == "load":
                await pilot.press("escape")
                await pilot.pause()
            assert app.query("#page-server")
            assert app.task_origin == "server"
            assert len(app.screen_stack) == 1
            assert app.current_page == "server"

    run(check())


def test_b_returns_to_the_running_task_from_any_tab(
    tmp_path: Path, monkeypatch
) -> None:
    """B returns to the page that started the run, wherever the cursor is."""
    lab, svc = _five(tmp_path)
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    monkeypatch.setattr(server_module, "_SERVICE", svc)
    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("3")
            await pilot.pause(0.2)
            await pilot.press("enter")  # engage Launchers
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert app.current_page == "server"
            await pilot.press("escape")
            await pilot.pause()
            app.land_on_page("engine")
            await pilot.pause()
            await pilot.press("b")
            await pilot.pause()
            assert app.current_page == "server"

    run(check())


def test_esc_leaves_the_launchers_page_one_level_at_a_time(
    tmp_path: Path, monkeypatch
) -> None:
    """Esc climbs page -> tab row, and the tab row then stays put.

    The shell's documented model is: Esc on the tab row notifies and never
    jumps to another page by surprise.
    """
    lab, svc = _five(tmp_path)
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    monkeypatch.setattr(server_module, "_SERVICE", svc)
    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("3")
            await pilot.pause(0.2)
            assert app.current_page == "launchers"
            # One key opens the tab and engages it.
            assert app.focus_level == "page"
            await pilot.press("escape")
            await pilot.pause()
            assert app.focus_level == "nav"
            assert app.current_page == "launchers"
            await pilot.press("escape")
            await pilot.pause()
            # On the tab row Esc notifies; it never jumps to another page.
            assert app.current_page == "launchers"
            assert app.focus_level == "nav"

    run(check())


def test_the_profile_line_reads_this_models_own_engine_log(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    (lab.logs_dir / "qwen-test.engine.log").write_text(
        "hyper: loaded in 8.4 s\nprofile: wrote 48 layers x 128 experts\n",
        encoding="utf-8",
    )
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.live_panel.geometry()
            text = "\n".join(page.live_panel.build_lines(width, body))
            assert "last run" in text
            assert "profile: wrote 48 layers" in text, text
            assert "the log has no profile line" not in text

    run(check())

def test_a_second_start_asks_then_swaps_the_labs_own_server(tmp_path: Path) -> None:
    """The lab asks before it stops a live model and starts the new one."""
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row("m0", good, "Model 0"), _row("m1", good, "Model 1")]
    lab = make_lab(tmp_path, rows)
    svc, events, calls = service(lab)
    assert svc.start().ok
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 1
            page.list_panel.set_rows(page.rows, 1)
            page.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            assert "Model 0" in str(page.app.screen.query_one(".dialog-title").render())
            assert "terminate" not in events
            assert len(calls) == 1
            await pilot.press("y")
            await pilot.pause(0.6)
            assert type(page.app.screen).__name__ == "Screen"
            assert "terminate" in events
            assert len(calls) == 2, calls
            assert page.last_message.startswith("started")

    run(check())


def test_backspace_cancels_the_second_start_and_keeps_the_live_model(
    tmp_path: Path,
) -> None:
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row("m0", good, "Model 0"), _row("m1", good, "Model 1")]
    lab = make_lab(tmp_path, rows)
    svc, events, calls = service(lab)
    assert svc.start().ok
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 1
            page.list_panel.set_rows(page.rows, 1)
            page.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("backspace")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Screen"
            assert "terminate" not in events
            assert len(calls) == 1
            assert svc.is_alive()

    run(check())

def test_enter_on_a_row_the_engine_cannot_load_starts_nothing(tmp_path: Path) -> None:
    """Legacy: a row with no file opens its editor, never a doomed server."""
    lab = make_lab(
        tmp_path, [_row("gone", str(tmp_path / "gone.gguf"), "Gone model")]
    )
    svc, _events, calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert type(page.app.screen).__name__ == "Screen"
            assert calls == []
            assert "Models page" in page.last_message or "editor" in page.last_message

    run(check())

def test_a_failed_launch_says_one_sentence_and_the_page_is_ready_to_retry(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)

    def boom(*_args):
        raise OSError("no python here")

    svc = ServerService(
        lab,
        process_factory=boom,
        http=lambda url, timeout: (200, '{"loaded": true}'),
        probe=lambda port: False,
        holder=lambda port: None,
        clock=lambda: 1000.0,
        stage_runner=lambda argv, on_line, cwd: 0,
    )
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("enter")
            await pilot.pause(0.4)
            assert type(page.app.screen).__name__ == "Screen"
            assert page.last_message == "the server did not start: no python here"
            # C3: a factory that raises leaves a failed row, not a stuck load.
            assert page.rows and page.rows[0].state == "failed", page.rows
            # The page is not stuck: the next Enter tries again.
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert page.last_message == "the server did not start: no python here"

    run(check())


def test_the_page_shows_the_runs_own_elapsed_clock(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.live_panel.geometry()
            text = "\n".join(page.live_panel.build_lines(width, body))
            assert "started 0:00:00 ago" in text

    run(check())


def test_e_on_launchers_opens_the_editor_for_the_selected_model(
    tmp_path: Path, monkeypatch
) -> None:
    """E edits the selected launcher; the run key stays Enter."""
    lab, svc = _five(tmp_path)
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    monkeypatch.setattr(server_module, "_SERVICE", svc)
    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("3")
            await pilot.pause(0.2)
            page = app.query_one("#page-launchers")
            page.selected_index = 1
            await pilot.press("e")
            await pilot.pause(0.4)
            assert app.current_page == "models" or app.query("#page-editor")
            editor = app.query("#page-editor")
            assert editor, "the editor did not open"
            assert getattr(editor.first(), "model_id", "") == page.selected_row().id

    run(check())


def test_a_start_stays_on_the_page_and_never_locks_the_shell(tmp_path: Path) -> None:
    """The old lab kept the page: no full-screen wait over it."""
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)
    pushed: list = []

    class PushingApp(LaunchersApp):
        def push_page(self, widget, on_close=None) -> None:  # noqa: ANN001
            pushed.append(widget)
            self.push_screen(widget)

    async def check() -> None:
        async with PushingApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page._start_row(page.rows[0])
            await pilot.pause(0.3)
            assert pushed == [], "a start must not cover the page"
            assert lab.logs_dir.exists()

    run(check())


def test_copy_makes_a_named_variant_and_rename_keeps_the_model(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 1
            page.copy_selected()
            await pilot.pause(0.2)
            assert type(page.app.screen).__name__ == "TextDialog"
            field = page.app.screen.query_one("#text-dialog-input")
            field.value = "Model 1 vision"
            await pilot.press("enter")
            await pilot.pause(0.3)
            rows = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"]
            made = [row for row in rows if row.get("title") == "Model 1 vision"]
            assert made, rows
            assert made[0]["gguf"] == rows[1]["gguf"]
            assert made[0]["id"] != rows[1]["id"]

            page.selected_index = 0
            page.rename_selected()
            await pilot.pause(0.2)
            field = page.app.screen.query_one("#text-dialog-input")
            field.value = "Renamed launcher"
            await pilot.press("enter")
            await pilot.pause(0.3)
            rows = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"]
            assert rows[0]["title"] == "Renamed launcher"
            assert rows[0]["id"] == "m0"

    run(check())


def test_restore_puts_back_the_shipped_launcher(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    shipped = {
        "models": [
            {
                "id": "m0",
                "name": "Shipped name",
                "title": "Shipped name",
                "gguf": str(tmp_path / "model.gguf"),
                "ctx": "65536",
            }
        ]
    }
    lab.models_file.write_text(json.dumps(shipped), encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 0
            result = page.restore_selected()
            assert result.ok, result.message
            await pilot.pause(0.1)
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause(0.3)
            rows = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"]
            assert rows[0]["title"] == "Shipped name"
            assert rows[0]["ctx"] == "65536"

    run(check())


def test_restore_keeps_the_live_model_file_and_run_identity(tmp_path: Path) -> None:
    """A shipped seed has an empty gguf; restore must never erase the file."""
    lab, svc = _five(tmp_path)
    live = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"][0]
    live.update(
        {
            "arch": "qwen35moe",
            "quant": "Q4_K_M",
            "nextn": 1,
            "size": 1234567,
            "mmproj": str(tmp_path / "mmproj.gguf"),
            "vision": True,
            "port": 8123,
        }
    )
    (tmp_path / "mmproj.gguf").write_bytes(b"projector")
    lab.runtime_models_file.write_text(
        json.dumps({"models": [live]}), encoding="utf-8"
    )
    shipped = {
        "models": [
            {"id": "m0", "name": "Shipped", "title": "Shipped",
             "gguf": "", "ctx": "65536"}
        ]
    }
    lab.models_file.write_text(json.dumps(shipped), encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 0
            assert page.restore_selected().ok
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause(0.3)
            row = json.loads(
                lab.runtime_models_file.read_text(encoding="utf-8")
            )["models"][0]
            assert row["title"] == "Shipped"
            assert row["ctx"] == "65536"
            assert row["gguf"] == live["gguf"]
            assert row["id"] == "m0"
            for key in ("arch", "quant", "nextn", "size", "mmproj", "vision", "port"):
                assert row[key] == live[key], key

    run(check())


def test_restore_asks_first_and_enter_keeps_the_edited_row(tmp_path: Path) -> None:
    """Restoring overwrites the owner's edits, so it asks, and Enter keeps."""
    lab, svc = _five(tmp_path)
    shipped = {
        "models": [
            {"id": "m0", "name": "Shipped", "title": "Shipped",
             "gguf": str(tmp_path / "model.gguf"), "ctx": "65536"}
        ]
    }
    lab.models_file.write_text(json.dumps(shipped), encoding="utf-8")
    page = page_for(svc)
    before = lab.runtime_models_file.read_text(encoding="utf-8")

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 0
            page.focus()
            result = page.restore_selected()
            assert result.ok, result.message
            await pilot.pause()
            screen = page.app.screen
            assert type(screen).__name__ == "Dialog"
            assert "Model 0" in str(screen.query_one(".dialog-title").render())
            body = str(screen.query_one(".dialog-body").render())
            assert "model file stays" in body, body
            assert "port stays" in body, body
            # Enter with the cursor untouched takes Keep: nothing was replaced.
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(page.app.screen).__name__ != "Dialog"
            assert lab.runtime_models_file.read_text(encoding="utf-8") == before

    run(check())


def test_ctrl_r_reaches_the_restore_question(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    shipped = {
        "models": [
            {"id": "m0", "name": "Shipped", "title": "Shipped",
             "gguf": str(tmp_path / "model.gguf"), "ctx": "65536"}
        ]
    }
    lab.models_file.write_text(json.dumps(shipped), encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert type(page.app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause(0.3)
            rows = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))["models"]
            assert rows[0]["title"] == "Shipped"

    run(check())


def test_restore_refuses_a_user_only_launcher_without_a_dialog(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    shipped = {
        "models": [
            {"id": "m0", "name": "Shipped", "title": "Shipped",
             "gguf": str(tmp_path / "model.gguf"), "ctx": "65536"}
        ]
    }
    lab.models_file.write_text(json.dumps(shipped), encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 1
            result = page.restore_selected()
            await pilot.pause()
            assert not result.ok
            assert type(page.app.screen).__name__ != "Dialog"
            assert "your own" in page.last_message

    run(check())


def test_an_empty_list_names_the_key_that_makes_or_restores_a_launcher(
    tmp_path: Path,
) -> None:
    """A first-time owner with no rows must be told what to press."""
    lab = make_lab(tmp_path, [])
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.4)
            state = page.query_one("#launcher-empty-state", EmptyState)
            text = str(state.render()).lower()
            assert "press n" in text, text
            assert "as a launcher" in text, text
            assert "shipped default" in text, text
            assert "ctrl+r restores" in text, text
            assert "press o to refresh" in text, text
            assert "on models" in text, text
            assert "r on a row" not in text, text

    run(check())


def test_a_click_selects_the_row_under_the_pointer(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.4)
            assert page.selected_index == 0
            # The body starts below the CAPS and column-head lines (2 rows).
            await pilot.click("#launcher-table", offset=(5, 4))
            await pilot.pause()
            assert page.selected_index == 2
            assert page.selected_row().title == "Model 2"

    run(check())


def test_the_remove_question_names_the_row_and_marks_keep(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 2
            assert page.remove_selected() is True
            await pilot.pause()
            screen = page.app.screen
            assert type(screen).__name__ == "Dialog"
            title = str(screen.query_one(".dialog-title").render())
            assert "Model 2" in title, title
            # Enter with the cursor untouched takes the safe answer.
            await pilot.press("enter")
            await pilot.pause()
            assert len(page.rows) == 5, "Enter on the default must keep the row"

    run(check())


def test_create_and_restore_leave_the_cursor_on_the_previewed_row(
    tmp_path: Path,
) -> None:
    """The list cursor, the story preview and the saved row must agree."""
    lab, svc = _five(tmp_path)
    shipped = {
        "models": [
            {"id": "m3", "name": "Shipped", "title": "Shipped",
             "gguf": str(tmp_path / "model.gguf"), "ctx": "65536"}
        ]
    }
    lab.models_file.write_text(json.dumps(shipped), encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 1
            page.copy_selected()
            await pilot.pause(0.2)
            field = page.app.screen.query_one("#text-dialog-input")
            field.value = "A fresh copy"
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert page.selected_row().title == "A fresh copy"
            assert page.list_panel.current().title == "A fresh copy"
            assert page.list_panel.selected == page.selected_index

            # A shipped row keeps the shipped file's order, ahead of user rows.
            index = next(
                index for index, row in enumerate(page.rows) if row.id == "m3"
            )
            page.selected_index = index
            page.list_panel.set_rows(page.rows, index)
            await pilot.pause(0.1)
            result = page.restore_selected()
            assert result.ok, result.message
            await pilot.pause(0.1)
            await pilot.press("y")
            await pilot.pause(0.3)
            assert page.selected_row().title == "Shipped"
            assert page.list_panel.current().title == "Shipped"
            assert page.list_panel.selected == page.selected_index

    run(check())


def test_the_list_says_whether_pictures_are_on(tmp_path: Path) -> None:
    rows = [
        {**_row("m0", str(tmp_path / "a.gguf"), "Text only")},
        {**_row("m1", str(tmp_path / "b.gguf"), "With pictures"),
         "mmproj": str(tmp_path / "mm.gguf"), "vision": True},
        {**_row("m2", str(tmp_path / "c.gguf"), "Pictures off"),
         "mmproj": str(tmp_path / "mm.gguf"), "vision": False},
    ]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.list_panel.geometry()
            lines = page.list_panel.build_lines(width, body)
            assert "PICS" in lines[1], lines
            text = "\n".join(lines)
            body_lines = [line for line in lines[2:] if line.strip()]

            def pics(word: str) -> str:
                for line in body_lines:
                    if word in line:
                        return line
                return ""

            assert "  on    " in pics("With pictures"), body_lines
            assert "  off   " in pics("Pictures off"), body_lines
            assert "  --    " in pics("Text only"), body_lines

    run(check())


def test_delete_on_the_launcher_row_asks_through_the_shell_key(tmp_path: Path) -> None:
    """Del is a shell key: it must reach the page's question, not vanish."""
    lab, svc = _five(tmp_path)
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        import hyperlab.services.server as _srv

        _srv._SERVICE = svc
        try:
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.press("3")
                await pilot.pause(0.2)
                await pilot.press("down")
                await pilot.pause(0.3)
                page = app.query_one("#page-launchers")
                assert page.selected_row() is not None
                title = page.selected_row().title
                for _ in range(50):
                    if type(app.screen).__name__ == "Dialog":
                        break
                    # A keypress before the page has focus is lost under load;
                    # delete only opens the confirm dialog, so a retry is safe.
                    await pilot.press("delete")
                    for _ in range(20):
                        if type(app.screen).__name__ == "Dialog":
                            break
                        await pilot.pause(0.01)
                screen = app.screen
                assert type(screen).__name__ == "Dialog"
                assert title in str(screen.query_one(".dialog-title").render())
                await pilot.press("enter")  # the safe answer
                await pilot.pause(0.2)
                assert any(row.title == title for row in page.rows)
        finally:
            _srv._SERVICE = None

    run(check())


# --------------------------------------------------------------------------
# Repair wave: file-state words, a row count and a list that never blanks
# --------------------------------------------------------------------------
def test_the_list_says_glyph_state_and_names_the_rows_it_shows(tmp_path: Path) -> None:
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row(f"m{index}", good, f"Model {index}") for index in range(8)]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            lines = page.list_panel.build_lines(60, 6)
            head = lines[0]
            text = "\n".join(lines)
            assert head.strip().startswith("LAUNCHERS"), head
            assert "8 of 8 files ok" in head, head
            assert "rows 1-4 of 8" in head, head
            # A state is one glyph and one word: never the old "file ok".
            assert "+ ready" in text, lines
            assert "file ok" not in text, lines
            assert "STATE" in lines[1], lines

    run(check())


def test_the_count_names_a_missing_model_file(tmp_path: Path) -> None:
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [
        _row("present", good, "Present"),
        _row("gone", str(tmp_path / "gone.gguf"), "Gone"),
    ]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            lines = page.list_panel.build_lines(80, 12)
            assert "1 of 2 files ok" in lines[0], lines[0]
            assert "no file" in "\n".join(lines), lines

    run(check())


def test_a_running_row_is_marked_in_the_list(tmp_path: Path) -> None:
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row("m0", good, "Model 0"), _row("m1", good, "Model 1")]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    svc.log_path().write_text(READ + "\n", encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.selected_index = 1
            page.reload()
            await pilot.pause()
            lines = page.list_panel.build_lines(80, 12)
            running = [line for line in lines if "Model 0" in line]
            assert running, lines
            assert "running" in running[0], running
            assert running[0].lstrip().startswith("*"), running

    run(check())


def test_launchers_draw_the_list_and_the_summary_at_tab_level(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    from hyperlab.app import HyperLab
    from hyperlab.services import server as server_module

    old = getattr(server_module, "_SERVICE", None)
    server_module._SERVICE = svc
    app = HyperLab(lab_paths=lab, splash=False, onboarding=False)

    async def check() -> None:
        try:
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.press("3")
                await pilot.pause(0.4)
                # A digit opens a tab and engages it (design.md 2.3), so the
                # page level is the documented state here; the tab row is
                # reached with Esc, not by pressing the digit.
                assert app.focus_level == "page"
                text = "\n".join(
                    strip.text.rstrip() for strip in app.screen._compositor.render_strips()
                )
                assert "LAUNCHERS" in text, text
                assert "Model 0" in text, text
                assert "ctx" in text, text
                assert "SERVER" not in text, text
        finally:
            server_module._SERVICE = old

    run(check())


def test_a_list_that_cannot_be_read_says_so_instead_of_blanking(tmp_path: Path) -> None:
    from types import SimpleNamespace

    class BrokenService:
        lab = SimpleNamespace(logs_dir=tmp_path, engine_file=None)

        def models(self):
            raise RuntimeError("the launcher file is unreadable")

        def feed_lines(self, *args, **kwargs):
            return []

        def snapshot(self):
            return SimpleNamespace(
                alive=False,
                state="stopped",
                detail="",
                pid=None,
                port=0,
                model="",
                run_file=None,
                started_at=None,
                health=None,
                phase="",
            )

    page = LaunchersPage(
        BrokenService(), sampler=fake_sampler(), id="page-launchers", classes="page"
    )

    async def check() -> None:
        async with mount(page) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert page.rows == []
            state = page.query_one("#launcher-empty-state", EmptyState)
            text = str(state.render())
            assert "could not be read" in text, text
            assert "unreadable" in text, text

    run(check())

# --------------------------------------------------------------------------
# Design contract 2026-12-03: honest footer, short reason, real layout
# --------------------------------------------------------------------------
def test_a_blocked_row_keeps_its_reason_under_the_rows_and_never_clips_it(
    tmp_path: Path,
) -> None:
    lab = make_lab(
        tmp_path, [_row("gone", str(tmp_path / "gone.gguf"), "Gone model")]
    )
    svc, _events, _calls = service(lab)

    async def check(size: tuple[int, int]) -> None:
        page = page_for(svc)
        async with mount(page, size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.list_panel.geometry()
            lines = page.list_panel.build_lines(width, body)
            assert lines[2].lstrip().startswith("\u258c"), lines[:4]
            # Directly under the single blocked row, not pinned to the bottom.
            assert lines[3].startswith("reason"), lines[:6]
            reason = " ".join(line.strip() for line in lines[3:] if line.strip())
            assert "press enter to open the editor" in reason, reason
            assert "the file is not there" in reason, reason
            assert "\u2026" not in "\n".join(lines), lines

    run(check((80, 24)))
    run(check((100, 30)))
    run(check((120, 36)))
    run(check((160, 48)))


def test_a_blocked_selection_does_not_promise_that_enter_will_run(
    tmp_path: Path,
) -> None:
    from hyperlab import keymap

    ready = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    lab = make_lab(
        tmp_path,
        [
            _row("gone", str(tmp_path / "gone.gguf"), "Gone model"),
            _row("ready", ready, "Ready model"),
        ],
    )
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            page.selected_index = 0
            assert page.has_items() is False
            blocked = keymap.hint_pairs("launchers", 120, has_items=page.has_items())
            text = "   ".join(f"{key} {what}" for key, what in blocked)
            assert "enter run" not in text, text
            assert "e edit" in text, text

            page.selected_index = 1
            assert page.has_items() is True
            ready_hint = keymap.hint_pairs(
                "launchers", 120, has_items=page.has_items()
            )
            assert ("enter", "run") in ready_hint, ready_hint

    run(check())


def test_the_launcher_grid_keeps_two_panels_at_160_columns(tmp_path: Path) -> None:
    """The shared breakpoint grid once gave the two panels a third column."""
    lab, svc = _five(tmp_path)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (160, 48)) as pilot:
            await pilot.pause(0.3)
            from hyperlab.components import PanelGrid

            grid = page.query_one(".launcher-grid")
            # V-RSP-02: the one layout component owns the panels-per-row count.
            assert isinstance(grid, PanelGrid)
            assert grid.styles.grid_size_columns == 2
            assert page.list_panel.region.width > 70, page.list_panel.region
            assert page.live_panel.region.width > 50, page.live_panel.region
            assert page.list_panel.region.right <= page.live_panel.region.x
            assert page.live_panel.region.right <= 160

    run(check())


def test_arrow_movement_keeps_the_list_count_and_the_run_facts(tmp_path: Path) -> None:
    lab, svc = _five(tmp_path)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            page.reload()
            await pilot.pause()
            note_before = str(page.query_one("#launchers-note", Static).render())
            assert "5 of 5 files ok" in note_before, note_before
            await pilot.press("down")
            await pilot.pause()
            assert page.selected_index == 1
            note_after = str(page.query_one("#launchers-note", Static).render())
            assert "5 of 5 files ok" in note_after, note_after
            assert "ctx 128k" in page.selection_hint()

    run(check())


def test_the_live_panel_wraps_its_notes_and_names_the_rate_once(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    (lab.logs_dir / "qwen-test.log").write_text(DONE + "\n", encoding="utf-8")
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (100, 30)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.live_panel.geometry()
            lines = page.live_panel.build_lines(width, body)
            text = "\n".join(lines)
            assert "\u2026" not in text, text
            assert "no profile line yet" in text, text
            assert "tok/s 81.3" in text, text
            assert "81.3 tok/s" not in text, text
            assert all(len(line) <= width for line in lines), lines

    run(check())

def test_the_launcher_page_has_no_nested_scroll_at_80x24(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert page.max_scroll_y == 0
            for child in page.walk_children():
                if not (child.visible and child.is_on_screen):
                    continue
                assert int(child.max_scroll_y or 0) == 0, (
                    type(child).__name__,
                    child.max_scroll_y,
                )

    run(check())

def test_a_failed_row_keeps_the_failed_word_and_its_reason(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    svc._process.code = 1  # noqa: SLF001 - the fake server exits
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (120, 36)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.list_panel.geometry()
            lines = page.list_panel.build_lines(width, body)
            row = next(line for line in lines if "qwen-test" in line.lower())
            assert "failed" in row, lines
            reason = " ".join(line.strip() for line in lines[3:] if line.strip())
            assert reason.startswith("reason"), lines
            assert "exited" in reason, reason

    run(check())


# --------------------------------------------------------------------------
# Design contract 2026-12-04: title identity, glyph state, compact detail
# --------------------------------------------------------------------------
def test_every_state_paints_one_glyph_and_one_word(tmp_path: Path) -> None:
    from hyperlab.pages.launchers.rows import state_marks

    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    lab = make_lab(
        tmp_path,
        [
            _row("qwen-test", good, "Qwen test"),
            _row("gone", str(tmp_path / "gone.gguf"), "Gone"),
        ],
    )
    (lab.run_dir / "qwen-test.json").write_text("{}", encoding="utf-8")
    svc, _events, _calls = service(lab)
    rows = {row.id: row for row in build_rows(svc)}

    assert state_marks(rows["gone"]) == ("-", "no file", "warn")
    # The last run stopped: a word, not the old "file ok".
    assert state_marks(rows["qwen-test"]) == ("o", "stopped", "muted")

    assert svc.start().ok
    rows = {row.id: row for row in build_rows(svc)}
    assert state_marks(rows["qwen-test"])[:2] == ("*", "running")


def test_a_long_title_ends_at_a_word_boundary(tmp_path: Path) -> None:
    from hyperlab.pages.launchers.panels.launcher_list.panel import _fit_end

    fitted = _fit_end("Qwen3.8-KAT-AgentWorld-35B-A3B-Coder-Q4_K_M", 16)
    assert len(fitted) <= 16
    assert fitted.endswith("\u2026")
    # The cut lands on a separator, not inside a token.
    assert fitted == "Qwen3.8-KAT\u2026", fitted


def test_the_list_adds_a_context_column_only_when_it_is_wide(
    tmp_path: Path,
) -> None:
    """The row stays name and state at compact; wide screens can scan ctx too."""
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    lab = make_lab(tmp_path, [_row("m0", good, "Model 0")])
    svc, _events, _calls = service(lab)
    page = page_for(svc)
    page.list_panel.set_rows(build_rows(svc), 0, "1 of 1 files ok")

    narrow = page.list_panel.build_lines(60, 8)
    wide = page.list_panel.build_lines(90, 8)
    assert "CTX" not in narrow[1], narrow
    assert "CTX" in wide[1], wide
    assert any("128k" in line for line in wide), wide
    assert all(len(line) <= 90 for line in wide), wide


def test_a_running_model_with_a_dead_sensor_says_so_and_never_waits(
    tmp_path: Path,
) -> None:
    """No nvidia-smi and no counter: one honest line, not an empty panel."""
    lab = make_lab(tmp_path)
    svc, _events, _calls = service(lab)
    assert svc.start().ok
    page = page_for(svc)
    rows = build_rows(svc)
    page.feed.observe([], sample=False)
    page.live_panel.set_state(
        page.feed.reading,
        svc.snapshot(),
        (),
        page.sampler.snapshot,
        model=rows[0].model,
        row=rows[0],
    )
    page.live_panel.compact = False
    width, body = page.live_panel.geometry()
    text = "\n".join(page.live_panel.build_lines(width, body))
    assert "no sensor reading from this PC" in text, text


def test_at_80x24_the_list_keeps_every_row_and_the_detail_is_one_line(
    tmp_path: Path,
) -> None:
    good = str(tmp_path / "model.gguf")
    write_gguf(tmp_path / "model.gguf", "qwen35moe")
    rows = [_row(f"m{index}", good, f"Model {index}") for index in range(10)]
    lab = make_lab(tmp_path, rows)
    svc, _events, _calls = service(lab)
    page = page_for(svc)

    async def check() -> None:
        async with mount(page, (80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            width, body = page.list_panel.geometry()
            text = "\n".join(page.list_panel.build_lines(width, body))
            for index in range(10):
                assert f"Model {index}" in text, text
            live_width, live_body = page.live_panel.geometry()
            shown = [
                line
                for line in page.live_panel.build_lines(live_width, live_body)
                if line.strip()
            ]
            assert len(shown) == 1, shown
            assert "Model 0" in shown[0], shown

    run(check())

