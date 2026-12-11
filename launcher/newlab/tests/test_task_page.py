"""X05/X06: task stages, live lines, X cancel, R restart, Esc, load and unload."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from rich.cells import cell_len
from textual.app import App, ComposeResult

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.task.load import (  # noqa: E402
    LOAD_TICK_SECONDS,
    LoadScreen,
    UnloadScreen,
    engine_percent,
    load_state,
    progress_bar,
    unload_state,
)
from hyperlab.pages.task.intro import ANIM_SECONDS, DATA_SECONDS, log_text  # noqa: E402
from hyperlab.pages.task.load_stages import (  # noqa: E402
    LOAD_STEPS,
    UNLOAD_STEPS,
    load_tracker,
    unload_tracker,
)
from hyperlab.pages.task.model import TaskModel  # noqa: E402
from hyperlab.pages.task.page import TaskPage  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


class Host(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    .page-head { height: 1; }
    .rows-one { height: auto; }
    """
    BINDINGS: list = []

    def __init__(self, widget) -> None:
        super().__init__()
        self.widget = widget
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.widget


def render_lines(app) -> list[str]:  # noqa: ANN001
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def check_geometry(app, columns: int, rows: int) -> None:  # noqa: ANN001
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.x >= 0 and region.y >= 0, widget
        assert region.right <= columns, widget
        assert region.bottom <= rows, widget
    for line in render_lines(app):
        assert len(line) <= columns, line


def running_model() -> TaskModel:
    model = TaskModel.for_stages("Making a private Python for the lab", ("venv", "pip", "imports"))
    model.add_line("[stage] private Python for the lab")
    model.add_line("Collecting textual")
    return model


def test_the_model_marks_running_done_and_failed() -> None:
    model = running_model()
    assert model.stage_text().startswith("> venv")
    model.advance()
    assert model.stages[0].state == "done"
    assert model.stages[1].state == "running"
    model.fail("the packages did not install", "ERROR: no network")
    assert model.status_word == "failed"
    assert model.last_line() == "ERROR: no network"
    assert model.stages[1].state == "failed"


def test_restart_last_stage_and_cancel() -> None:
    model = running_model()
    model.finish(False, "failed")
    assert model.restart_last_stage()
    assert model.stages[-1].state == "running"
    assert model.state == "running"
    model.cancel()
    assert model.cancelled and model.status_word == "cancelled"


def test_page_cancel_asks_first_then_cancels() -> None:
    model = running_model()
    page = TaskPage(model, id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("c")
            await pilot.pause()
            assert page.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert model.cancelled is False
            await pilot.press("c")
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
            assert model.cancelled is True
            assert page.status.endswith("CANCELLED")

    asyncio.run(check())


def test_R_restarts_last_stage_and_escape_leaves() -> None:
    model = running_model()
    page = TaskPage(model, id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("R")
            await pilot.pause()
            assert model.stages[-1].state == "running"
            assert model.state == "running"
            # Esc never stops the job; it asks before leaving a running task.
            await pilot.press("escape")
            await pilot.pause()
            assert page.left is False
            assert page.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            assert page.left is True

    asyncio.run(check())


def test_R_restarts_only_a_failed_or_running_stage() -> None:
    """V-SRV-29: a finished task is not restarted by accident."""
    finished = running_model()
    finished.finish(True)
    page = TaskPage(finished, id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            page.focus()
            await pilot.press("R")
            await pilot.pause()
            assert finished.done is True
            assert "finished" in page.last_message

            failed = running_model()
            failed.fail("the stage failed")
            page.set_model(failed)
            await pilot.pause()
            await pilot.press("R")
            await pilot.pause()
            assert failed.done is False
            assert failed.stages[-1].state == "running"

    asyncio.run(check())


def test_the_animation_timer_runs_only_while_a_running_stage_is_visible() -> None:
    """V-SRV-11: no 12 fps repaint on an idle or finished page."""
    page = TaskPage(running_model(), id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            assert page._anim_timer is None  # noqa: SLF001 - no load panel
            model = TaskModel.for_server("Starting Qwen", {"title": "Qwen"})
            page.set_model(model)
            await pilot.pause()
            assert page._anim_timer is not None  # noqa: SLF001
            model.finish(True)
            page.reload()
            await pilot.pause()
            assert page._anim_timer is None  # noqa: SLF001 - nothing animates

    asyncio.run(check())


def test_a_tab_digit_leaves_the_task_view_when_the_shell_can_move() -> None:
    """V-SRV-29: the load view's navigation rule applies here too."""
    class TabHost(Host):
        def __init__(self, widget) -> None:
            super().__init__(widget)
            self.tabs: list[int] = []

        def action_show_index(self, number: int) -> None:
            self.tabs.append(int(number))

    page = TaskPage(running_model(), id="page-task", classes="page")

    async def check() -> None:
        async with TabHost(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            page.focus()
            await pilot.press("3")
            await pilot.pause()
            assert page.app.tabs == [3]

    asyncio.run(check())


def test_task_page_renders_at_both_sizes() -> None:
    async def check(size: tuple[int, int]) -> None:
        page = TaskPage(running_model(), id="page-task", classes="page")
        async with Host(page).run_test(size=size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            check_geometry(pilot.app, *size)
            text = "\n".join(render_lines(pilot.app))
            assert "venv" in text and "Stages" in text

    asyncio.run(check((120, 36)))
    asyncio.run(check((80, 24)))


def test_the_task_line_labels_the_elapsed_number() -> None:
    """A bare "0.2 s" under the title is a number with no label."""
    page = TaskPage(running_model(), id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            note = str(page.query_one("#task-note").render())
            assert "elapsed" in note, note

    asyncio.run(check())


def test_engine_percentage_comes_only_from_the_engine_line() -> None:
    assert engine_percent(["load: 42% (warm)"]) == (42, "warm")
    assert engine_percent(["load: 7% (weights)"]) == (7, "weights")
    assert engine_percent(["reading the weights", "still working"]) is None
    model = running_model()
    state = load_state(model, {"title": "Qwen", "family": "Qwen3.6", "context": 131072})
    assert state.percent is None
    assert state.progress == "", "a lab stage name is never invented as a stage"
    assert state.phase == "loading"
    # No line proved a stage, so the log is empty; the view says it is waiting.
    assert state.stages == ()
    stated = load_state(model, lines=["load: 55% (weights)"])
    assert stated.percent == 55 and "55%" in stated.progress
    assert stated.progress.startswith("[") and "###" in stated.progress
    assert "weights" in stated.detail
    assert [mark.key for mark in stated.stages] == ["weights"]


def test_load_screen_renders_its_own_percentage() -> None:
    model = TaskModel.for_server("Starting Qwen", {"title": "Qwen", "family": "Qwen3.6", "context": 131072})
    model.add_line("load: 61% (weights)")
    screen = LoadScreen(model, id="page-load", classes="page")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            screen.reload()
            await pilot.pause()
            check_geometry(pilot.app, 80, 24)
            assert "61%" in "\n".join(render_lines(pilot.app))

    asyncio.run(check())


def test_unload_holds_until_the_port_is_free() -> None:
    free = {"value": False}
    screen = UnloadScreen(
        "Qwen", port=8099, probe=lambda port: not free["value"], clock=lambda: 1.0
    )
    assert screen.state.word == "unloading"
    assert screen.state.free is False
    # A direct read is cached: it never probes, even when the port changed.
    free["value"] = True
    assert screen.state.word == "unloading"
    # The worker that probed is the one that marks it free.
    screen.mark_free()
    assert screen.state.word == "unloaded"
    assert unload_state("Qwen", 8099, False, 1.2).detail.endswith("8099 to be free")
    assert unload_state("Qwen", 8099, True, 1.2).word == "unloaded"


def test_the_load_view_reads_the_service_start_policy() -> None:
    """One give-up policy lives in the service; the view asks it, not 180."""
    from types import SimpleNamespace

    class PolicyServer:
        def start_policy(self):
            return SimpleNamespace(ready_timeout_s=12.0)

    screen = LoadScreen.for_launch(PolicyServer(), {"title": "Qwen"}, "Qwen")
    assert screen._give_up_seconds() == 12.0


def test_unload_screen_renders_the_unloading_state() -> None:
    screen = UnloadScreen("Qwen", port=8099, probe=lambda port: True, id="page-unload", classes="page")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            screen.reload()
            await pilot.pause()
            check_geometry(pilot.app, 80, 24)
            text = "\n".join(render_lines(pilot.app))
            assert "Unloading" in text and "Qwen" in text
            assert "8099" in text and "waiting for port" in text

    asyncio.run(check())


# --------------------------------------------------------------------------
# Repair round 1: the load view reaches an end by itself
# --------------------------------------------------------------------------
def _web(state: dict, calls: list | None = None, port: int = 8099):
    """A tiny stand-in for the server service the load view reads."""
    from types import SimpleNamespace

    def stop():
        if calls is not None:
            calls.append("stop")
        from hyperlab.actions import ActionResult

        return ActionResult(True, "stopped the server (pid 4242)")

    return SimpleNamespace(
        feed_lines=lambda limit=200: list(state.get("lines", [])),
        snapshot=lambda: SimpleNamespace(
            state=state.get("state", "starting"),
            detail=state.get("detail", ""),
            port=port,
        ),
        check_health=lambda: SimpleNamespace(
            state=state.get("state", "starting"), detail=state.get("detail", "")
        ),
        stop=stop,
    )


def test_the_load_view_follows_the_feed_and_closes_when_ready() -> None:
    state = {"state": "starting", "lines": ["load: 20% (weights)"]}
    screen = LoadScreen.for_launch(_web(state), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.7)
            assert screen.state.percent == 20
            state["lines"] = ["load: 20% (weights)", "load: 55% (weights)"]
            await pilot.pause(0.7)
            assert screen.state.percent == 55
            state["state"] = "ready"
            await pilot.pause(1.3)
            assert screen.closed is True
            assert screen.last_message == "Qwen is ready on port 8099"
            assert screen.state.word == "ready"

    asyncio.run(check())


def test_the_load_view_closes_with_one_sentence_when_the_start_fails() -> None:
    state = {"state": "starting", "lines": ["load: 8% (weights)"]}
    screen = LoadScreen.for_launch(_web(state), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            state["state"] = "failed"
            state["detail"] = "the engine exited (code 1)"
            await pilot.pause(0.8)
            assert screen.closed is True
            assert screen.last_message == (
                "the start failed: the engine exited (code 1)"
            )

    asyncio.run(check())


def test_a_tab_digit_closes_the_load_view_and_opens_that_tab() -> None:
    from textual.widgets import Static

    from hyperlab.components import Dialog  # noqa: F401 - imported for parity
    from hyperlab.pages.onboarding.host import PageScreen

    class TabHost(Host):
        def __init__(self, widget) -> None:
            super().__init__(widget)
            self.tabs: list[int] = []
            self.sentences: list[str] = []

        def action_show_index(self, number: int) -> None:
            self.tabs.append(int(number))

        def show_toast(self, message: object, *, error: bool = False) -> str:
            self.sentences.append(str(message))
            return str(message)

        def _focus_page(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            return None

    state = {"state": "starting", "lines": []}
    screen = LoadScreen.for_launch(_web(state), {"title": "Qwen"}, "Qwen")
    app = TabHost(Static(""))

    async def check() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            pushed = PageScreen(screen, screen_key="load")
            app.push_screen(pushed)
            await pilot.pause(0.3)
            assert app.screen is pushed
            await pilot.press("3")
            await pilot.pause(0.2)
            assert app.tabs == [3]
            assert app.screen is not pushed

    asyncio.run(check())


def test_cancel_on_the_load_view_stops_the_server() -> None:
    calls: list = []
    state = {"state": "starting", "lines": ["load: 3% (weights)"]}
    screen = LoadScreen.for_launch(_web(state, calls), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            screen.action_cancel()
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause(0.2)
            assert calls == ["stop"]
            assert screen.closed is True
            assert "stopped the server" in screen.last_message
            assert screen.model.cancelled is True

    asyncio.run(check())


def test_backspace_leaves_the_task_and_a_digit_is_refused_out_loud() -> None:
    model = running_model()
    page = TaskPage(model, id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            page.focus()
            await pilot.press("3")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ != "Dialog"
            assert "tab bar returns" in page.last_message
            await pilot.press("backspace")
            await pilot.pause()
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert page.left is False

    asyncio.run(check())

def test_the_load_view_shows_a_real_elapsed_time() -> None:
    """One monotonic start; never a wall-clock number dressed as a duration."""
    screen = LoadScreen.for_launch(_web({"state": "starting"}), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.7)
            elapsed = screen.state.elapsed
            assert elapsed.count(":") == 1, elapsed
            minutes, seconds = elapsed.split(":")
            assert minutes == "0" and 0 <= int(seconds) < 60, elapsed
            # Elapsed lives once, on the hero line beside the indicator.
            hero = str(screen.query_one("#load-hero").render())
            assert elapsed in hero
            assert len(screen.query("#load-elapsed")) == 0
            assert len(screen.query("#load-note")) == 0

    asyncio.run(check())


def test_the_task_page_paints_one_state_and_no_chip() -> None:
    page = TaskPage(running_model(), id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            assert len(page.query("#task-chip")) == 0
            note = str(page.query_one("#task-note").render())
            assert note.startswith("working")
            assert "elapsed" in note
            # The single overall word is not repeated elsewhere as a pill.
            assert "WORKING" not in "\n".join(render_lines(pilot.app))

    asyncio.run(check())


def test_stage_rows_carry_a_glyph_for_each_state() -> None:
    model = running_model()
    page = TaskPage(model, id="page-task", classes="page")

    async def check() -> None:
        async with Host(page).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            body = str(page.query_one("#task-stages").render())
            assert "> venv" in body
            model.advance()
            page.reload()
            await pilot.pause()
            body = str(page.query_one("#task-stages").render())
            assert "+ venv" in body and "> pip" in body

    asyncio.run(check())


# --------------------------------------------------------------------------
# Repair wave: the load view keeps a footer, ignores Enter, obeys 80x24
# and says when the engine has gone quiet
# --------------------------------------------------------------------------
def test_the_load_view_names_its_working_keys_and_has_no_enter_binding() -> None:
    state = {"state": "loading", "lines": ["load: 5% (weights)"]}
    screen = LoadScreen.for_launch(_web(state), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            footer = str(screen.query_one("#load-footer").render())
            assert "esc" in footer and "leave" in footer
            assert "cancel" in footer and "1-9" in footer
            keys = {binding.key for binding in LoadScreen.BINDINGS}
            assert "enter" not in keys, keys

    asyncio.run(check())


def test_a_second_enter_never_closes_the_load_view() -> None:
    from textual.widgets import Static

    from hyperlab.pages.onboarding.host import PageScreen

    state = {"state": "loading", "lines": ["load: 5% (weights)"]}
    screen = LoadScreen.for_launch(_web(state), {"title": "Qwen"}, "Qwen")

    async def check() -> None:
        async with Host(Static("")).run_test(size=(80, 24)) as pilot:
            pushed = PageScreen(screen, screen_key="load")
            pilot.app.push_screen(pushed)
            await pilot.pause(0.2)
            await pilot.press("enter")
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert pilot.app.screen is pushed, "Enter must not leave the load"

    asyncio.run(check())


def test_the_load_view_obeys_the_minimum_size_and_never_hard_cuts_a_name() -> None:
    from textual.widgets import Static

    title = "Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_M" * 3
    screen = LoadScreen.for_launch(_web({"state": "loading"}), {"title": title}, title)

    async def check() -> None:
        async with Host(screen).run_test(size=(60, 20)) as pilot:
            await pilot.pause(0.2)
            screen.reload()
            await pilot.pause()
            notice = screen.query_one("#load-too-small", Static)
            assert notice.display
            assert "80x24" in str(notice.render())
            assert not screen.load_panel.display
            assert not screen.query_one("#load-footer").display

    asyncio.run(check())

    panel_screen = LoadScreen.for_launch(
        _web({"state": "loading"}), {"title": title}, title
    )

    async def narrow() -> None:
        async with Host(panel_screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            panel_screen.reload()
            await pilot.pause()
            hero = str(panel_screen.query_one("#load-hero").render())
            assert "\u2026" in hero, hero
            assert cell_len(max(render_lines(pilot.app), key=cell_len)) <= 80

    asyncio.run(narrow())


def test_a_quiet_engine_shows_the_line_age_and_a_stall_word() -> None:
    now = {"t": 100.0}
    state = {"state": "loading", "lines": ["hyper: reading layer 12 of 48"]}
    screen = LoadScreen.for_launch(
        _web(state), {"title": "Qwen"}, "Qwen", clock=lambda: now["t"]
    )

    async def check() -> None:
        async with Host(screen).run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            screen.reload()
            assert screen.state.line_age_text == "last engine line 0 s ago"
            assert not screen.state.stalled
            now["t"] = 113.0
            screen.reload()
            assert screen.state.line_age_text == "last engine line 13 s ago"
            assert screen.state.stalled
            body = str(screen.query_one("#load-log").render())
            assert "last engine line 13 s ago" in body
            # One word per state: no invented stage name with no engine line.
            assert screen.state.phase == "loading"
            assert screen.state.progress == ""
            assert screen.state.stages == ()

    asyncio.run(check())


# --------------------------------------------------------------------------
# Owner order 6: each wait is an intro screen with its own stage log
# --------------------------------------------------------------------------
def test_the_load_stage_log_names_only_evidence_the_engine_printed() -> None:
    tracker = load_tracker()
    assert tracker.marks() == ()
    assert tracker.observe("the model file is open", 1.0) is None
    assert tracker.observe("load: 40% (weights)", 2.0) == "weights"
    assert tracker.observe("warming the experts in RAM", 9.0) == "experts"
    assert tracker.observe("server: serve/server.py --port 8080", 12.0) == "port"
    marks = tracker.marks()
    assert [mark.key for mark in marks] == ["weights", "experts", "port"]
    labels = {mark.key: mark.label for mark in marks}
    assert labels["weights"] == "mapping the weights"
    assert labels["experts"] == "loading the experts"
    assert labels["port"] == "binding the port"
    # The newest evidence is the current row; an older one is done.
    assert marks[-1].current and not marks[0].current
    assert marks[0].time_text() == "0:02"
    # Steps are listed in the plan's order, not the arrival order.
    assert tuple(key for key, _label in LOAD_STEPS)[:3] == (
        "config",
        "weights",
        "experts",
    )


def test_the_unload_stage_log_is_marked_by_the_state_and_the_closed_port() -> None:
    tracker = unload_tracker()
    assert tracker.marks() == ()
    tracker.mark("engine", 0.0)
    marks = tracker.marks()
    assert [mark.key for mark in marks] == ["engine"]
    assert marks[0].label == "stopping the engine"
    tracker.observe("releasing the KV cache", 4.0)
    tracker.mark("port", 6.0)
    marks = tracker.marks()
    assert [mark.key for mark in marks] == ["kv", "engine", "port"]
    assert marks[-1].label == "port closed"
    assert marks[0].label == "releasing the cache"
    assert tuple(key for key, _label in UNLOAD_STEPS) == (
        "drain",
        "kv",
        "vram",
        "engine",
        "port",
    )


def test_the_intro_animation_runs_faster_than_the_data_refresh() -> None:
    # The indicator alone repaints at 12 fps; the service is read at 0.3 s.
    assert 0.05 <= ANIM_SECONDS <= 0.12
    assert DATA_SECONDS >= 0.25
    assert LOAD_TICK_SECONDS == DATA_SECONDS
    # The frame is a pure function of the tick: two ticks differ, no clock.
    from hyperlab.pages.task.intro import march

    assert march(0, 20) != march(1, 20)
    assert march(0, 20) == march(0, 20)
    assert "%" not in march(3, 20)


def test_the_pixel_log_pads_to_a_fixed_row_count_at_every_height() -> None:
    tracker = load_tracker()
    tracker.observe("load: 40% (weights)", 2.0)
    marks = tracker.marks()

    def role(name: str) -> str:
        return palette.colour(palette.DEFAULT_THEME, name)

    for height, rows in ((24, 3), (36, 5), (50, 7)):
        text = log_text(80, rows, marks, role=role)
        # The block is exactly this many rows: the hero above never jumps.
        assert text.plain.count("\n") == rows - 1
        assert "mapping the weights" in text.plain


def test_the_load_intro_paints_a_moving_indicator_and_the_elapsed_time() -> None:
    state = {"state": "loading", "lines": ["load: 31% (weights)"]}
    screen = LoadScreen.for_launch(_web(state), {"title": "Qwen"}, "Qwen")
    screen.frame = 0
    first = screen.state
    screen.frame = 5
    second = screen.state
    assert first.progress == second.progress  # the engine number never moves
    assert first.busy != second.busy or first.percent is not None

    async def check() -> None:
        async with Host(screen).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            hero = str(screen.query_one("#load-hero").render())
            assert "Loading" in hero and "Qwen" in hero
            assert "31%" in hero
            assert "0:" in hero, "the elapsed time is on the hero line"
            log = str(screen.query_one("#load-log").render())
            assert "mapping the weights" in log

    asyncio.run(check())


def test_the_unload_intro_shows_the_port_and_its_own_keys() -> None:
    screen = UnloadScreen("Qwen", port=8099, probe=lambda port: True)

    async def check() -> None:
        async with Host(screen).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            screen.reload()
            await pilot.pause()
            text = "\n".join(render_lines(pilot.app))
            assert "Unloading" in text and "8099" in text
            footer = str(screen.query_one("#unload-footer").render())
            assert "esc" in footer and "1-9" in footer
            assert len(screen.query("#unload-hero")) == 1

    asyncio.run(check())
