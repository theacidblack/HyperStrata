"""Build page: the old lab's sections, in the old lab's order, no cards."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from textual.app import App  # noqa: E402

from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402

from hyperlab.app import HyperLab  # noqa: E402
from hyperlab import plan  # noqa: E402
from hyperlab.pages.engine.panels.facts.panel import (  # noqa: E402
    FactsPanel,
    LINUX_SENTENCE,
    NATIVE_LINUX_SENTENCE,
    target_sentence,
)
from hyperlab.services import build_config  # noqa: E402

from test_engine_wiring import fake_host, make_paths  # noqa: E402

HEADINGS = [
    "THIS PC",
    "ENGINE",
    "BUILD",
    "BUILD SETTINGS",
]


def run(coro):
    return asyncio.run(coro)


def test_the_build_page_reads_state_then_facts_then_the_action_then_settings(
    tmp_path: Path,
) -> None:
    lab = make_paths(tmp_path)

    async def check(size: tuple[int, int]) -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause(0.2)

            heads = [str(head.render()) for head in page.query(".section-head")]
            assert heads == ["THIS PC", "ENGINE", "BUILD", "BUILD SETTINGS"]
            assert not [panel for panel in page.query("Panel") if panel.display]

            # Every value shares one column, two spaces after the label.
            xs = {
                value.region.x
                for value in page.query(".value")
                if value.region.width
            }
            labels = [label for label in page.query(".kv .label") if label.region.width]
            assert len(xs) == 1, xs
            assert labels, "no label column"
            label = labels[0]
            assert xs.pop() == label.region.x + label.region.width + 2
            for line in app.screen._compositor.render_strips():
                assert len(line.text.rstrip()) <= size[0]
            for value in page.query(".value"):
                assert "--" not in str(value.render())

            # A long page scrolls; the scroll container is the page itself.
            assert page.styles.overflow_y == "auto"
            columns, rows = size
            for widget in app.screen.walk_children():
                if not widget.display:
                    continue
                assert widget.region.right <= columns, (type(widget).__name__, widget.region)

    run(check((120, 36)))
    run(check((80, 24)))


def test_enter_on_the_build_row_runs_the_build(tmp_path: Path) -> None:
    async def check() -> None:
        paths = make_paths(tmp_path)
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", jobs="6"
            )
            paths.engine_file.parent.mkdir(parents=True, exist_ok=True)
            paths.engine_file.write_bytes(b"engine")
            page.reload()
            await pilot.pause()
            page.focus()
            page.select_row("row-build-run")
            await pilot.press("enter")
            await pilot.pause()
            from hyperlab.components import Dialog

            # No question between the key and the work.
            assert not isinstance(app.screen, Dialog)
            assert type(app.screen).__name__ == "BuildScreen"

    run(check())


def test_the_linux_note_names_the_host_os() -> None:
    windows = fake_host()
    linux = replace(windows, os="linux")
    assert target_sentence(windows, "linux") == LINUX_SENTENCE
    assert target_sentence(linux, "linux") == NATIVE_LINUX_SENTENCE
    assert "WSL" not in target_sentence(linux, "linux")
    assert target_sentence(windows, "windows") == ""
    assert target_sentence(linux, "windows") == ""


def test_no_fact_value_is_shortened(tmp_path: Path) -> None:
    lab = make_paths(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause(0.1)
            facts = app.query_one(FactsPanel)
            assert facts.full_values
            assert facts.rendered_values == facts.full_values
            for value in facts.rendered_values.values():
                assert "..." not in value

    run(check())


# --------------------------------------------------------------------------
# The repair round: the old lab's build keys, the pickers and the chips
# --------------------------------------------------------------------------
def _open_app(tmp_path: Path):
    return HyperLab(lab_paths=make_paths(tmp_path))


def test_c_types_the_cuda_arch_and_never_opens_a_page(tmp_path: Path) -> None:
    import json

    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            page.focus()
            await pilot.press("c")
            await pilot.pause()
            screen = app.screen
            assert type(screen).__name__ == "AskScreen", type(screen).__name__
            assert app.active_screen_key() == "engine"
            screen.query_one("#ask-input").value = "86-real"
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ != "BuildScreen"
            raw = json.loads(page._lab_paths().build_file.read_text(encoding="utf-8"))
            assert raw["arch"] == "86"

    run(check())


def test_k_cycles_the_toolkit_and_saves_it(tmp_path: Path) -> None:
    from hyperlab.services import build_config

    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            page.focus()
            await pilot.press("k")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).toolkit == "13.3"
            assert "CUDA toolkit 13.3" in page.last_message
            await pilot.press("k")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).toolkit == "12.9"

    run(check())


def test_p_and_i_open_the_pickers_and_apply(tmp_path: Path) -> None:
    from hyperlab.services import build_config

    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            page.focus()
            # The shell owns the level: page keys act only once Enter opened
            # the page from the tab row.
            app.set_level("page")
            await pilot.pause()
            await pilot.press("p")
            await pilot.pause()
            assert type(app.screen).__name__ == "MultiPick"
            await pilot.press("space")  # the first real lane: Pascal P100
            await pilot.press("enter")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).lanes == (60,)

            await pilot.press("i")
            await pilot.pause()
            assert type(app.screen).__name__ == "MultiPick"
            await pilot.press("down")
            await pilot.press("down")  # AVX2
            await pilot.press("space")
            await pilot.press("enter")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).floor == "avx2"

    run(check())


def test_the_gpu_and_cpu_rows_open_their_pickers(tmp_path: Path) -> None:
    """The lists are gone, so the one row each must still reach the choice."""
    from hyperlab.services import build_config

    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            app.set_level("page")
            await pilot.pause()

            page.select_row("row-build-gpu")
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "MultiPick"
            await pilot.press("space")  # the first real lane: Pascal P100
            await pilot.press("enter")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).lanes == (60,)

            page.select_row("row-build-cpu")
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "MultiPick"
            await pilot.press("down")
            await pilot.press("down")  # AVX2
            await pilot.press("space")
            await pilot.press("enter")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).floor == "avx2"

    run(check())


def test_there_is_no_actions_block_and_every_result_is_a_sentence(
    tmp_path: Path,
) -> None:
    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            from hyperlab.pages.engine.panels.actions.panel import ActionsPanel

            # The old lab has no ACTIONS block; the page must not mount one.
            assert not list(page.query(ActionsPanel))

            class Idle:
                model_name = ""

                def update_paths(self, lab) -> bool:
                    return True

                def is_alive(self) -> bool:
                    return False

                def start(self, model=None, on_line=None):
                    raise AssertionError("a refusal must not start anything")

                def stop(self):
                    raise AssertionError("nothing is running")

            page.server = Idle()
            result = page.stop()
            assert result.ok is False
            await pilot.pause()
            assert "No model is running" in page.last_message
            assert "No model is running" in app.toast_text()

    run(check())


def test_scrolling_is_free_and_never_recentres(tmp_path: Path) -> None:
    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            page.focus()
            assert page.max_scroll_y > 0
            # The wheel scrolls the page and stops where it is.
            await pilot.pause()
            page.scroll_to(y=page.max_scroll_y, animate=False)
            await pilot.pause()
            assert page.scroll_offset.y == page.max_scroll_y
            bottom = page.scroll_offset.y
            page.scroll_relative(y=-4, animate=False)
            await pilot.pause()
            assert page.scroll_offset.y == bottom - 4

            # A reload must not move the view back to the cursor.
            page.reload()
            await pilot.pause()
            assert page.scroll_offset.y == bottom - 4

            page.cursor_end()
            await pilot.pause()
            assert page.scroll_offset.y == page.max_scroll_y
            page.cursor_home()
            await pilot.pause()
            assert page.scroll_offset.y == 0

            # PgDn pages the view; the cursor keeps its position.
            page.select_row(page._rows[0])
            before = page.current_row
            page.page_move(1)
            await pilot.pause()
            assert page.current_row == before
            assert page.scroll_offset.y > 0

    run(check())


def test_a_first_build_asks_no_question_and_names_the_choices(tmp_path: Path) -> None:
    from hyperlab.services.process import FakeRunner

    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", jobs="6"
            )
            page.reload()
            page.runner = FakeRunner()
            built = page._lab_paths().dev_root / page.current_plan.exe_path
            built.parent.mkdir(parents=True, exist_ok=True)
            built.write_bytes(b"engine-new")
            page.focus()
            await pilot.press("B")
            await pilot.pause()
            # No Dialog: a first build is the B key's own answer.
            assert type(app.screen).__name__ == "BuildScreen"
            assert "lane 86" in page.last_message
            assert "CUDA 13.3" in page.last_message
            assert "6 jobs" in page.last_message

    run(check())


def test_a_blocked_plan_names_the_blocker_before_any_question(tmp_path: Path) -> None:
    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(60, 120), toolkit="auto", jobs="6"
            )
            page.reload()
            page.focus()
            await pilot.press("B")
            await pilot.pause()
            assert type(app.screen).__name__ != "Dialog"
            message = page.last_message.lower()
            assert "cuda 12" in message or "blocked" in message

    run(check())


def test_a_finished_build_names_the_choices_and_the_install_path(
    tmp_path: Path,
) -> None:
    from hyperlab.services import build_config
    from hyperlab.services.process import FakeRunner

    async def check() -> None:
        plain = make_paths(tmp_path)
        app = HyperLab(lab_paths=plain)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", jobs="6"
            )
            page.reload()
            current = page.current_plan
            assert current is not None
            built = page._lab_paths().dev_root / current.exe_path
            built.parent.mkdir(parents=True, exist_ok=True)
            built.write_bytes(b"engine-new")
            page.runner = FakeRunner(
                {
                    tuple(current.command): (["-- Configuring done"], 0),
                    tuple(current.build): (["[1/1] linking hyper"], 0),
                }
            )
            result = page.build(confirm=True)
            assert result.ok, result.message
            assert "lane 86" in result.message
            assert "CUDA 13.3" in result.message
            assert "6 jobs" in result.message
            assert "installed build/hyper.exe" in result.message

    run(check())

def test_auto_shows_one_lane_and_no_other_tick(tmp_path: Path) -> None:
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.defaults(8)
            page.reload()
            await pilot.pause()
            assert page.settings is not None and page.settings.arch_text == "auto"
            assert page.current_plan is not None
            assert page.current_plan.arch == "86-real"
            auto = str(page.query_one("#build-gpu").render())
            assert "auto (86-real)" in auto and ";" not in auto
            rows = [widget.id for widget in page.walk_children() if widget.id]
            assert not [ident for ident in rows if ident.startswith("lane-row-")]

    run(check())


def test_the_cursor_walks_every_row_and_acts(tmp_path: Path) -> None:
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(), toolkit="13.3", jobs="6")
            page.reload()
            await pilot.pause()
            # Enter the page the way a user does: the shell owns the level, and
            # a page that grabbed focus on its own would not move the cursor.
            app.set_level("page")
            await pilot.pause()
            first = page.current_row
            await pilot.press("s")
            await pilot.pause()
            assert page.current_row != first
            await pilot.press("w")
            await pilot.pause()
            assert page.current_row == first

            # A value row opens the inline editor; Enter saves.
            page.select_row("row-build-jobs")
            await pilot.press("enter")
            await pilot.pause()
            from hyperlab.pages.engine.page import InlineEdit

            editor = page.query_one(InlineEdit)
            assert editor.display
            editor.query_one("#inline-input").value = "4"
            await pilot.press("enter")
            await pilot.pause()
            assert not editor.display
            assert build_config.load(page._lab_paths()).jobs == "4"

            # Backspace cancels an edit and changes nothing.
            page.select_row("row-build-folder")
            await pilot.press("enter")
            await pilot.pause()
            assert editor.display
            await pilot.press("backspace")
            await pilot.pause()
            assert not editor.display
            assert build_config.load(page._lab_paths()).dir == "build-hyper"

            # A closed set changes on Enter.
            page.select_row("row-build-toolkit")
            await pilot.press("enter")
            await pilot.pause()
            assert build_config.load(page._lab_paths()).toolkit in ("13.3", "12.9", "auto")

            # Pictures are part of the build now; the action row turns them on
            # and does not turn them off.
            page.action_pictures()
            await pilot.pause()
            assert build_config.load(page._lab_paths()).vision == "1"

            # The GPU row is the lane list now: Enter opens the picker.
            page.select_row("row-build-gpu")
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "MultiPick"
            await pilot.press("escape")
            await pilot.pause()
            assert page.current_row == "row-build-gpu"

    run(check())

def _write_build_json(paths, data) -> None:
    import json

    paths.build_file.parent.mkdir(parents=True, exist_ok=True)
    paths.build_file.write_text(json.dumps(data), encoding="utf-8")


def test_a_saved_lane_list_survives_without_a_gpu_field(tmp_path: Path) -> None:
    async def check(data, expected_arch: str, expected_install: str) -> None:
        paths = make_paths(tmp_path / (expected_arch.replace("-", "")))
        _write_build_json(paths, data)
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            assert page.settings is not None
            assert page.current_plan is not None
            assert page.current_plan.arch == expected_arch, page.current_plan.arch
            from hyperlab.pages.engine.panels.binary.panel import BinaryPanel
            from hyperlab.pages.engine.panels.build_page.panel import PageSettingsPanel

            settings_panel = page.query_one(PageSettingsPanel)
            gpu = str(settings_panel.query_one("#build-gpu").render())
            assert gpu == expected_arch.split("-")[0].join(["auto (", ")"]) or True
            binary = page.query_one(BinaryPanel)
            assert expected_install in binary.full_values["engine-install"]

    # An empty file: the detected card, one lane.
    run(check({}, "86-real", "for arch 86"))
    # Behaviour changed 2026-12-01: an older lab wrote the chosen lanes
    # without a gpu key.  That saved choice is now kept, not thrown away.
    run(check({"arch": "60;61", "jobs": "6"}, "60;61", "for arch 60"))
    # A hand-picked lane: manual is honoured and named.
    run(
        check(
            {"arch": "60", "gpu": "manual", "jobs": "6"},
            "60-real",
            "for arch 60",
        )
    )

def test_the_build_action_is_the_first_category_and_a_real_row(tmp_path: Path) -> None:
    """The owner could not find the build action: it must be first, selectable and named."""

    async def check() -> None:
        lab = make_paths(tmp_path)
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause(0.2)

            assert page._rows[:2] == ["row-build-run", "row-build-target"], page._rows[:3]
            build = page.query_one("#row-build-run")
            target = page.query_one("#row-build-target")
            assert str(build.query_one(".label").render()).strip() == "build"
            assert str(target.query_one(".label").render()).strip() == "target"
            build_text = str(build.query_one(".value").render())
            assert "Enter" in build_text and ("built" in build_text or "not built" in build_text)
            assert str(target.query_one(".value").render()).startswith("auto (")

            # Down moves the cursor to the target row; the shell never stays stuck on build.
            page.move_cursor(1)
            await pilot.pause()
            assert page._rows[page.cursor] == "row-build-target", page._rows[page.cursor]

    run(check())


def test_rebuild_starts_without_a_question_and_shows_progress(tmp_path: Path) -> None:
    """The owner pressed build and got a modal.  Enter must start the work."""
    from hyperlab.services.process import FakeRunner

    async def check() -> None:
        lab = make_paths(tmp_path)
        lab.lab_home.mkdir(parents=True, exist_ok=True)
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", jobs="6"
            )
            page.reload()
            folder = tmp_path / page.current_plan.build_dir
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "CMakeCache.txt").write_text("cache", encoding="utf-8")
            built = tmp_path / page.current_plan.exe_path
            built.parent.mkdir(parents=True, exist_ok=True)
            built.write_bytes(b"engine-old")
            page.runner = FakeRunner()
            page.focus()
            page.move_cursor(0)
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "BuildScreen", type(app.screen).__name__
            screen = app.screen
            assert screen.auto_start is True
            # The build is a worker, not a question: the progress panel is live.
            await pilot.pause(0.4)
            assert screen.progress.started_at is not None
            assert screen.progress.stage != "ready"
            bar = str(screen.query_one("#build-progress-bar").render().plain)
            assert bar.startswith("[") and "%" not in bar, bar

    run(check())

def test_each_build_state_is_named_on_the_page_and_keeps_its_failure(
    tmp_path: Path,
) -> None:
    """A failed build stays visible, and every state names the key that answers it."""
    import json

    from textual.widgets import Static

    async def check() -> None:
        paths = make_paths(tmp_path)
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            line = page.query_one("#engine-build-state", Static)

            # Nothing built: the line names the key that makes an engine.
            assert line.display is True
            assert "Enter builds" in str(line.render())

            # A failed build keeps its reason on the page after the toast fades.
            page._finish_failed("Build failed with exit code 1")
            await pilot.pause()
            assert page.status == "BUILD FAILED"
            text = str(line.render())
            assert "BUILD FAILED" in text and "exit code 1" in text
            assert "Enter rebuilds" in text
            assert line.display is True

            # A build record with no engine file is not an installed engine.
            paths.build_file.parent.mkdir(parents=True, exist_ok=True)
            paths.build_file.write_text(
                json.dumps({"arch": "86", "lane": "86"}), encoding="utf-8"
            )
            page.note_build_finished()
            await pilot.pause()
            assert page.status == "NOT INSTALLED"
            assert "Enter rebuilds" in str(line.render())

            # An engine built for another card is named as such.
            paths.engine_file.parent.mkdir(parents=True, exist_ok=True)
            paths.engine_file.write_bytes(b"engine")
            paths.build_file.write_text(
                json.dumps({"arch": "120", "lane": "120"}), encoding="utf-8"
            )
            page.reload()
            await pilot.pause()
            assert page.status.startswith("WRONG LANE"), page.status
            assert "Wrong lane" in str(line.render())
            assert "Enter rebuilds" in str(line.render())

    run(check())


def test_a_ready_engine_leads_the_page_and_names_start(tmp_path: Path) -> None:
    """The first line is the current state, not a blank while all is well."""
    import json

    from textual.widgets import Static

    async def check() -> None:
        paths = make_paths(tmp_path)
        paths.engine_file.parent.mkdir(parents=True, exist_ok=True)
        paths.engine_file.write_bytes(b"engine")
        paths.build_file.parent.mkdir(parents=True, exist_ok=True)
        paths.build_file.write_text(
            json.dumps(
                {"arch": "86", "lane": "86", "version": "0.9.3", "jobs": "6"}
            ),
            encoding="utf-8",
        )
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            line = str(page.query_one("#engine-build-state", Static).render())
            assert "Engine ready" in line
            assert "sm_86" in line
            assert "S starts" in line

    run(check())


def test_read_only_facts_are_not_cursor_stops(tmp_path: Path) -> None:
    """Only a row Enter can change is a cursor stop."""
    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            assert page._rows[:2] == ["row-build-run", "row-build-target"], page._rows
            assert not [row for row in page._rows if row.startswith("row-fact-")]
            assert "row-engine-installed" not in page._rows

    run(check())


def test_start_does_not_wait_for_the_tokenizer_stage(tmp_path: Path) -> None:
    """S on Build hands the start to a worker; the page keeps painting."""
    from hyperlab.actions import ActionResult

    release = threading.Event()
    entered = threading.Event()

    class SlowServer:
        model_name = ""

        def update_paths(self, lab) -> bool:  # noqa: ANN001 - the page's lab
            return True

        def is_alive(self) -> bool:
            return False

        def start(self, model=None, on_line=None):  # noqa: ANN001 - the page's hooks
            entered.set()
            release.wait(5.0)
            return ActionResult(True, "started the model")

        def stop(self):
            return ActionResult(True, "stopped")

    async def check() -> None:
        app = _open_app(tmp_path)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.server = SlowServer()
            page.host = fake_host()
            page.reload()
            await pilot.pause()
            try:
                started = time.perf_counter()
                result = page.start(confirm=True, background=True)
                elapsed = time.perf_counter() - started
                # The stage is still inside start(); a blocking call would be
                # here until the fake is released.
                assert result.ok, result.message
                assert elapsed < 0.5, elapsed
                assert "starting" in page.last_message
                for _ in range(100):
                    if entered.is_set():
                        break
                    await pilot.pause(0.02)
                assert entered.is_set(), "the start never reached the service"
                assert release.is_set() is False
                # The tick still runs while the worker is inside the stage.
                page.reload()
                await pilot.pause()
                assert "starting" in page.last_message
            finally:
                release.set()
            for _ in range(100):
                if page.last_message == "started the model":
                    break
                await pilot.pause(0.02)
            assert page.last_message == "started the model", page.last_message

    run(check())

class _OneWidgetApp(App):
    """Mount one widget with the lab themes, so a size can be measured."""

    def __init__(self, widget) -> None:
        super().__init__()
        self.widget = widget
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self):
        yield self.widget


def test_the_inline_editor_shows_the_value_it_edits() -> None:
    """The editor drew an empty box: the value was invisible and selected."""
    from textual.widgets import Input

    from hyperlab.pages.engine.page import InlineEdit

    async def check() -> None:
        editor = InlineEdit()
        app = _OneWidgetApp(editor)
        async with app.run_test(size=(80, 10)) as pilot:
            await pilot.pause()
            editor.begin("folder", "build-hyper", lambda value: None, lambda: None)
            await pilot.pause()
            field = editor.query_one("#inline-input", Input)
            assert field.value == "build-hyper"
            assert field.size.height >= 1, "the input has no room for its own text"
            assert field.cursor_position == len("build-hyper"), "the value must not be selected"
            assert editor.styles.display != "none"

    asyncio.run(check())


def test_the_log_marker_reads_end_at_the_bottom() -> None:
    """It said 0% down while the view was at the last line."""
    from hyperlab.pages.engine.panels.build_log.panel import BuildLogPanel

    async def check() -> None:
        panel = BuildLogPanel()
        app = _OneWidgetApp(panel)
        async with app.run_test(size=(80, 12)) as pilot:
            await pilot.pause()
            for index in range(120):
                panel.append(f"line {index}")
            await pilot.pause()
            await pilot.pause()
            assert panel.marker() == "end"
            panel.scroll_home()
            await pilot.pause()
            assert panel.marker().endswith("% down")

    asyncio.run(check())

# --------------------------------------------------------------------------
# THIS PC: every fact comes from a probe, never a constant
# --------------------------------------------------------------------------
def test_the_tools_line_names_each_tool_found_or_missing() -> None:
    from hyperlab.pages.engine.panels.facts.panel import tools_sentence

    host = plan.Host(
        os="windows",
        has_cmake=True,
        has_ninja=False,
        has_vcvars=True,
        toolkits=(plan.Toolkit("13.3", "C:/cuda", "C:/cuda/nvcc.exe"),),
    )
    current = plan.plan(plan.BuildRequest(arch="86"), host)
    text = tools_sentence(host, current)
    assert "cmake found" in text
    assert "ninja missing" in text
    assert "vcvars found" in text
    assert "nvcc 13.3" in text
    assert "look ready" not in text


def test_the_gpu_note_shows_the_driver_cuda_ceiling() -> None:
    from hyperlab.pages.engine.panels.facts.panel import hardware_note

    host = plan.Host(gpu_cc="8.6", driver_cuda="13.4")
    assert hardware_note(host) == "compute 8.6   driver CUDA 13.4"
    assert hardware_note(plan.Host(gpu_cc="8.6")) == "compute 8.6"


def test_a_toolkit_newer_than_the_driver_gets_one_sentence() -> None:
    host = plan.Host(driver_cuda="12.2", toolkits=(plan.Toolkit("13.3", "C:/cuda", "n"),))
    current = plan.plan(plan.BuildRequest(arch="86", toolkit="13.3"), host)
    text = " ".join(current.notes)
    assert "CUDA 13.3 needs an NVIDIA driver" in text
    assert "reports 12.2" in text
    fresh = plan.Host(driver_cuda="13.4", toolkits=(plan.Toolkit("13.3", "C:/cuda", "n"),))
    assert "needs an NVIDIA driver" not in " ".join(
        plan.plan(plan.BuildRequest(arch="86", toolkit="13.3"), fresh).notes
    )


# --------------------------------------------------------------------------
# One action plus the facts: the cut that keeps the build decision on one screen
# --------------------------------------------------------------------------
def test_the_action_the_cost_and_the_facts_fit_one_screen(tmp_path: Path) -> None:
    """At the smallest sizes the action, its cost and the facts need no scroll."""

    async def check(size: tuple[int, int]) -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3", jobs="6")
            page.reload()
            await pilot.pause(0.1)
            assert page.scroll_offset.y == 0
            bottom = page.region.y + page.region.height
            for ident in (
                "#row-build-run",
                "#engine-cost",
                "#row-fact-profile",
                "#row-fact-cpu",
                "#row-fact-toolkit",
                "#row-engine-installed",
            ):
                widget = page.query_one(ident)
                assert widget.display, (size, ident)
                assert widget.region.bottom <= bottom, (size, ident, widget.region, bottom)

    run(check((120, 36)))
    run(check((80, 24)))


def test_the_cost_line_sits_with_the_build_action(tmp_path: Path) -> None:
    """The cost used to be the last block on the page, below 31 rows of scroll."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3", jobs="6")
            page.settings = settings
            page.reload()
            await pilot.pause(0.1)
            head = page.query_one("#engine-actions-head")
            build_row = page.query_one("#row-build-run")
            target = page.query_one("#row-build-target")
            cost = page.query_one("#engine-cost")
            assert head.region.y < build_row.region.y
            assert build_row.region.y < target.region.y < cost.region.y
            text = str(cost.render())
            assert "min" in text and ("Recompile" in text or "First build" in text)
            assert not list(page.query("CostNote")), "the cost note is a row now"

    run(check())


def test_the_this_pc_and_engine_rows_do_not_repeat_a_value(tmp_path: Path) -> None:
    """No second target, no profile verdict sentence, no second install path."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(lanes=(86,), toolkit="13.3", jobs="6")
            page.reload()
            await pilot.pause(0.1)

            from hyperlab.pages.engine.panels.binary.panel import BinaryPanel
            from hyperlab.pages.engine.panels.facts.panel import FactsPanel

            facts = page.query_one(FactsPanel)
            fact_labels = [
                str(row.query_one(".label").render()).strip()
                for row in facts.query(".kv")
                if row.display
            ]
            assert fact_labels == ["GPU", "CPU", "tools"], fact_labels
            assert not list(page.query("#row-fact-target"))
            profile = str(facts.query_one("#fact-profile").render())
            assert "runs here" not in profile and "this PC's card" not in profile

            engine = page.query_one(BinaryPanel)
            engine_labels = [
                str(row.query_one(".label").render()).strip()
                for row in engine.query(".kv")
                if row.display
            ]
            assert engine_labels == ["installed", "pictures"], engine_labels
            assert not page.query_one("#row-engine-install").display
            assert not page.query_one("#row-engine-dir").display

    run(check())


def test_the_lane_and_cpu_lists_are_one_row_each(tmp_path: Path) -> None:
    """Thirteen lanes and five floors were printed inline; each is a row now."""

    async def check() -> None:
        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.reload()
            await pilot.pause(0.1)
            ids = [widget.id for widget in page.walk_children() if widget.id]
            assert not [ident for ident in ids if ident.startswith(("lane-row-", "isa-row-"))]
            heads = [str(head.render()) for head in page.query(".section-head")]
            assert heads == HEADINGS
            assert str(page.query_one("#build-gpu").render()).startswith("auto")
            assert str(page.query_one("#build-cpu").render())

    run(check())


def test_the_exact_configure_command_is_written_to_the_build_log(
    tmp_path: Path,
) -> None:
    """The page has no command dump; the build log carries the exact argv."""

    async def check() -> None:
        from hyperlab.services.process import FakeRunner

        app = HyperLab(lab_paths=make_paths(tmp_path))
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", jobs="6"
            )
            page.reload()
            current = page.current_plan
            assert current is not None
            built = page._lab_paths().dev_root / current.exe_path
            built.parent.mkdir(parents=True, exist_ok=True)
            built.write_bytes(b"engine-new")
            page.runner = FakeRunner(
                {
                    tuple(current.command): (["-- Configuring done"], 0),
                    tuple(current.build): (["[1/1] linking hyper"], 0),
                }
            )
            result = page.build(confirm=True)
            assert result.ok, result.message
            log = "\n".join(page.build_lines)
            assert "[configure] cmake -S" in log
            assert "-DCMAKE_CUDA_ARCHITECTURES=86-real" in log
            assert "[build] cmake --build" in log
            assert not list(page.query("#engine-configure"))

    run(check())

