"""X01, X02, X09, X10 and the Setup/Task/Load wiring.

Everything runs offscreen with a temporary LAB_HOME.  No engine, no server and
no real lab folder is touched.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, crashlog, terminal  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components.toast import Toast  # noqa: E402
from hyperlab.pages.onboarding import (  # noqa: E402
    BootScreen,
    OnboardingScreen,
    mark_seen,
    onboard_steps,
    seen,
    should_show,
)
from hyperlab.pages.onboarding import steps as steps_module  # noqa: E402
from hyperlab.pages.onboarding.boot import (  # noqa: E402
    AUTO_SECONDS,
    TICK_SECONDS,
)
from hyperlab.pages.settings import SettingsPage  # noqa: E402
from hyperlab.pages.settings.store import SettingsStore  # noqa: E402
from hyperlab.pages.task import TaskModel  # noqa: E402
from textual.widgets import Static  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev, home, home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


# --------------------------------------------------------------------------
# X01 boot card: interactive only, skippable, short, and behind a setting
# --------------------------------------------------------------------------
def _screen_names(app) -> list[str]:
    return [screen.__class__.__name__ for screen in app.screen_stack]


def test_headless_start_never_shows_the_boot_card(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        async with HyperLab(
            lab_paths=lab, onboarding=False
        ).run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert "BootScreen" not in _screen_names(pilot.app)
            assert pilot.app.screen.__class__.__name__ == "Screen"

    run(check())


def test_splash_true_shows_the_boot_card_and_any_key_skips(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=True, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.1)
            assert isinstance(app.screen, BootScreen)
            body = str(app.screen.query_one("#boot-canvas", Static).render().plain)
            # The mark and the version only: no bar, because the wait is fixed
            # and a bar would claim progress.
            art = [row for row in body.splitlines() if "\u2588" in row]
            assert 1 <= len(art) <= 5
            assert app.version_text() in body
            # V-ONB-03: one version line, never the same line twice.
            assert body.count(app.version_text()) == 1
            assert "[" not in body and "\u2591" not in body
            assert "core" not in body and "storage" not in body
            assert "loopback only" not in body
            await pilot.press("z")
            await pilot.pause()
            assert app.screen.__class__.__name__ == "Screen"
            assert app.current_page == "engine"
            assert app.focus_level == "nav"

    run(check())


def test_boot_card_ends_by_itself_after_its_own_ticks(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=True, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.1)
            assert isinstance(app.screen, BootScreen)
            boot = app.screen
            assert boot._timer is not None  # noqa: SLF001 - the timer is the contract
            for _ in range(int(AUTO_SECONDS / TICK_SECONDS) + 1):
                boot._tick()  # noqa: SLF001 - drive the screen, do not wait
            await pilot.pause()
            assert "BootScreen" not in _screen_names(app)
            assert app.screen.__class__.__name__ == "Screen"

    run(check())


def test_onboarding_keys_text_names_every_key_the_handler_takes() -> None:
    """V-ONB-01: the card's key line is generated from the handler table."""
    from hyperlab.pages.onboarding.page import _KEY_ACTIONS, _keys_text

    text = _keys_text()
    for key in _KEY_ACTIONS:
        assert key in text, key
    for group in ("1-9", "tab/d/right", "shift+tab/a/left"):
        assert group in text, group


def test_boot_toggle_persists_and_disables_the_card(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        store = SettingsStore(lab)
        assert store.values.boot_anim is True
        page = SettingsPage(store=store)
        result = page.toggle_boot_animation()
        assert result.ok and "off" in result.message
        assert SettingsStore(lab).values.boot_anim is False

        app = HyperLab(lab_paths=lab, splash=True, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.2)
            assert "BootScreen" not in _screen_names(app)

    run(check())


# --------------------------------------------------------------------------
# X02 onboarding
# --------------------------------------------------------------------------
def test_steps_say_done_or_not_done_with_one_sentence_and_a_key() -> None:
    steps = onboard_steps(
        python_check=lambda: True,
        engine_check=lambda: False,
        folders=lambda _lab: ["C:/models"],
    )
    by_key = {step.key: step for step in steps}
    assert by_key["python"].done and by_key["python"].word == "done"
    assert not by_key["engine"].done
    assert by_key["engine"].fix_key == "e"
    assert "build" in by_key["engine"].fix.lower()
    assert by_key["folder"].done
    assert by_key["python"].line(60).startswith("[+]")
    assert by_key["engine"].line(200).startswith("[ ]")
    assert len(by_key["engine"].sentence.splitlines()) == 1


def test_checklist_says_done_names_the_key_and_says_what_to_do_first(
    tmp_path: Path,
) -> None:
    """A first-timer reads purpose, state, key, then one first act."""
    steps = onboard_steps(
        python_check=lambda: True,
        engine_check=lambda: False,
        folders=lambda _lab: [],
    )
    by_key = {step.key: step for step in steps}
    done_line = by_key["python"].line(200)
    todo_line = by_key["engine"].line(200)
    assert " done: " in done_line
    assert "press" not in done_line  # nothing left to do
    assert " not done: " in todo_line
    assert "press e to " in todo_line
    # The sentence says what the step is for, in plain words.
    assert "engine" in todo_line.lower() and "card" in todo_line.lower()

    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.push_screen(OnboardingScreen(lab=lab, steps=steps))
            await pilot.pause()
            body = "\n".join(
                str(widget.render()) for widget in app.screen.query(Static)
            )
            # The false "checks every start" claim and the duplicate Esc note
            # are gone; the first act and the real keys remain.
            assert "checks these three things on every start" not in body
            assert "Esc closes this screen and nothing is lost" not in body
            assert "Three things make the lab ready" not in body
            assert "Start here: press e to " in body
            # V-ONB-01: the key line is generated from the handler table, so
            # the keys that share one label are named together.
            assert "o/s setup" in body and "escape/backspace close" in body
            app.pop_screen()
            await pilot.pause()

    run(check())


def test_onboarding_appears_once_and_only_without_a_ready_model(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    assert should_show(lab) is True
    assert seen(lab) is False
    assert mark_seen(lab) is True
    assert seen(lab) is True
    assert should_show(lab) is False


def test_onboarding_never_blocks_the_tab_bar(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=True)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert type(app.screen).__name__ == "OnboardingScreen"
            body = "\n".join(
                str(widget.render()) for widget in app.screen.query("Static")
            )
            assert "Python" in body
            assert "Engine" in body
            assert "Models" in body
            await pilot.press("2")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"
            assert app.current_page == "models"
            # It does not come back: the marker was written when it appeared.
            assert seen(lab)

    run(check())


def test_onboarding_s_opens_setup(tmp_path: Path) -> None:
    """The Models step prints `press s`; that key must open Setup."""
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=True)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, OnboardingScreen)
            await pilot.press("s")
            await pilot.pause()
            assert app.active_screen_key() == "setup"

    run(check())


def test_onboarding_o_still_opens_setup(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=True)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, OnboardingScreen)
            await pilot.press("o")
            await pilot.pause()
            assert app.active_screen_key() == "setup"

    run(check())


def test_a_key_the_card_does_not_name_leaves_the_card_open(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=True)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, OnboardingScreen)
            # V-ONB-02: an unnamed key is no longer swallowed by the card; it
            # reaches the shell.  The card still does not close on it, because
            # only the keys the card names can dismiss it.
            await pilot.press("j")
            await pilot.pause()
            assert isinstance(app.screen, OnboardingScreen)
            # Esc is the named way out.
            await pilot.press("escape")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"

    run(check())


def test_the_card_names_the_keys_that_work_here(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=True)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            keys = str(app.screen.query_one("#onboard-keys").render())
            # V-ONB-01: the line is generated from the handler table, so both
            # Setup keys and both close keys are named.
            assert "o/s setup" in keys
            assert "e engine" in keys
            assert "escape/backspace close" in keys

    run(check())


def test_all_steps_done_without_a_runnable_model_does_not_say_ready(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    steps = onboard_steps(
        python_check=lambda: True,
        engine_check=lambda: True,
        folders=lambda _lab: ["C:/models"],
    )
    screen = OnboardingScreen(lab=lab, steps=steps)
    text = screen.first_action_text
    assert "no model can run yet" in text
    assert "press 2 to check the list" in text
    assert "press o to open Setup and add a folder" in text
    assert "see why" not in text
    assert "ready" not in text.lower()


def test_python_step_believes_the_interpreter_that_is_running_it(
    tmp_path: Path, monkeypatch
) -> None:
    """A portable install outside the venv path must not report "not done"."""
    from hyperlab.services import programs

    monkeypatch.setattr(
        steps_module.platform, "venv_dir", lambda: tmp_path / "missing-venv"
    )

    class NoPython:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def probe(self, *_args, **_kwargs):
            return SimpleNamespace(ok=False)

    monkeypatch.setattr(programs, "Programs", NoPython)
    assert steps_module.python_present(make_lab(tmp_path)) is True


# --------------------------------------------------------------------------
# Setup and Task wiring
# --------------------------------------------------------------------------
def test_models_o_opens_setup_and_escape_returns(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("2")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("o")
            await pilot.pause()
            assert app.active_screen_key() == "setup"
            assert type(app.screen).__name__ == "PageScreen"
            await pilot.press("escape")
            await pilot.pause()
            assert app.current_page == "models"
            assert type(app.screen).__name__ == "Screen"

    run(check())


def test_task_x_cancels_r_restarts_and_escape_asks_first(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            model = TaskModel.for_stages("Build", ("configure", "build"))
            page = app.open_task(model)
            await pilot.pause()
            assert app.active_screen_key() == "task"
            await pilot.press("x")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("n")
            await pilot.pause()
            assert model.cancelled is False
            await pilot.press("R")
            await pilot.pause()
            assert model.stages[-1].state == "running"
            await pilot.press("escape")
            await pilot.pause()
            assert type(app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause(0.2)
            assert page.left is True
            assert type(app.screen).__name__ == "Screen"
            assert model.state == "running"

    run(check())


def test_load_and_unload_screens_follow_the_server_state(tmp_path: Path) -> None:
    class FakeServer:
        def __init__(self) -> None:
            self.state = "loading"
            self.model_name = "Qwen"

        def snapshot(self):  # noqa: ANN201 - the shell reads four fields
            return SimpleNamespace(state=self.state, model="Qwen", port=8080)

        def feed_lines(self, _limit: int = 0) -> list[str]:
            return ["load: 12% (weights)"]

    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        app.server = FakeServer()
        app.server.state = "stopped"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("launchers")
            await pilot.pause()
            # The launch starts now, from the tab that is already showing.
            app.server.state = "loading"
            app._sync_server_screen()
            await pilot.pause()
            # A load now keeps the launcher tab and shows its own view;
            # the Server log is never dumped during the load.
            assert app.current_page == "launchers"
            assert app.active_screen_key() == "load"

            # Ready is the handoff: the shell lands on the Server log.
            app.server.state = "ready"
            app._load_dismissed = "ready"
            app._sync_server_screen()
            await pilot.pause()
            assert app.current_page == "server"
            assert app.active_screen_key() != "load"

            # Unloading gets its own animated view, pushed once.
            app.server.state = "unloading"
            app._sync_server_screen()
            await pilot.pause()
            assert app._pushed("unload") is not None
            app._update_chrome()
            assert "unloading" in str(app.query_one("#run-bar").render().plain)

            app.server.state = "stopped"
            app._sync_server_screen()
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"
            app._update_chrome()
            assert str(app.query_one("#run-bar").render().plain).startswith("stopped")

    run(check())


# --------------------------------------------------------------------------
# X09 console title and cursor, best effort
# --------------------------------------------------------------------------
class BrokenConsole:
    def set_title(self, title: str) -> None:
        raise OSError("no title here")

    def centre(self) -> None:
        raise OSError("no window here")

    def restore(self) -> None:
        raise OSError("stream closed")


class RecordingConsole:
    def __init__(self) -> None:
        self.titles: list[str] = []
        self.centred = 0
        self.restored = 0

    def set_title(self, title: str) -> None:
        self.titles.append(title)

    def centre(self) -> None:
        self.centred += 1

    def restore(self) -> None:
        self.restored += 1


def test_console_calls_are_best_effort() -> None:
    broken = BrokenConsole()
    assert terminal.prepare("HyperStrata Lab", console=broken) is False
    assert terminal.restore(console=broken) is False


def test_console_sets_the_title_and_centres_once() -> None:
    console = RecordingConsole()
    assert terminal.prepare("HyperStrata Lab", console=console) is True
    assert console.titles == ["HyperStrata Lab"]
    assert console.centred == 1
    assert terminal.restore(console=console) is True
    assert console.restored == 1


# --------------------------------------------------------------------------
# X10 crash log
# --------------------------------------------------------------------------
def test_crash_log_holds_time_page_and_traceback(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    try:
        raise RuntimeError("the page broke")
    except RuntimeError as exc:
        error = exc
    path = crashlog.write_crash_log(error, "models", lab)
    assert path == lab.lab_home / crashlog.FILE_NAME
    body = path.read_text(encoding="utf-8")
    assert "time: " in body
    assert "page: models" in body
    assert "RuntimeError" in body
    assert "Traceback (most recent call last)" in body
    assert "the page broke" in body


def test_one_unhandled_page_error_toasts_one_sentence_and_keeps_the_app(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            try:
                raise ValueError("bad value")
            except ValueError as exc:
                app._handle_exception(exc)
            await pilot.pause()
            assert app.is_running
            assert type(app.screen).__name__ == "Screen"
            text = app.toast_text()
            assert text == "the lab hit an error: bad value"
            assert "\n" not in text
            log = (lab.lab_home / crashlog.FILE_NAME).read_text(encoding="utf-8")
            assert "page: engine" in log
            assert "ValueError: bad value" in log

    run(check())


def test_error_sentence_never_carries_a_traceback() -> None:
    sentence = crashlog.error_sentence(RuntimeError("one\ntwo"))
    assert sentence == "the lab hit an error: one two"
    assert len(sentence.splitlines()) == 1
