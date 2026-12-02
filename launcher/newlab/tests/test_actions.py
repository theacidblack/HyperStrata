"""Every page exposes reload and its named wiring actions."""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402

ACTIONS = {
    "engine": ("build", "start", "stop"),
    "models": ("scan", "select", "remove"),
    "server": ("start", "stop", "check_health"),
    "logs": ("follow",),
    "settings": ("save", "update_from"),
}
KEYS = dict(zip(ACTIONS, "123456"))

# A wired action that would start a real process is checked for its signature
# only; every other one runs against the empty lab (nothing is running).
UNSAFE = {("server", "start")}
STILL_NOT_WIRED = {"engine", "models"}


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("page", ACTIONS)
def test_page_exposes_reload_and_actions(page: str) -> None:
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(KEYS[page])
            await pilot.pause()
            widget = app.query_one(f"#page-{page}")
            assert callable(getattr(widget, "reload", None))
            assert isinstance(widget.status, str)
            for name in ACTIONS[page]:
                action = getattr(widget, name, None)
                assert callable(action), f"{page}.{name}"
                required = [
                    param
                    for param in inspect.signature(action).parameters.values()
                    if param.default is inspect.Parameter.empty
                ]
                if (page, name) in UNSAFE:
                    assert not required, f"{page}.{name} must be callable with no argument"
                    continue
                args = ["x"] * len(required)
                result = action(*args)
                assert isinstance(result, ActionResult), f"{page}.{name}"
                assert result.message, f"{page}.{name}"
                if page in STILL_NOT_WIRED:
                    assert result.ok is False

    run(check())


def test_the_theme_cycles_through_four_names_and_wraps() -> None:
    async def check() -> None:
        app = HyperLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            seen = [str(app.theme)]
            for _ in range(4):
                await pilot.press("t")
                await pilot.pause()
                seen.append(str(app.theme))
            # T is a page key, not a shell key (owner order: the footer names
            # only the showing page's keys), so the shell leaves it alone.
            assert len(set(seen)) == 1
            assert app.apply_theme(palette.next_theme(str(app.theme)), save=False) in palette.THEME_ORDER
            seen = [str(app.theme)]
            for _ in range(3):
                seen.append(app.apply_theme(palette.next_theme(str(app.theme)), save=False))
            assert set(seen) == set(palette.THEME_ORDER)
            assert len(seen) == 4
            assert app.apply_theme(palette.next_theme(str(app.theme)), save=False) == seen[0]

    run(check())


class _FakeServer:
    """The least a closing lab touches: is_alive and stop."""

    def __init__(self) -> None:
        self.alive = True
        self.stopped = False

    def is_alive(self) -> bool:
        return self.alive

    def stop(self):
        self.stopped = True
        self.alive = False
        return ActionResult(True, "stopped")


def test_closing_unloads_unless_keep_running_was_on_at_close() -> None:
    """The setting is read at close time, so toggling it mid-session works."""
    app = HyperLab()
    app.keep_running = False
    app._leave_engine_running = False
    app.server = _FakeServer()
    app._stop_on_exit()
    assert app.server.stopped, "a normal close must stop the server"

    app.keep_running = True
    app.server = _FakeServer()
    app._stop_on_exit()
    assert not app.server.stopped, "keep-running on must leave it alone"

    # Quitting with the setting off must never leave an engine holding the card,
    # even if the dialog offered the keep-running choice.
    app.keep_running = False
    stopped: list[bool] = []
    app._stop_running = lambda: stopped.append(True)
    app.exit = lambda *args, **kwargs: None
    app._quit_answer("quit_leave")
    assert stopped == [True]
    # And the real stop path frees the server.
    app.server = _FakeServer()
    app._stop_running = HyperLab._stop_running.__get__(app)
    app._stop_running()
    assert app.server.stopped


def test_turning_on_run_logs_makes_their_folder(tmp_path: Path) -> None:
    """Owner rule: enabling logs creates the folder, so a run can write there."""
    from dataclasses import replace

    from hyperlab import catalog

    lab = replace(catalog.paths(), logs_dir=tmp_path / "logs")
    app = HyperLab(lab_paths=lab)
    assert not lab.logs_dir.exists()
    app.set_run_logs(True)
    assert lab.logs_dir.is_dir()
    app.set_run_logs(False)
    assert lab.logs_dir.is_dir(), "turning logs off keeps the files that exist"
