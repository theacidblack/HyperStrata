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

from strata_lab.actions import ActionResult  # noqa: E402
from strata_lab.app import StrataLab  # noqa: E402

ACTIONS = {
    "engine": ("build", "start", "stop"),
    "models": ("scan", "select", "remove"),
    "server": ("start", "stop", "check_health"),
    "heat": (),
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
        app = StrataLab()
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


def test_theme_cycle_is_exactly_three_names() -> None:
    async def check() -> None:
        app = StrataLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            seen = [app.theme]
            for _ in range(2):
                await pilot.press("t")
                await pilot.pause()
                seen.append(app.theme)
            await pilot.press("t")
            await pilot.pause()
            assert tuple(seen) == ("hyper-dark", "hyper-light", "hyper-contrast")
            assert app.theme == "hyper-dark"

    run(check())
