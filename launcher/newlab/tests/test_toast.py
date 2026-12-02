"""X08: one status line, six seconds, cleared by the next key."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components.toast import Toast, one_line  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def clock_box(start: float = 100.0):
    now = {"value": start}

    def clock() -> float:
        return now["value"]

    return now, clock


def test_one_line_flattens_any_text() -> None:
    assert one_line("a\r\nb\tc") == "a b c"
    assert one_line("  many   spaces  ") == "many spaces"
    assert one_line(None) == ""
    assert "\n" not in one_line(RuntimeError("bad\nthing"))


def test_toast_has_a_six_second_life() -> None:
    now, clock = clock_box()
    toast = Toast(life=6.0, clock=clock)
    assert toast.fresh() is False
    toast.show("saved", now=100.0)
    assert toast.message == "saved"
    assert toast.fresh(now=105.9)
    assert toast.fresh(now=106.0)
    assert not toast.fresh(now=106.1)
    assert toast.expire(now=106.1) is True
    assert toast.message == ""
    assert toast.fresh(now=106.2) is False


def test_toast_is_replaced_and_cleared() -> None:
    now, clock = clock_box()
    toast = Toast(clock=clock)
    toast.show("one", now=10.0)
    toast.show("two", now=11.0)
    assert toast.message == "two"
    assert toast.age(now=12.0) == 1.0
    toast.clear()
    assert toast.message == "" and toast.fresh(now=11.0) is False


def test_the_shell_routes_notify_to_the_status_line_and_clears_on_a_key() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pilot.app.notify("stopped; the model is unloaded")
            await pilot.pause()
            toast = pilot.app.query_one("#toast-line", Toast)
            assert toast.display is True
            assert pilot.app.toast_text() == "stopped; the model is unloaded"
            assert "stopped" in str(toast.render())
            await pilot.press("z")
            await pilot.pause()
            assert pilot.app.toast_text() == ""
            assert toast.display is False

    run(check())


def test_every_action_result_uses_the_one_line() -> None:
    class FakeServer:
        alive = False
        model_name = ""

        def is_alive(self) -> bool:
            return False

        def stop(self):  # noqa: ANN201 - the shell reads .message only
            from hyperlab.actions import ActionResult

            return ActionResult(True, "stopped")

    async def check() -> None:
        app = HyperLab()
        app.server = FakeServer()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("x")
            await pilot.pause()
            # X always asks first, even with nothing alive.
            assert type(pilot.app.screen).__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            assert pilot.app.toast_text() == "stopped"

    run(check())


def test_a_long_message_stays_one_line() -> None:
    async def check() -> None:
        async with HyperLab().run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            pilot.app.notify("Error: one\nTraceback (most recent call last):\n  boom")
            await pilot.pause()
            text = pilot.app.toast_text()
            assert "\n" not in text
            assert "Traceback" in text
            assert len(text.splitlines()) == 1

    run(check())
