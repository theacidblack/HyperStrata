"""The value picker: standard first, its neighbours, then a gated typed value.

The modal is mounted alone on a bare host, never inside the launcher shell,
so this stays a fast unit test.  It fails on revert: the candidate order, the
range refusal with its sentence, escape returning None, and a pick returning
the value as a string.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from textual.app import App, ComposeResult
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.editor.value_picker import (  # noqa: E402
    ValuePicker,
    ValueRow,
    candidate_values,
    check_value,
)
from hyperlab.services.flag_docs import entry  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


class _Harness(App):
    """A minimal host for the modal, with the lab's themes and nothing else."""

    def __init__(self, screen: ValuePicker) -> None:
        super().__init__()
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME
        self.screen_obj = screen
        self.seen: list = []

    def compose(self) -> ComposeResult:
        yield Static("base")

    def on_mount(self) -> None:
        self.push_screen(self.screen_obj, self.seen.append)


def test_candidates_put_the_standard_first_then_its_neighbours() -> None:
    row = ValueRow("prefill batch", entry("--prompt-batch"), "1024", 128)
    values = candidate_values(row)
    assert values[:3] == ["1024", "1152", "896"], values

    # A selector keeps the standard first and then adds each choice once.
    kv = ValueRow("KV cache", entry("--kv"), "q4_0", 0)
    assert candidate_values(kv) == ["q4_0", "q8_0", "fp16"]

    # A neighbour outside the recorded range is never offered.
    depth = ValueRow("MTP depth", entry("--mtp-max-depth"), "2", 1)
    assert candidate_values(depth)[:3] == ["3", "2"]
    assert "4" not in candidate_values(depth)


def test_an_out_of_range_typed_value_is_refused_with_a_message() -> None:
    screen = ValuePicker(ValueRow("MTP depth", entry("--mtp-max-depth"), "2", 1))
    seen: list = []
    screen.dismiss = lambda result=None: seen.append(result)  # type: ignore[method-assign]

    assert not screen.accept_text("4")
    assert seen == []
    assert "most is 3" in screen.error

    # The gate lets an accepted value through as a string.
    assert screen.accept_text("1")
    assert seen == ["1"]
    assert isinstance(seen[0], str)


def test_check_value_refuses_a_choice_outside_the_list() -> None:
    row = ValueRow("KV cache", entry("--kv"), "q4_0", 0)
    value, error = check_value(row, "q2_k")
    assert value == ""
    assert "must be one of" in error
    assert check_value(row, "q8_0") == ("q8_0", "")


def test_escape_returns_none() -> None:
    screen = ValuePicker(
        ValueRow("temperature", entry("--temperature"), "0.7", 0.05)
    )
    app = _Harness(screen)

    async def check() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert app.seen == [None]

    asyncio.run(check())


def test_a_pick_returns_the_value_as_a_string() -> None:
    screen = ValuePicker(
        ValueRow("context", entry("--max-context"), "131072", 4096)
    )
    standard = screen.values[0]
    app = _Harness(screen)

    async def check() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert app.seen == [standard]
            assert isinstance(app.seen[0], str)

    asyncio.run(check())
