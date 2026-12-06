"""The window is the terminal's own background, on a dark and a light host."""

from __future__ import annotations

import asyncio
import sys
from collections import Counter
from pathlib import Path

from rich.color import ColorType

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def _background_types(app) -> Counter:
    counts: Counter = Counter()
    for strip in app.screen._compositor.render_strips():
        for segment in strip:
            background = segment.style.bgcolor
            counts[str(getattr(background, "type", None))] += 1
    return counts


def _check_ramp(light: bool) -> None:
    palette.set_light(light)
    try:
        async def check() -> None:
            async with HyperLab().run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                app = pilot.app
                # The App and the Screen defer to the terminal's own colour.
                assert app.styles.background.ansi == -1
                assert app.screen.styles.background.ansi == -1
                # The bulk of the screen is not painted black; a chip or a
                # selected row may still own a fill.
                counts = _background_types(app)
                assert counts[str(ColorType.DEFAULT)] > sum(counts.values()) // 2, counts
                assert counts[str(ColorType.TRUECOLOR)] < sum(counts.values()) // 4, counts
                # The owned panel fill follows the ramp.
                expected = palette.LIGHT_FIELD if light else palette.DARK_FIELD
                assert palette.field(str(app.theme)) == expected

        run(check())
    finally:
        palette.set_light(False)


def test_a_dark_terminal_gets_the_dark_ramp_and_no_black_window() -> None:
    _check_ramp(False)


def test_a_light_terminal_gets_the_dark_text_ramp_and_no_black_window() -> None:
    _check_ramp(True)
