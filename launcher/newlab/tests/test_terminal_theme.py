"""The boot probe that picks the text ramp from the terminal's background."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import termtheme  # noqa: E402


def test_a_reply_is_read_as_rgb_in_either_precision() -> None:
    assert termtheme.parse_reply("\x1b]11;rgb:ffff/ffff/ffff\x07") == (255, 255, 255)
    assert termtheme.parse_reply("\x1b]11;rgb:1e1e/1e1e/1e1e\x1b\\") == (30, 30, 30)
    assert termtheme.parse_reply("rgb:00/00/00") == (0, 0, 0)
    assert termtheme.parse_reply("no answer") is None
    assert termtheme.parse_reply("") is None


def test_colorfgbg_names_light_and_dark_backgrounds() -> None:
    assert termtheme.parse_colorfgbg("15;0") is False
    assert termtheme.parse_colorfgbg("0;15") is True
    assert termtheme.parse_colorfgbg("7;7") is True
    assert termtheme.parse_colorfgbg("0;8") is False
    assert termtheme.parse_colorfgbg("") is None
    assert termtheme.parse_colorfgbg("nonsense") is None
    # A 256-colour index cannot be classified from the number alone.
    assert termtheme.parse_colorfgbg("0;235") is None


def test_luminance_separates_white_grey_and_black() -> None:
    assert termtheme.luminance((255, 255, 255)) > 0.99
    assert termtheme.luminance((0, 0, 0)) == 0.0
    assert termtheme.luminance((96, 96, 96)) < termtheme.LIGHT_THRESHOLD
    assert termtheme.luminance((128, 128, 128)) > termtheme.LIGHT_THRESHOLD


def test_a_white_terminal_picks_the_light_ramp() -> None:
    reply = "\x1b]11;rgb:ffff/ffff/ffff\x07"
    assert termtheme.light_mode({}, query=lambda _timeout: reply) is True
    assert termtheme.light_mode({"COLORFGBG": "0;15"}) is True


def test_a_dark_terminal_picks_the_dark_ramp() -> None:
    reply = "\x1b]11;rgb:0c0c/0c0c/0c0c\x07"
    assert termtheme.light_mode({}, query=lambda _timeout: reply) is False
    assert termtheme.light_mode({"COLORFGBG": "15;0"}) is False


def test_a_pale_grey_terminal_is_light_but_a_dark_grey_is_not() -> None:
    pale = "\x1b]11;rgb:c8c8/c8c8/c8c8\x07"
    dark_grey = "\x1b]11;rgb:6060/6060/6060\x07"
    assert termtheme.light_mode({}, query=lambda _timeout: pale) is True
    assert termtheme.light_mode({}, query=lambda _timeout: dark_grey) is False


def test_a_silent_or_broken_terminal_falls_back_to_dark() -> None:
    assert termtheme.light_mode({}, query=lambda _timeout: "") is False
    assert termtheme.light_mode({}, query=lambda _timeout: "garbage") is False

    def broken(_timeout: float) -> str:
        raise OSError("the terminal went away")

    assert termtheme.light_mode({}, query=broken) is False


def test_the_environment_can_force_either_ramp() -> None:
    white = "\x1b]11;rgb:ffff/ffff/ffff\x07"
    assert termtheme.light_mode({"HYPERLAB_TERMINAL": "light"}, query=lambda _t: "") is True
    assert termtheme.light_mode(
        {"HYPERLAB_TERMINAL": "dark"}, query=lambda _t: white
    ) is False
    # An unknown word is ignored, not treated as dark or light.
    assert termtheme.light_mode({"HYPERLAB_TERMINAL": "sepia"}, query=lambda _t: white) is True
