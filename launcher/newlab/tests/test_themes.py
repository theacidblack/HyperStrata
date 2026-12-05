"""Theme presets: four black schemes that differ in the accent and its tints."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.tokens import palette  # noqa: E402


def test_four_presets_in_order_with_sand_first() -> None:
    assert palette.THEME_ORDER == ("sand", "acid", "violet", "orange")
    assert palette.DEFAULT_THEME == "sand"
    assert palette.THEME_ORDER[0] == palette.DEFAULT_THEME
    assert set(palette.THEMES) == set(palette.THEME_ORDER)
    assert palette.ACCENTS == {
        "sand": "#C39A62",
        "acid": "#B0BF1A",
        "violet": "#8A2BE2",
        "orange": "#FF8000",
    }
    assert palette.ACCENT_NAMES["sand"] == "Space Sand"


def test_every_preset_defines_every_role() -> None:
    names = set(palette.THEMES[palette.DEFAULT_THEME])
    for name in palette.THEME_ORDER:
        assert set(palette.THEMES[name]) == names, name


def test_text_levels_are_neutral_and_shared() -> None:
    shared = ["text", "text-soft", "muted", "dim", "disabled", "rule", "ok", "warn", "bad", "log", "accent2"]
    for name in palette.THEME_ORDER:
        for role in shared:
            assert palette.THEMES[name][role] == palette.THEMES["sand"][role], (name, role)
    assert palette.colour("sand", "text") == "#F5F5F5"
    assert palette.colour("sand", "text-soft") == "#C2C2C2"
    assert palette.colour("sand", "muted") == "#8C8C8C"
    assert palette.colour("sand", "dim") == "#5F5F5F"
    assert palette.colour("sand", "disabled") == "#454545"


def test_five_text_levels_are_distinct() -> None:
    levels = [
        palette.colour("sand", role)
        for role in ("text", "text-soft", "muted", "dim", "disabled")
    ]
    assert len(set(levels)) == 5, levels


def test_tint_blends_the_accent_into_the_field() -> None:
    assert palette.tint("#FFFFFF", "#000000", 0.5) == "#808080"
    assert palette.tint("#C39A62", "#000000", 0.0) == "#000000"
    assert palette.tint("#C39A62", "#000000", 1.0) == "#C39A62"


def test_each_theme_has_its_own_state_fills() -> None:
    fills = set()
    hovers = set()
    for name in palette.THEME_ORDER:
        accent = palette.ACCENTS[name]
        roles = palette.THEMES[name]
        assert roles["sel-bg"] == palette.tint(accent, palette.BACKGROUND, palette.SELECT_RATIO)
        assert roles["hover-bg"] == palette.tint(accent, palette.BACKGROUND, palette.HOVER_RATIO)
        fills.add(roles["sel-bg"])
        hovers.add(roles["hover-bg"])
    assert len(fills) == 4, fills
    assert len(hovers) == 4, hovers
    # No preset carries another preset's tint.
    for name in palette.THEME_ORDER:
        others = [
            palette.THEMES[other]["sel-bg"]
            for other in palette.THEME_ORDER
            if other != name
        ]
        assert palette.THEMES[name]["sel-bg"] not in others, name


def test_only_the_accent_and_its_tints_differ() -> None:
    changing = {"accent", "sel-bg", "hover-bg"} | set(palette.HEAT_ROLES)
    shared = None
    for name in palette.THEME_ORDER:
        roles = {
            role: value
            for role, value in palette.THEMES[name].items()
            if role not in changing
        }
        if shared is None:
            shared = roles
        assert roles == shared, name
    accents = [palette.THEMES[name]["accent"] for name in palette.THEME_ORDER]
    assert len(set(accents)) == 4


def test_every_preset_leaves_the_terminal_background_alone() -> None:
    # The black field is still the tint base; the window itself never paints.
    assert palette.BACKGROUND == "#000000"
    assert palette.WINDOW_BACKGROUND == "transparent"
    for name in palette.THEME_ORDER:
        assert palette.background(name) == "transparent", name
        roles = palette.textual_roles(name)
        assert roles["window-bg"] == "transparent", name
        assert roles["surface"] == "transparent", name


def _weight(hex_colour: str) -> int:
    value = hex_colour.lstrip("#")
    return sum(int(value[i : i + 2], 16) for i in (0, 2, 4))


def test_the_heat_ramp_follows_each_accent() -> None:
    assert palette.HEAT_ROLES == (
        "heat-1",
        "heat-2",
        "heat-3",
        "heat-4",
        "heat-5",
        "heat-6",
    )
    ramps = {}
    for name in palette.THEME_ORDER:
        roles = palette.THEMES[name]
        ramp = [roles[role] for role in palette.HEAT_ROLES]
        ramps[name] = ramp
        # Six distinct steps, cold to hot.
        assert len(set(ramp)) == 6, (name, ramp)
        weights = [_weight(value) for value in ramp]
        assert weights == sorted(weights), (name, weights)
        # Cold is near black; the top is near white.
        assert weights[0] < 60, (name, ramp[0])
        assert min(
            int(ramp[5].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)
        ) >= 0xC0, (name, ramp[5])
    # A different accent gives a different ramp at every step but the top.
    assert ramps["sand"][:4] != ramps["acid"][:4]
    assert ramps["violet"][:4] != ramps["orange"][:4]


def test_the_cycle_walks_every_preset() -> None:
    seen = []
    name = palette.DEFAULT_THEME
    for _ in range(len(palette.THEME_ORDER)):
        seen.append(name)
        name = palette.next_theme(name)
    assert seen == list(palette.THEME_ORDER)
    assert name == palette.DEFAULT_THEME


def test_an_unknown_name_falls_back_to_the_first() -> None:
    assert palette.next_theme("nope") == palette.THEME_ORDER[0] == "sand"
    assert palette.next_theme("legacy") == "sand"
    assert palette.colour("nope", "accent") == "#C39A62"


def test_textual_roles_map_the_owner_names() -> None:
    roles = palette.textual_roles("sand")
    assert roles["primary"] == "#C39A62"
    assert roles["on-surface"] == "#F5F5F5"
    assert roles["on-surface-variant"] == "#8C8C8C"
    assert roles["error"] == "#D97F6F"
    assert roles["outline"] == "#3A3E43"
    assert roles["hover-bg"] == palette.THEMES["sand"]["hover-bg"]


def test_a_theme_never_paints_a_background_role() -> None:
    for name in palette.THEME_ORDER:
        roles = palette.THEMES[name]
        assert "surface" not in roles
        assert "background" not in roles
