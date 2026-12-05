"""Token rules: no colour and no gap outside tokens/."""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.tokens import breakpoints, palette, shape, spacing  # noqa: E402
from hyperlab.tokens.theme import build_theme, css_variables  # noqa: E402

LAB = NEWLAB_DIR / "hyperlab"
HEX = re.compile(r"#[0-9A-Fa-f]{3,8}\b")
GAP = re.compile(r"(padding|margin|grid-gutter)\s*:[^\n;]*\b[1-9]\d*\b", re.IGNORECASE)
RGB = re.compile(r"\brgba?\s*\(", re.IGNORECASE)
NAMED = re.compile(r"color\s*:\s*(?:red|green|blue|white|black|yellow|cyan|magenta)\b", re.IGNORECASE)


def _sources() -> list[Path]:
    """Every source file that paints, except the token modules themselves."""
    files: list[Path] = []
    for path in LAB.rglob("*"):
        if not path.is_file() or path.suffix not in (".py", ".tcss"):
            continue
        if "tokens" in path.relative_to(LAB).parts:
            continue
        files.append(path)
    return files


def test_no_hex_colour_outside_tokens() -> None:
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        if HEX.search(text):
            offenders.append(f"{path.relative_to(LAB)}")
    assert offenders == []


def test_no_rgb_or_named_colour_outside_tokens() -> None:
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        if RGB.search(text):
            offenders.append(f"{path.relative_to(LAB)}: rgb()")
        if NAMED.search(text):
            offenders.append(f"{path.relative_to(LAB)}: named colour")
    assert offenders == []


def test_no_hard_coded_gap_outside_tokens() -> None:
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        stripped = re.sub(r"\$space-[0-6]", "", text)
        for match in GAP.finditer(stripped):
            offenders.append(f"{path.name}: {match.group(0)}")
    assert offenders == []


def test_four_themes_in_cycle_order() -> None:
    # Four black themes; only the accent differs.
    assert palette.THEME_ORDER == ("sand", "acid", "violet", "orange")
    assert set(palette.THEMES) == set(palette.THEME_ORDER)
    assert palette.DEFAULT_THEME == "sand"


def test_every_theme_defines_every_role() -> None:
    token = re.compile(r"(?:#[0-9A-Fa-f]{3,8}|ansi_[a-z_]+|color\(\d+\)|default|transparent)")
    for name in palette.THEME_ORDER:
        roles = palette.THEMES[name]
        for role in palette.ROLE_NAMES:
            assert token.fullmatch(roles[role]), f"{name}.{role}"
        assert build_theme(name).name == name


def test_spacing_is_cells_and_named() -> None:
    assert spacing.SPACING == {
        "space-0": 0,
        "space-1": 1,
        "space-2": 2,
        "space-3": 3,
        "space-4": 4,
        "space-6": 6,
    }
    variables = css_variables("hyper-dark")
    for name in spacing.SPACING:
        assert variables[name] == str(spacing.SPACING[name])
    assert shape.SHAPES["shape-soft"] == "round"


def test_breakpoints_match_the_design_system() -> None:
    assert [item.name for item in breakpoints.WIDTH_CLASSES] == [
        "compact",
        "regular",
        "wide",
        "ultra",
    ]
    assert [breakpoints.panel_columns(n) for n in (80, 100, 160, 240)] == [1, 2, 3, 4]
    assert [item.name for item in breakpoints.HEIGHT_CLASSES] == ["short", "normal", "tall"]


def test_the_verified_sizes_are_the_owner_five() -> None:
    assert breakpoints.SIZES == (
        (80, 24),
        (100, 30),
        (120, 36),
        (160, 48),
        (200, 50),
    )
    for columns, rows in breakpoints.SIZES:
        assert breakpoints.is_supported(columns, rows), (columns, rows)


def test_the_value_column_starts_at_cell_sixteen() -> None:
    gutter = spacing.SPACE_2
    label = 12
    pad = spacing.SPACE_2
    assert gutter + label + pad == 16


def test_the_heat_ramp_is_six_levels_in_every_preset() -> None:
    assert len(palette.HEAT_ROLES) == 6
    for name in palette.THEME_ORDER:
        roles = palette.THEMES[name]
        for role in palette.HEAT_ROLES:
            assert HEX.fullmatch(roles[role]), f"{name}.{role}"
        ramp = [roles[role] for role in palette.HEAT_ROLES]
        assert len(set(ramp)) == 6, name
