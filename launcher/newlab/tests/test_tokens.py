"""Token rules: no colour and no gap outside tokens/."""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from strata_lab.tokens import breakpoints, palette, shape, spacing  # noqa: E402
from strata_lab.tokens.theme import build_theme, css_variables  # noqa: E402

LAB = NEWLAB_DIR / "strata_lab"
HEX = re.compile(r"#[0-9A-Fa-f]{3,8}\b")
GAP = re.compile(r"(padding|margin|grid-gutter)\s*:[^\n;]*\b[1-9]\d*\b", re.IGNORECASE)


def _sources() -> list[Path]:
    files: list[Path] = []
    for folder in ("components", "pages"):
        files.extend((LAB / folder).rglob("*.py"))
    files.append(LAB / "app.py")
    files.append(LAB / "styles" / "base.tcss")
    return files


def test_no_hex_colour_outside_tokens() -> None:
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        if HEX.search(text):
            offenders.append(path)
    assert offenders == []


def test_no_hard_coded_gap_outside_tokens() -> None:
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        stripped = re.sub(r"\$space-[0-6]", "", text)
        for match in GAP.finditer(stripped):
            offenders.append(f"{path.name}: {match.group(0)}")
    assert offenders == []


def test_three_themes_in_cycle_order() -> None:
    assert palette.THEME_ORDER == ("hyper-dark", "hyper-light", "hyper-contrast")
    assert set(palette.THEMES) == set(palette.THEME_ORDER)


def test_every_theme_defines_every_role() -> None:
    for name in palette.THEME_ORDER:
        roles = palette.THEMES[name]
        for role in palette.ROLES:
            assert HEX.fullmatch(roles[role]), f"{name}.{role}"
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
