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


def test_the_verified_sizes_are_the_owner_seven() -> None:
    assert breakpoints.SIZES == (
        (80, 24),
        (100, 30),
        (120, 36),
        (160, 48),
        (200, 50),
        (240, 70),
        (320, 90),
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


# --- contrast: every text/background pair, both ramps -----------------------
def test_every_text_pair_clears_the_contrast_floor() -> None:
    """Body text is 4.5:1; UI text and borders are 3:1; fills keep text legible."""
    for light in (False, True):
        palette.set_light(light)
        try:
            ramp = "light" if light else "dark"
            field = palette.LIGHT_FIELD if light else palette.DARK_FIELD
            for name in palette.THEME_ORDER:
                roles = palette.THEMES[name]
                for role in palette.BODY_TEXT_ROLES:
                    ratio = palette.contrast_ratio(roles[role], field)
                    assert ratio >= palette.BODY_CONTRAST, (
                        name,
                        ramp,
                        role,
                        round(ratio, 2),
                    )
                for role in palette.UI_TEXT_ROLES:
                    ratio = palette.contrast_ratio(roles[role], field)
                    assert ratio >= palette.LARGE_CONTRAST, (
                        name,
                        ramp,
                        role,
                        round(ratio, 2),
                    )
                for role in palette.BORDER_ROLES:
                    ratio = palette.contrast_ratio(roles[role], field)
                    assert ratio >= palette.LARGE_CONTRAST, (
                        name,
                        ramp,
                        role,
                        round(ratio, 2),
                    )
                # A fill is a background: text on it must still read.  These
                # are the pairs the widgets actually paint: the chip's default
                # text and its ok state on sel-bg, and its neutral word on the
                # raised panel fill.
                for fill in ("sel-bg", "hover-bg"):
                    ratio = palette.contrast_ratio(roles["text"], roles[fill])
                    assert ratio >= palette.BODY_CONTRAST, (name, ramp, fill)
                assert palette.contrast_ratio(
                    roles["ok"], roles["sel-bg"]
                ) >= palette.BODY_CONTRAST, (name, ramp, "ok on sel-bg")
                assert palette.contrast_ratio(
                    roles["muted"], field
                ) >= palette.BODY_CONTRAST, (name, ramp, "neutral chip")
                textual = palette.textual_roles(name)
                assert palette.contrast_ratio(
                    textual["on-error"], textual["error"]
                ) >= palette.BODY_CONTRAST, (name, ramp, "on-error")
                assert palette.contrast_ratio(
                    textual["warning"], field
                ) >= palette.BODY_CONTRAST, (name, ramp, "warning")
        finally:
            palette.set_light(False)


def test_the_contrast_twin_is_a_full_scheme_with_strong_ratios() -> None:
    assert set(palette.CONTRAST_THEMES) == {"contrast-dark", "contrast-light"}
    for name, roles in palette.CONTRAST_THEMES.items():
        assert set(roles) == set(palette.ROLE_NAMES), name
        light = name.endswith("light")
        field = palette.LIGHT_FIELD if light else palette.DARK_FIELD
        for role in palette.BODY_TEXT_ROLES:
            ratio = palette.contrast_ratio(roles[role], field)
            assert ratio >= palette.BODY_CONTRAST, (name, role, round(ratio, 2))
        for role in palette.UI_TEXT_ROLES + palette.BORDER_ROLES:
            ratio = palette.contrast_ratio(roles[role], field)
            assert ratio >= palette.LARGE_CONTRAST, (name, role, round(ratio, 2))
        for fill in ("sel-bg", "hover-bg"):
            assert palette.contrast_ratio(roles["text"], roles[fill]) >= 4.5, (
                name,
                fill,
            )


# --- one vocabulary across the TUI and the web ------------------------------
WEB_TOKENS = NEWLAB_DIR.parents[1] / "serve" / "web" / "tokens.css"
ROLE_DECLARATION = re.compile(r"--([a-z][a-z0-9-]*)\s*:")


def test_web_tokens_name_the_same_roles_as_the_tui() -> None:
    names = {
        name
        for name in ROLE_DECLARATION.findall(WEB_TOKENS.read_text(encoding="utf-8"))
        if not name.startswith("st-")
    }
    assert names == set(palette.ROLE_NAMES), names ^ set(palette.ROLE_NAMES)


def _css_references() -> set[str]:
    """Every ``$variable`` a stylesheet or a widget's DEFAULT_CSS names."""
    refs: set[str] = set()
    for path in LAB.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".tcss":
            text = path.read_text(encoding="utf-8")
        elif path.suffix == ".py":
            source = path.read_text(encoding="utf-8")
            blocks = re.findall(
                r"DEFAULT_CSS\s*=\s*(?:modal_css\([^)]*\)\s*\+\s*)?[fr]?\"\"\"(.*?)\"\"\"",
                source,
                re.S,
            )
            text = "\n".join(blocks)
        else:
            continue
        refs |= set(re.findall(r"\$([a-z][a-z0-9-]*)", text))
    return refs


def test_every_css_variable_a_widget_uses_is_published() -> None:
    published = set(css_variables(palette.DEFAULT_THEME))
    missing = sorted(_css_references() - published)
    assert missing == [], missing


def test_every_state_word_used_by_a_page_is_in_the_vocabulary() -> None:
    from hyperlab.services.run_feed import STATE_WORDS

    vocabulary = set(STATE_WORDS)
    used: set[str] = set()
    pattern = re.compile(
        r"(?:StatusChip\([^,]+,\s*|set_state\(\s*|set_text\([^,]+,\s*)"
        r"\"([a-z][a-z -]*)\""
    )
    for path in LAB.rglob("*"):
        if not path.is_file() or path.suffix not in (".py", ".tcss"):
            continue
        text = path.read_text(encoding="utf-8")
        used |= set(pattern.findall(text))
        used |= set(re.findall(r"\.state-([a-z-]+)", text))
    assert used <= vocabulary, sorted(used - vocabulary)


def test_the_new_type_roles_have_a_style_and_a_class() -> None:
    from hyperlab.tokens.type import TYPE_CLASS, TYPE_STYLE

    base = (LAB / "styles" / "base.tcss").read_text(encoding="utf-8")
    for role in ("numeric", "code", "kicker"):
        assert role in TYPE_STYLE, role
        assert role in TYPE_CLASS, role
        assert f".{TYPE_CLASS[role]} {{" in base, role


def test_the_status_chip_owns_no_second_state_table() -> None:
    from hyperlab.components.status_chip import STATE_ALIASES
    from hyperlab.services.run_feed import STATE_BASE

    assert STATE_ALIASES is STATE_BASE


def test_every_modal_uses_the_one_modal_rule() -> None:
    from hyperlab.components.dialog import help, menu, prompt, text_dialog, widget

    screens = (
        widget.Dialog,
        prompt.PromptScreen,
        text_dialog.TextDialog,
        menu.MenuScreen,
        help.HelpScreen,
    )
    for screen in screens:
        css = screen.DEFAULT_CSS
        assert "max-width: 72" in css, screen.__name__
        assert "min-width: 40" in css, screen.__name__
        assert "max-height: 80%" in css, screen.__name__
        assert "min-height: 8" in css, screen.__name__
