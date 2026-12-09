"""Design core: one type scale, one state palette, fitted small windows.

These are visual rules that can regress without a functional test noticing:
a role that loses its class, a state that paints a raw colour, a cursor row
that stops using the selection token, or a footer that stops fitting at the
smallest supported window.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

from rich.cells import cell_len

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, keymap  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components.status_chip import (  # noqa: E402
    STATE_ALIASES,
    STATE_NAMES,
    StatusChip,
)
from hyperlab.components.empty_state import EmptyState  # noqa: E402
from hyperlab.tokens import breakpoints, motion, palette  # noqa: E402
from hyperlab.tokens.type import TYPE_CLASS, TYPE_SCALE, TYPE_STYLE  # noqa: E402

LAB = NEWLAB_DIR / "hyperlab"
BASE = (LAB / "styles" / "base.tcss").read_text(encoding="utf-8")
HEX = re.compile(r"#[0-9A-Fa-f]{3,8}\b")
SIZES = ((80, 24), (100, 30), (120, 36), (160, 48))
PAGES = (
    "engine",
    "models",
    "launchers",
    "architecture",
    "settings",
)


def run(coro):
    return asyncio.run(coro)


def stop_shell_timers(app) -> None:
    for name in ("_layout_timer", "_refresh_timer"):
        timer = getattr(app, name, None)
        if timer is not None:
            timer.stop()
            setattr(app, name, None)


def screen_lines(app) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


# --- the scale -------------------------------------------------------------
def test_one_type_scale_and_every_role_has_a_class() -> None:
    assert TYPE_SCALE == (
        "caption",
        "label",
        "kicker",
        "subtitle",
        "body",
        "numeric",
        "code",
        "title",
        "stat",
        "display",
    )
    assert set(TYPE_STYLE) == set(TYPE_SCALE)
    assert set(TYPE_CLASS) == set(TYPE_SCALE)
    for role in TYPE_SCALE:
        assert f".{TYPE_CLASS[role]} {{" in BASE, role
    # A role never carries a raw colour: the class names a token.
    assert not HEX.search(BASE)


def test_the_spacing_rhythm_is_the_token_scale() -> None:
    from hyperlab.tokens import spacing

    assert spacing.SPACING == {
        "space-0": 0,
        "space-1": 1,
        "space-2": 2,
        "space-3": 3,
        "space-4": 4,
        "space-6": 6,
    }
    # The report gutter and the label column are the only fixed cells.
    assert spacing.SPACE_2 + 12 + spacing.SPACE_2 == 16


# --- states ----------------------------------------------------------------
def test_every_state_word_maps_to_one_of_the_four_base_states() -> None:
    base = {"ok", "warn", "error", "neutral"}
    assert base <= set(STATE_ALIASES)
    for word in ("ready", "running", "loading", "failed", "blocked", "idle"):
        assert word in STATE_ALIASES
        assert STATE_ALIASES[word] in base
    assert "ready" in STATE_NAMES and "running" in STATE_NAMES


def test_a_semantic_state_keeps_its_own_class_and_the_base_token() -> None:
    chip = StatusChip("READY", "ready")
    assert chip.word == "ready"
    assert chip.state == "ok"
    assert chip.has_class("-ready")
    assert not chip.has_class("-running")
    chip.set_text("RUNNING", "running")
    assert chip.word == "running"
    assert chip.state == "warn"
    assert chip.has_class("-running")


def test_every_state_colour_comes_from_a_token() -> None:
    source = (LAB / "components" / "status_chip" / "widget.py").read_text(
        encoding="utf-8"
    )
    assert not HEX.search(source)
    css = source.split('DEFAULT_CSS = """', 1)[1].split('"""', 1)[0]
    for role in ("$ok", "$warning", "$error", "$text-disabled"):
        assert role in css, role
    # One accent, one warning, one error, one success: no named hue.
    assert not re.search(r"color\s*:\s*(red|green|blue|yellow|white)\b", css)
    for name in ("state-ready", "state-running", "state-failed", "state-blocked"):
        assert f".{name}" in BASE, name


def test_the_cursor_row_uses_accent_text_not_a_painted_band() -> None:
    block = BASE.split(".sel-row.cursor-row,", 1)[1].split("}", 1)[0]
    # Selected is accent text on the terminal background: no fill, no fade
    # that could light two rows while the keys repeat.
    assert "background: transparent" in block
    assert "text-style: bold" in block
    assert "$primary-container" not in block
    assert "$motion-highlight" not in block
    assert not HEX.search(block)
    following = BASE.split(".sel-row.cursor-row,", 1)[1]
    assert "color: $primary" in following


def test_a_disabled_action_is_a_word_plus_the_disabled_token() -> None:
    from hyperlab.components import ActionChip

    source = (LAB / "components" / "action_chip" / "widget.py").read_text(
        encoding="utf-8"
    )
    css = source.split('DEFAULT_CSS = """', 1)[1].split('"""', 1)[0]
    assert "ActionChip.-disabled" in css
    assert "$disabled" in css
    assert "ActionChip:focus" in css and "$primary" in css
    assert not HEX.search(source)
    chip = ActionChip("Start", "disabled")
    assert chip.variant == "disabled"
    assert chip.has_class("-disabled")
    # A disabled chip never emits an action.
    chip.action_press()
    assert chip.variant == "disabled"


def test_the_empty_state_fills_a_narrow_column() -> None:
    source = EmptyState.DEFAULT_CSS
    assert "width: 1fr" in source
    assert "max-width: 60" in source
    assert "min-height: 3" in source


def test_motion_marks_a_change_without_blocking_input() -> None:
    assert 0 < motion.CHANGE_SECONDS <= 0.2
    assert motion.MIN_REFRESH_SECONDS >= 1.0
    css = motion.css()
    assert css["motion-highlight"].endswith("ms")
    assert css["motion-easing"] == motion.EASING
    # A transition is a paint change only; it never waits for a key.
    assert "background" in motion.STATE_TRANSITION
    assert "color" in motion.STATE_TRANSITION


# --- breakpoints -----------------------------------------------------------
def test_long_names_end_in_one_ellipsis() -> None:
    from hyperlab.pages.launchers.panels.launcher_list.panel import _fit_end

    long_name = "Qwen3.6-35B-A3B-Cyber-Tiel-Coder-Extra-Long-Name"
    for width in (8, 12, 20):
        fitted = _fit_end(long_name, width)
        assert cell_len(fitted) <= width
        assert fitted.endswith("\u2026")
    assert _fit_end("short", 20) == "short"
    middle = catalog.shorten_middle(long_name, 16)
    assert len(middle) <= 16 and "\u2026" in middle


def test_every_supported_size_is_a_named_width_class() -> None:
    for columns, rows in SIZES:
        assert breakpoints.is_supported(columns, rows)
        assert breakpoints.width_class(columns).name in (
            "compact",
            "regular",
            "wide",
            "ultra",
        )
        assert breakpoints.height_class(rows).name in ("short", "normal", "tall")
    assert breakpoints.classes_for(80, 24) == ["-compact", "-short"]


# --- the small window ------------------------------------------------------
def test_the_terminal_canvas_shows_on_every_page_and_theme() -> None:
    async def check() -> None:
        app = HyperLab(splash=False, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for theme in palette.THEME_ORDER:
                app.apply_theme(theme, save=False)
                await pilot.pause()
                assert app.styles.background.a == 0, theme
                assert app.screen.styles.background.a == 0, theme
                for page in PAGES:
                    app.action_show_page(page)
                    await pilot.pause()
                    assert app.screen.styles.background.a == 0, (theme, page)
            stop_shell_timers(app)

    run(check())


def test_every_owned_page_fits_and_keeps_its_footer_at_80x24() -> None:
    async def check() -> None:
        app = HyperLab(splash=False, onboarding=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for page in PAGES:
                app.action_show_page(page)
                await pilot.pause()
                host = app.query_one("#page-host")
                assert host.region.right <= 80, page
                for line in screen_lines(app):
                    assert cell_len(line) <= 80, (page, line)
                bar = app.query_one("#hint-bar")
                assert bar.display, page
                for line in str(bar.render().plain).splitlines():
                    assert cell_len(line) <= 80, (page, line)
            stop_shell_timers(app)

    run(check())


def test_the_footer_keeps_every_page_key_whole_at_every_size() -> None:
    for columns, _rows in SIZES:
        for screen in ("engine", "models", "launchers", "architecture", "settings"):
            pairs = keymap.hint_pairs(screen, columns)
            assert pairs[-1] == ("?", "keys"), (screen, columns)
            rows = keymap.wrap_pairs(pairs, columns)
            for row in rows:
                line = "   ".join(f"{key} {what}" for key, what in row)
                assert cell_len(line) <= columns, (screen, columns, line)


def test_the_first_run_and_empty_states_name_the_next_action() -> None:
    from hyperlab.pages.architecture.facts import build_architecture
    from hyperlab.pages.launchers.rows import STATE_WORDS
    from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel

    empty_arch = build_architecture(catalog.paths(), None)
    assert "No model yet" in empty_arch.empty_reason
    source = (
        LAB / "pages" / "models" / "panels" / "model_table" / "panel.py"
    ).read_text(encoding="utf-8")
    assert "No models yet." in source
    assert "scans a folder" in source
    # A launcher word is a word, never a colour alone.
    assert "ready" in STATE_WORDS and "missing file" in STATE_WORDS
    chip = StatusChip("IDLE", "idle")
    assert str(chip.render()) == "IDLE"
