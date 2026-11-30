"""Assemble the three Textual themes from the token modules."""

from __future__ import annotations

from textual.theme import Theme

from . import breakpoints, motion, palette, shape, spacing


def css_variables(name: str) -> dict[str, str]:
    """Palette, spacing and shape as CSS variables.

    Theme fields own the names Textual already defines; everything else is a
    custom variable, so a widget never writes a hex value or a gap number.
    """
    roles = palette.THEMES[name]
    variables = dict(roles)
    variables.update(spacing.css())
    variables.update(shape.css())
    variables["rail-regular"] = str(breakpoints.WIDTH_CLASSES[1].rail)
    variables["rail-wide"] = str(breakpoints.WIDTH_CLASSES[2].rail)
    variables["rail-ultra"] = str(breakpoints.WIDTH_CLASSES[3].rail)
    variables["rail-compact"] = str(breakpoints.WIDTH_CLASSES[0].rail)
    return variables


def build_theme(name: str) -> Theme:
    roles = palette.THEMES[name]
    return Theme(
        name=name,
        primary=roles["primary"],
        secondary=roles["outline"],
        accent=roles["primary"],
        warning=roles["warning"],
        error=roles["error"],
        success=roles["success"],
        foreground=roles["on-surface"],
        background=roles["surface"],
        surface=roles["surface-container"],
        panel=roles["surface-container"],
        dark=name != "hyper-light",
        variables=css_variables(name),
    )


def build_themes() -> list[Theme]:
    return [build_theme(name) for name in palette.THEME_ORDER]


def refresh_seconds() -> float:
    """Timer period for the visible page, never below the floor."""
    return max(motion.REFRESH_SECONDS, motion.MIN_REFRESH_SECONDS)
