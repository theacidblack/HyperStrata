"""Assemble Textual themes from the palette files."""

from __future__ import annotations

from textual.theme import Theme

from . import breakpoints, motion, palette, shape, spacing


def css_variables(name: str) -> dict[str, str]:
    """Palette, spacing and shape as CSS variables.

    Theme fields own the names Textual already defines; everything else is a
    custom variable, so a widget never writes a hex value or a gap number.
    """
    roles = palette.textual_roles(name)
    variables = dict(roles)
    variables.update(spacing.css())
    variables.update(shape.css())
    variables.update(motion.css())
    variables["rail-regular"] = str(breakpoints.WIDTH_CLASSES[1].rail)
    variables["rail-wide"] = str(breakpoints.WIDTH_CLASSES[2].rail)
    variables["rail-ultra"] = str(breakpoints.WIDTH_CLASSES[3].rail)
    variables["rail-compact"] = str(breakpoints.WIDTH_CLASSES[0].rail)
    # Derived surfaces keep every theme's contrast honest: the box is a tint of
    # the theme's own field, never a borrowed grey or a hardcoded hex.
    field = palette.field(name)
    accent = roles["primary"]
    variables["surface-raise"] = palette.tint(accent, field, 0.055)
    variables["surface-raise-2"] = palette.tint(accent, field, 0.095)
    variables["surface-line"] = palette.tint(accent, field, 0.34)
    variables["surface-line-dim"] = palette.tint(accent, field, 0.18)
    variables["surface-scan"] = palette.tint(accent, field, 0.035)
    variables["glow-line"] = palette.tint(accent, field, 0.62)
    return variables


def build_theme(name: str) -> Theme:
    roles = palette.textual_roles(name)
    return Theme(
        name=name,
        primary=roles["primary"],
        secondary=roles["outline"],
        accent=roles["primary"],
        warning=roles["warning"],
        error=roles["error"],
        success=roles["success"],
        foreground=roles["on-surface"],
        background=palette.background(name),
        surface=palette.surface(name),
        panel=palette.surface(name),
        dark=not palette.is_light(),
        variables=css_variables(name),
    )


def build_themes() -> list[Theme]:
    return [build_theme(name) for name in palette.THEME_ORDER]


def refresh_seconds() -> float:
    """Timer period for the visible page, never below the floor."""
    return max(motion.REFRESH_SECONDS, motion.MIN_REFRESH_SECONDS)
