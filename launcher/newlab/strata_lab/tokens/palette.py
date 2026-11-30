"""Colour roles. DESIGN_SYSTEM.md section 1 is the source of truth.

Every screen refers to a role name; the hex value lives only here.
"""

from __future__ import annotations

DARK: dict[str, str] = {
    "primary": "#D0BCFF",
    "on-primary": "#381E72",
    "primary-container": "#4F378B",
    "on-primary-container": "#EADDFF",
    "surface": "#141218",
    "surface-container": "#211F26",
    "surface-container-high": "#2B2930",
    "on-surface": "#E6E0E9",
    "on-surface-variant": "#CAC4D0",
    "outline": "#938F99",
    "outline-variant": "#49454F",
    "error": "#F2B8B5",
    "on-error": "#601410",
    "success": "#A6D89A",
    "warning": "#F5D48A",
}

LIGHT: dict[str, str] = {
    "primary": "#6750A4",
    "on-primary": "#FFFFFF",
    "primary-container": "#EADDFF",
    "on-primary-container": "#21005D",
    "surface": "#FEF7FF",
    "surface-container": "#F3EDF7",
    "surface-container-high": "#ECE6F0",
    "on-surface": "#1D1B20",
    "on-surface-variant": "#49454F",
    "outline": "#79747E",
    "outline-variant": "#CAC4D0",
    "error": "#B3261E",
    "on-error": "#FFFFFF",
    "success": "#2E6B2B",
    "warning": "#7A5900",
}

# Same roles as dark with the high-contrast overrides from section 1.
CONTRAST: dict[str, str] = {
    **DARK,
    "primary": "#FFFFFF",
    "primary-container": "#FFFFFF",
    "on-primary-container": "#000000",
    "surface": "#000000",
    "on-surface": "#FFFFFF",
    "on-surface-variant": "#FFFFFF",
    "outline": "#FFFFFF",
}

THEMES: dict[str, dict[str, str]] = {
    "hyper-dark": DARK,
    "hyper-light": LIGHT,
    "hyper-contrast": CONTRAST,
}

# The `t` key cycles in exactly this order.
THEME_ORDER: tuple[str, ...] = ("hyper-dark", "hyper-light", "hyper-contrast")
DEFAULT_THEME = THEME_ORDER[0]

ROLES: tuple[str, ...] = tuple(DARK)


def colour(theme: str, role: str) -> str:
    """Hex for one role, falling back to the default theme."""
    return THEMES.get(theme, DARK).get(role, "")


def next_theme(name: str) -> str:
    """Next theme in cycle order; unknown names start the cycle."""
    try:
        index = THEME_ORDER.index(name)
    except ValueError:
        return THEME_ORDER[0]
    return THEME_ORDER[(index + 1) % len(THEME_ORDER)]
