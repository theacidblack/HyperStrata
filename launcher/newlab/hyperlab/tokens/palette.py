"""Theme presets. Four black themes, each a complete scheme.

Text levels are neutral.  Only the accent changes between presets, and the
selection and hover fills are derived from that accent over the shared black
field, so sand, acid, violet and orange each read as their own scheme.

Accent is a state colour, not decoration: selected row, active tab and the
cursor line.  Section heads use white bold, labels grey, values white, hints
dim and unavailable rows the disabled grey.

The window itself is transparent on every preset, so the terminal's own
background shows behind every page.  Dialogs keep an owned dark fill so their
text stays readable on any host theme.
"""

from __future__ import annotations

from typing import Any

BACKGROUND = "#000000"

# The window never paints: App and Screen resolve this to transparent.
WINDOW_BACKGROUND = "transparent"

# The shared neutral roles: text levels, rules and status words.
SAND: dict[str, str] = {
    "text": "#F5F5F5",
    "text-soft": "#C2C2C2",
    "muted": "#8C8C8C",
    "dim": "#5F5F5F",
    "disabled": "#454545",
    "rule": "#3A3E43",
    "accent": "#C39A62",
    "accent2": "#8896A3",
    "ok": "#C9C4B8",
    "warn": "#E0C27C",
    "bad": "#D97F6F",
    "log": "#B7BCC2",
    # Heat is data, not state: five ramp levels from cold to hot, shared by
    # every preset so a cell means the same thing in every theme.
    "heat-1": "#140F08",
    "heat-2": "#3A2408",
    "heat-3": "#7A4A0E",
    "heat-4": "#C27E18",
    "heat-5": "#F0A828",
    "heat-6": "#FFE0A3",
}

# Only this role differs between the four presets.
ACCENTS: dict[str, str] = {
    "sand": "#C39A62",
    "acid": "#B0BF1A",
    "violet": "#8A2BE2",
    "orange": "#FF8000",
}

# The name the Settings row and the picker show beside the preset key.
ACCENT_NAMES: dict[str, str] = {
    "sand": "Space Sand",
    "acid": "Acid Green",
    "violet": "Blue Violet",
    "orange": "Orange",
}

# The share of the accent mixed into the black field for the two state fills.
SELECT_RATIO = 0.22
HOVER_RATIO = 0.18


def _rgb(value: str) -> tuple[int, int, int]:
    text = str(value or "").lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return (0, 0, 0)
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except ValueError:
        return (0, 0, 0)


def tint(accent: str, background: str = BACKGROUND, ratio: float = SELECT_RATIO) -> str:
    """Blend ``accent`` into ``background`` at ``ratio`` (0..1), as one hex."""
    share = max(0.0, min(1.0, float(ratio)))
    front = _rgb(accent)
    back = _rgb(background)
    mixed = [
        round(back[index] + (front[index] - back[index]) * share)
        for index in range(3)
    ]
    return "#{:02X}{:02X}{:02X}".format(*mixed)


DEFAULT_THEME = "sand"
THEME_ORDER: tuple[str, ...] = ("sand", "acid", "violet", "orange")

BACKGROUNDS: dict[str, str] = {name: WINDOW_BACKGROUND for name in THEME_ORDER}


def _build() -> dict[str, dict[str, str]]:
    # Every preset is a complete scheme: the shared neutral roles, its own
    # accent, and the two state fills derived from that accent.
    out: dict[str, dict[str, str]] = {}
    for name in THEME_ORDER:
        roles = dict(SAND)
        accent = ACCENTS[name]
        roles["accent"] = accent
        roles["sel-bg"] = tint(accent, BACKGROUND, SELECT_RATIO)
        roles["hover-bg"] = tint(accent, BACKGROUND, HOVER_RATIO)
        # The heat field follows the active accent: five steps from black to
        # the accent, then one lighter step near white at the top.
        roles["heat-1"] = tint(accent, BACKGROUND, 0.06)
        roles["heat-2"] = tint(accent, BACKGROUND, 0.14)
        roles["heat-3"] = tint(accent, BACKGROUND, 0.28)
        roles["heat-4"] = tint(accent, BACKGROUND, 0.48)
        roles["heat-5"] = accent
        roles["heat-6"] = tint(accent, "#FFFFFF", 0.15)
        out[name] = roles
    return out


THEMES: dict[str, dict[str, str]] = _build()

ROLE_NAMES: tuple[str, ...] = tuple(_build()[DEFAULT_THEME])
HEAT_ROLES: tuple[str, ...] = (
    "heat-1",
    "heat-2",
    "heat-3",
    "heat-4",
    "heat-5",
    "heat-6",
)


def colour(theme: str, role: str) -> str:
    """Hex for one role, falling back to the default theme."""
    return THEMES.get(theme, THEMES[DEFAULT_THEME]).get(role, "")


# Kept so a call site can say which form it wants; both are the same hex.
rich_colour = colour


def css_colour(theme: str, role: str) -> str:
    """Textual stylesheet value for one role.  Hex is valid in both places."""
    return colour(theme, role)


def background(theme: str) -> str:
    """The painted window background; every preset leaves it to the terminal."""
    return BACKGROUNDS.get(theme, WINDOW_BACKGROUND)


def next_theme(name: str) -> str:
    """Next preset; unknown names start the order."""
    try:
        index = THEME_ORDER.index(name)
    except ValueError:
        return THEME_ORDER[0]
    return THEME_ORDER[(index + 1) % len(THEME_ORDER)]


def textual_roles(theme: str) -> dict[str, str]:
    """The same theme under the names Textual's own widgets expect."""
    roles = THEMES.get(theme, THEMES[DEFAULT_THEME])
    surface = background(theme)
    out = dict(roles)
    out.update(
        {
            "primary": roles["accent"],
            "on-primary": roles["sel-bg"],
            "primary-container": roles["sel-bg"],
            "on-primary-container": roles["accent"],
            "on-surface": roles["text"],
            "on-surface-variant": roles["muted"],
            "text-disabled": roles["disabled"],
            "outline": roles["rule"],
            "outline-variant": roles["rule"],
            "error": roles["bad"],
            "on-error": roles["text"],
            "success": roles["ok"],
            "warning": roles["warn"],
            "rule-line": roles["rule"],
            "surface": surface,
            "surface-container": surface,
            # A raised panel keeps an owned dark fill: white body text stays
            # readable on it even when the page behind is transparent.
            "surface-container-high": BACKGROUND,
            "window-bg": WINDOW_BACKGROUND,
        }
    )
    return out
