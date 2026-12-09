"""Theme presets.  Four accents, each a complete scheme.

Text levels are neutral.  Only the accent changes between presets, and the
selection and hover fills are derived from that accent over the shared field,
so sand, acid, violet and orange each read as their own scheme.

Accent is a state colour, not decoration: selected row, active tab and the
cursor line.  Section heads use the strongest text level, labels the muted one,
values the brightest, hints dim and unavailable rows the disabled grey.

The window itself is transparent on every preset, so the terminal's own
background shows behind every page.  Textual renders a ``transparent``
background as black (its Rich bridge drops the zero alpha), so the window token
is ``ansi_default``: the terminal's own default colour, which every editor
theme sets.  Widgets use ``transparent`` and paint nothing at all.

Two ramps exist.  The dark ramp is light-on-dark; the light ramp is its safe
invert, dark-on-light, for a white or pale terminal.  The app reads the
terminal's own background once at boot and picks the ramp, so the same UI is
readable on a dark, a grey and a white host.
"""

from __future__ import annotations

from typing import Any

DARK_FIELD = "#000000"
LIGHT_FIELD = "#FFFFFF"

# Kept for callers that name the dark field (the tint base of the dark ramp).
BACKGROUND = DARK_FIELD

# The window: the terminal's own default colour, so the host theme shows.
WINDOW_BACKGROUND = "ansi_default"

# A widget that must paint nothing lets its parent show through.
SURFACE_BACKGROUND = "transparent"

# The shared neutral roles, one ramp per terminal class.  The accent is filled
# in per preset below; the heat ramp is rebuilt from that accent.
DARK_TEXT: dict[str, str] = {
    "text": "#F5F5F5",
    "text-soft": "#C2C2C2",
    "muted": "#8C8C8C",
    # dim still reads at 4.5:1 on black; disabled recedes but stays visible.
    "dim": "#757575",
    "disabled": "#5A5A5A",
    # A divider is a border: 3:1 on black, not a grey that vanishes.
    "rule": "#5A6068",
    "accent": "#C39A62",
    "accent2": "#8896A3",
    "ok": "#C9C4B8",
    "warn": "#E0C27C",
    "bad": "#D97F6F",
    "log": "#B7BCC2",
    "heat-1": "#140F08",
    "heat-2": "#3A2408",
    "heat-3": "#7A4A0E",
    "heat-4": "#C27E18",
    "heat-5": "#F0A828",
    "heat-6": "#FFE0A3",
}

# The safe invert: the same five levels and the status words, dark enough to
# read on white and on a pale grey.  Disabled stays light: it must recede.
LIGHT_TEXT: dict[str, str] = {
    "text": "#1B1B1B",
    "text-soft": "#383838",
    "muted": "#5C5C5C",
    "dim": "#6E6E6E",
    # Disabled still recedes, but a disabled word is text a reader must be
    # able to see: it clears the 3:1 UI floor on white (2.8:1 was a defect).
    "disabled": "#8A8A8A",
    # A divider is a border: 3:1 on white, not a near-white line.
    "rule": "#8A9096",
    "accent": "#7A5A2E",
    "accent2": "#55616D",
    "ok": "#3F4A3A",
    "warn": "#8A6408",
    "bad": "#A63D2C",
    "log": "#3C4247",
    "heat-1": "#FFF4E6",
    "heat-2": "#EBD3B8",
    "heat-3": "#D3A97A",
    "heat-4": "#A97A44",
    "heat-5": "#7A5A2E",
    "heat-6": "#4A3320",
}

# Only this role differs between the four presets.  The light set is the same
# four hues, darkened so each still reads as a state colour on white.
ACCENTS: dict[str, str] = {
    "sand": "#C39A62",
    "acid": "#B0BF1A",
    # Blue violet, brightened to read as body text on the dark ramp (4.5:1).
    "violet": "#B388FF",
    "orange": "#FF8000",
}

LIGHT_ACCENTS: dict[str, str] = {
    "sand": "#7A5A2E",
    "acid": "#5C6A00",
    "violet": "#6A1FB0",
    "orange": "#B35400",
}

# The name the Settings row and the picker show beside the preset key.
ACCENT_NAMES: dict[str, str] = {
    "sand": "Space Sand",
    "acid": "Acid Green",
    "violet": "Blue Violet",
    "orange": "Orange",
}

# The share of the accent mixed into the field for the two state fills.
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


def _channel(value: int) -> float:
    part = value / 255
    return part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4


def luminance(colour: str) -> float:
    """Relative luminance of one hex colour (WCAG 2.x)."""
    red, green, blue = _rgb(colour)
    return (
        0.2126 * _channel(red)
        + 0.7152 * _channel(green)
        + 0.0722 * _channel(blue)
    )


def contrast_ratio(first: str, second: str) -> float:
    """WCAG contrast ratio between two hex colours, 1.0 to 21.0."""
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


#: Body text must clear 4.5:1; large text and borders must clear 3:1.
BODY_CONTRAST = 4.5
LARGE_CONTRAST = 3.0

#: Text roles that carry body copy, and therefore the 4.5:1 floor.
BODY_TEXT_ROLES: tuple[str, ...] = (
    "text",
    "text-soft",
    "muted",
    "dim",
    "accent",
    "accent2",
    "ok",
    "warn",
    "bad",
    "log",
)

#: UI text that is allowed the 3:1 floor: a disabled word is not body copy.
UI_TEXT_ROLES: tuple[str, ...] = ("disabled",)

#: A rule is a border, never body text.
BORDER_ROLES: tuple[str, ...] = ("rule",)


DEFAULT_THEME = "sand"
THEME_ORDER: tuple[str, ...] = ("sand", "acid", "violet", "orange")

BACKGROUNDS: dict[str, str] = {name: WINDOW_BACKGROUND for name in THEME_ORDER}


def _build(light: bool = False) -> dict[str, dict[str, str]]:
    """Every preset as a complete scheme for one terminal class."""
    base = LIGHT_TEXT if light else DARK_TEXT
    field = LIGHT_FIELD if light else DARK_FIELD
    accents = LIGHT_ACCENTS if light else ACCENTS
    out: dict[str, dict[str, str]] = {}
    for name in THEME_ORDER:
        roles = dict(base)
        accent = accents[name]
        roles["accent"] = accent
        roles["sel-bg"] = tint(accent, field, SELECT_RATIO)
        roles["hover-bg"] = tint(accent, field, HOVER_RATIO)
        # The heat field follows the active accent: five steps from the field
        # to the accent, then one step away from it.  Dark runs cold to hot as
        # black to light; the light ramp runs the other way, so cold stays near
        # the terminal and hot stays the darkest, most saturated step.
        if light:
            ratios = (0.05, 0.12, 0.25, 0.45)
            top = tint(accent, DARK_FIELD, 0.30)
        else:
            ratios = (0.06, 0.14, 0.28, 0.48)
            top = tint(accent, LIGHT_FIELD, 0.15)
        roles["heat-1"] = tint(accent, field, ratios[0])
        roles["heat-2"] = tint(accent, field, ratios[1])
        roles["heat-3"] = tint(accent, field, ratios[2])
        roles["heat-4"] = tint(accent, field, ratios[3])
        roles["heat-5"] = accent
        roles["heat-6"] = top
        out[name] = roles
    return out


#: The active schemes.  ``set_light`` replaces it before the first frame.
THEMES: dict[str, dict[str, str]] = _build()

_LIGHT = False

ROLE_NAMES: tuple[str, ...] = tuple(_build()[DEFAULT_THEME])
HEAT_ROLES: tuple[str, ...] = (
    "heat-1",
    "heat-2",
    "heat-3",
    "heat-4",
    "heat-5",
    "heat-6",
)

# The high-contrast scheme is a twin: one dark and one light ramp, both with
# every role.  It is a separate scheme, not a fifth accent: the four presets
# still differ only by accent, and contrast is chosen for readers who need it.
CONTRAST_DARK: dict[str, str] = {
    "text": "#FFFFFF",
    "text-soft": "#F2F2F2",
    "muted": "#DADADA",
    "dim": "#BDBDBD",
    "disabled": "#A6A6A6",
    "rule": "#A8A8A8",
    "accent": "#FFD479",
    "accent2": "#C9D6E3",
    "ok": "#B7F5A8",
    "warn": "#FFE08A",
    "bad": "#FFB4AB",
    "log": "#E6E6E6",
}

CONTRAST_LIGHT: dict[str, str] = {
    "text": "#000000",
    "text-soft": "#1A1A1A",
    "muted": "#333333",
    "dim": "#4A4A4A",
    "disabled": "#5E5E5E",
    "rule": "#5C5C5C",
    "accent": "#6B4A16",
    "accent2": "#3A4652",
    "ok": "#1F4D1A",
    "warn": "#6B4A00",
    "bad": "#8B1A10",
    "log": "#20262B",
}


def contrast_scheme(light: bool = False) -> dict[str, str]:
    """The full high-contrast scheme for one ramp: every role, both twins."""
    roles = _build(light)[DEFAULT_THEME]
    roles.update(CONTRAST_LIGHT if light else CONTRAST_DARK)
    return roles


#: Both twins by name, for a picker or a test that wants the whole scheme.
CONTRAST_THEMES: dict[str, dict[str, str]] = {
    "contrast-dark": contrast_scheme(False),
    "contrast-light": contrast_scheme(True),
}


def set_light(light: bool) -> None:
    """Pick the ramp for the terminal: light text mode, or the safe invert."""
    global THEMES, _LIGHT
    _LIGHT = bool(light)
    THEMES = _build(_LIGHT)


def is_light() -> bool:
    """True while the light ramp is active."""
    return _LIGHT


def field(theme: str) -> str:
    """The owned fill behind raised panels: black, or white on a light host."""
    return LIGHT_FIELD if _LIGHT else DARK_FIELD


def colour(theme: str, role: str) -> str:
    """Hex for one role, falling back to the default theme."""
    return THEMES.get(theme, THEMES[DEFAULT_THEME]).get(role, "")


# Kept so a call site can say which form it wants; both are the same hex.
rich_colour = colour


def css_colour(theme: str, role: str) -> str:
    """Textual stylesheet value for one role.  Hex is valid in both places."""
    return colour(theme, role)


def background(theme: str) -> str:
    """The window background; every preset leaves it to the terminal."""
    return BACKGROUNDS.get(theme, WINDOW_BACKGROUND)


def surface(theme: str) -> str:
    """A widget background; every preset paints nothing."""
    return SURFACE_BACKGROUND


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
    widget_surface = surface(theme)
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
            # The error fill is salmon in the dark ramp and deep red in the
            # light one, so its text is the field, not the body text colour.
            "on-error": field(theme),
            "success": roles["ok"],
            "warning": roles["warn"],
            "rule-line": roles["rule"],
            "surface": widget_surface,
            "surface-container": widget_surface,
            # A raised panel keeps an owned fill: its body text stays readable
            # even when the page behind is the terminal's own background.
            "surface-container-high": field(theme),
            "window-bg": WINDOW_BACKGROUND,
        }
    )
    return out
