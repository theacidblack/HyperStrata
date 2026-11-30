"""Type roles. Terminal type is weight, colour and tracking. Section 3."""

from __future__ import annotations

TYPE_ROLES: tuple[str, ...] = (
    "display",
    "stat",
    "title",
    "subtitle",
    "body",
    "caption",
    "label",
)

# Role -> (text style, colour role). Colour roles come from palette.py.
TYPE_STYLE: dict[str, tuple[str, str]] = {
    "display": ("bold", "on-surface"),
    "stat": ("bold", "primary"),
    "title": ("bold", "on-surface"),
    "subtitle": ("", "on-surface-variant"),
    "body": ("", "on-surface"),
    "caption": ("dim", "on-surface-variant"),
    "label": ("", "on-surface-variant"),
}


def tracked(label: str) -> str:
    """Uppercase a label with one space between letters."""
    return " ".join(label.upper())
