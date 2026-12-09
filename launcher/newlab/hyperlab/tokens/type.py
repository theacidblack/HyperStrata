"""Type roles. Terminal type is weight, colour and tracking. Section 3.

The scale is the one place a role is defined.  ``TYPE_STYLE`` is the colour and
weight a widget paints; ``TYPE_CLASS`` is the stylesheet class that carries the
same pair, so a page and a component can never disagree about what a title is.
"""

from __future__ import annotations

# The scale, smallest to largest, in reading order.
TYPE_SCALE: tuple[str, ...] = (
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

TYPE_ROLES: tuple[str, ...] = tuple(reversed(TYPE_SCALE))

# Role -> (text style, colour role). Colour roles come from palette.py.
TYPE_STYLE: dict[str, tuple[str, str]] = {
    "display": ("bold", "on-surface"),
    # A number is a strong value, not a second accent.
    "stat": ("bold", "on-surface"),
    "title": ("bold", "on-surface"),
    "subtitle": ("", "on-surface-variant"),
    "body": ("", "on-surface"),
    "caption": ("dim", "on-surface-variant"),
    "label": ("", "on-surface-variant"),
    # A table or telemetry number: right-aligned so digits line up in a column.
    "numeric": ("bold", "on-surface"),
    # A log line, a path or a verbatim value: the log role, never body copy.
    "code": ("", "log"),
    # A section head above a block: tracked and stronger than a field label.
    "kicker": ("bold", "on-surface-variant"),
}

# Role -> the class base.tcss paints.  One class per role, no page-local copy.
TYPE_CLASS: dict[str, str] = {role: f"type-{role}" for role in TYPE_SCALE}


def tracked(label: str) -> str:
    """Uppercase a label with one space between letters."""
    return " ".join(label.upper())


__all__ = [
    "TYPE_CLASS",
    "TYPE_ROLES",
    "TYPE_SCALE",
    "TYPE_STYLE",
    "tracked",
]
