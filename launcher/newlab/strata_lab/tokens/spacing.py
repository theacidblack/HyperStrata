"""Spacing scale in terminal cells. DESIGN_SYSTEM.md section 2."""

from __future__ import annotations

SPACE_0 = 0
SPACE_1 = 1
SPACE_2 = 2
SPACE_3 = 3
SPACE_4 = 4
SPACE_6 = 6

SPACING: dict[str, int] = {
    "space-0": SPACE_0,
    "space-1": SPACE_1,
    "space-2": SPACE_2,
    "space-3": SPACE_3,
    "space-4": SPACE_4,
    "space-6": SPACE_6,
}

PANEL_GUTTER = SPACE_2
CARD_PAD_X = SPACE_2
CARD_PAD_Y = SPACE_1


def css() -> dict[str, str]:
    """Spacing tokens as CSS variables, so no gap number sits in a widget."""
    return {name: str(value) for name, value in SPACING.items()}
