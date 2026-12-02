"""Shape roles. DESIGN_SYSTEM.md section 4."""

from __future__ import annotations

SHAPE_NONE = "none"
SHAPE_SOFT = "round"
SHAPE_HARD = "heavy"
SHAPE_PILL = "none"

SHAPES: dict[str, str] = {
    "shape-none": SHAPE_NONE,
    "shape-soft": SHAPE_SOFT,
    "shape-hard": SHAPE_HARD,
    "shape-pill": SHAPE_PILL,
}


def css() -> dict[str, str]:
    return dict(SHAPES)
