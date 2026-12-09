"""Width and height classes. DESIGN_SYSTEM.md section 6."""

from __future__ import annotations

from dataclasses import dataclass

MIN_COLUMNS = 80
MIN_ROWS = 24


@dataclass(frozen=True)
class WidthClass:
    name: str
    min_columns: int
    max_columns: int | None
    rail: int
    panels: int
    gutter: int
    glyph_rail: bool = False


WIDTH_CLASSES: tuple[WidthClass, ...] = (
    WidthClass("compact", 0, 99, 4, 1, 1, glyph_rail=True),
    WidthClass("regular", 100, 159, 20, 2, 2),
    WidthClass("wide", 160, 219, 22, 3, 2),
    WidthClass("ultra", 220, None, 24, 4, 2),
)


@dataclass(frozen=True)
class HeightClass:
    name: str
    min_rows: int
    max_rows: int | None


HEIGHT_CLASSES: tuple[HeightClass, ...] = (
    HeightClass("short", 0, 29),
    HeightClass("normal", 30, 59),
    HeightClass("tall", 60, None),
)

WIDTH_NAMES = tuple(item.name for item in WIDTH_CLASSES)
HEIGHT_NAMES = tuple(item.name for item in HEIGHT_CLASSES)

#: Footer rows per height class: the shell chrome grows with the window so a
#: short terminal shows two rows, a normal one four and a tall one six.
FOOTER_ROWS: dict[str, int] = {"short": 2, "normal": 4, "tall": 6}

# The sizes the lab is verified at (owner order 2026-12-01).  Every page must
# render without a clipped value at each one.
SIZES: tuple[tuple[int, int], ...] = (
    (80, 24),
    (100, 30),
    (120, 36),
    (160, 48),
    (200, 50),
    (240, 70),
    (320, 90),
)


def width_class(columns: int) -> WidthClass:
    for item in WIDTH_CLASSES:
        if item.max_columns is None or columns <= item.max_columns:
            return item
    return WIDTH_CLASSES[-1]


def height_class(rows: int) -> HeightClass:
    for item in HEIGHT_CLASSES:
        if item.max_rows is None or rows <= item.max_rows:
            return item
    return HEIGHT_CLASSES[-1]


def is_supported(columns: int, rows: int) -> bool:
    return columns >= MIN_COLUMNS and rows >= MIN_ROWS


def panel_columns(columns: int) -> int:
    return width_class(columns).panels


def footer_rows(rows: int) -> int:
    """Rows the shell footer may use at this height."""
    return FOOTER_ROWS[height_class(rows).name]


def classes_for(columns: int, rows: int) -> list[str]:
    """Screen classes for one size; width and height classes are exclusive."""
    return [
        f"-{width_class(columns).name}",
        f"-{height_class(rows).name}",
    ]
