"""One modal rule, one place.  Every dialog box is the same rectangle.

Width is ``min(90%, 72)``, height is ``min(80%, content)``, and the box never
shrinks below 40x8.  The body scrolls inside it and the actions sit outside
that scroll, so a long question can never push its buttons off the screen.
"""

from __future__ import annotations

#: The rule, as numbers a test can assert without parsing CSS.
MODAL_MAX_WIDTH = 72
MODAL_MAX_HEIGHT_PERCENT = 80
MODAL_MIN_WIDTH = 40
MODAL_MIN_HEIGHT = 8


def modal_css(screen: str, box: str, *, fill_height: bool = False) -> str:
    """The shared modal rectangle for one screen and its box class.

    ``fill_height`` is for a box whose content is always taller than the
    screen (the key help): it takes 80% directly instead of shrinking to its
    content, so an inner ``1fr`` scroll area has a height to resolve against.
    """
    height = "80%" if fill_height else "auto"
    return f"""
    {screen} {{
        align: center middle;
        background: $surface 80%;
    }}
    {screen} {box} {{
        width: 90%;
        max-width: {MODAL_MAX_WIDTH};
        min-width: {MODAL_MIN_WIDTH};
        height: {height};
        max-height: {MODAL_MAX_HEIGHT_PERCENT}%;
        min-height: {MODAL_MIN_HEIGHT};
        background: $surface-container-high;
        border: $shape-hard $outline;
        padding: $space-2 $space-3;
    }}
    """


__all__ = [
    "MODAL_MAX_HEIGHT_PERCENT",
    "MODAL_MAX_WIDTH",
    "MODAL_MIN_HEIGHT",
    "MODAL_MIN_WIDTH",
    "modal_css",
]
