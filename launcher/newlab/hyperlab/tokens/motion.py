"""Motion and timer constants. DESIGN_SYSTEM.md section 7.

No periodic timer is shorter than one second.  One short highlight may mark a
value or a state that just changed, and it never blocks input.
"""

from __future__ import annotations

HIGHLIGHT_SECONDS = 0.12
CHANGE_SECONDS = HIGHLIGHT_SECONDS
RESIZE_DEBOUNCE_SECONDS = 0.15
REFRESH_SECONDS = 1.0
EASING = "in_out_cubic"

# Hard floor from the performance rules.
MIN_REFRESH_SECONDS = 1.0

# The one transition a state cell may use: background and colour, 120 ms.
STATE_TRANSITION = f"background {int(CHANGE_SECONDS * 1000)}ms {EASING}, " \
    f"color {int(CHANGE_SECONDS * 1000)}ms {EASING}"


def css() -> dict[str, str]:
    """Motion tokens as CSS variables, so no duration sits in a widget."""
    return {
        "motion-highlight": f"{int(HIGHLIGHT_SECONDS * 1000)}ms",
        "motion-change": f"{int(CHANGE_SECONDS * 1000)}ms",
        "motion-easing": EASING,
    }


__all__ = [
    "CHANGE_SECONDS",
    "EASING",
    "HIGHLIGHT_SECONDS",
    "MIN_REFRESH_SECONDS",
    "REFRESH_SECONDS",
    "RESIZE_DEBOUNCE_SECONDS",
    "STATE_TRANSITION",
    "css",
]
