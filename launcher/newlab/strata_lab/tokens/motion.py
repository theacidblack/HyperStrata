"""Motion and timer constants. DESIGN_SYSTEM.md section 7.

No periodic timer is shorter than one second.
"""

from __future__ import annotations

HIGHLIGHT_SECONDS = 0.12
RESIZE_DEBOUNCE_SECONDS = 0.15
REFRESH_SECONDS = 1.0
EASING = "in_out_cubic"

# Hard floor from the performance rules.
MIN_REFRESH_SECONDS = 1.0
