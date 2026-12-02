"""First-run screens: the boot card, the checklist and the pushed-page wrapper.

The boot card runs only for an interactive start; a headless run never sees it.
"""

from .boot import BootScreen, block_rows
from .host import PageScreen
from .page import OnboardingScreen, mark_seen, marker_path, seen, should_show
from .steps import OnboardStep, all_done, onboard_steps

__all__ = [
    "BootScreen",
    "OnboardStep",
    "OnboardingScreen",
    "PageScreen",
    "all_done",
    "block_rows",
    "mark_seen",
    "marker_path",
    "onboard_steps",
    "seen",
    "should_show",
]
