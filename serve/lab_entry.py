"""The lab entry a runtime message names, chosen by this host.

The server prints advice that sends the user back to the lab.  The entry is
``hyper_lab.bat`` on Windows, ``hyper_lab.command`` on macOS and
``hyper_lab.sh`` on Linux, so one function answers it and no message carries a
Windows name on Linux or a shell name on a Mac.
"""
from __future__ import annotations

import os
import sys


def is_macos() -> bool:
    return sys.platform == "darwin"


def lab_entry() -> str:
    """The lab entry for this host."""
    if os.name == "nt":
        return "hyper_lab.bat"
    if is_macos():
        return "hyper_lab.command"
    return "hyper_lab.sh"


__all__ = ["is_macos", "lab_entry"]
