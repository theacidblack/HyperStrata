"""The lab entry a runtime message names, chosen by this host.

The server prints advice that sends the user back to the lab.  The entry is
``hyper_lab.bat`` on Windows and ``hyper_lab.sh`` on every other host, so one
function answers it and no message carries a Windows name on Linux.
"""
from __future__ import annotations

import os


def lab_entry() -> str:
    """The lab entry for this host: ``hyper_lab.bat`` or ``hyper_lab.sh``."""
    return "hyper_lab.bat" if os.name == "nt" else "hyper_lab.sh"


__all__ = ["lab_entry"]
