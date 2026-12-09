"""Keep the lab's own UI thread off the cores the engine uses.

The engine runs on the upper physical cores (the lab writes its pin from
Settings), and the two lowest cores stay for the owner, the OS and the lab.
Windows schedules freely unless a process asks, so the UI thread can land on a
core a 6-thread engine is saturating.

Only the UI thread is pinned, never the process: a child inherits the process
mask, and the server child must keep the whole mask so the engine's own
``--cpu-threads`` pin is still inside it.  A thread mask is not inherited.

Set ``HYPERLAB_NO_PIN=1`` to leave the scheduler alone.  Nothing here raises:
an unreadable topology, a host without CPU pinning or a refused mask simply
leaves the thread as it was, and the caller is told once why.
"""

from __future__ import annotations

import os

from .. import platform
from . import cpu_topology

# The physical cores kept for the owner, the OS and the lab.
UI_CORES = 2


def ui_thread_mask(topology: cpu_topology.Topology) -> list[int]:
    """The logical processors for the UI thread: the lowest reserved cores.

    Empty when the machine is too small to reserve anything: with two cores or
    fewer there is no separation to make, so the scheduler keeps the thread.
    """
    if topology.core_count < 3:
        return []
    count = min(UI_CORES, topology.core_count - 1)
    return sorted({thread for core in topology.cores[:count] for thread in core.threads})


def _set_thread_mask(mask: list[int], set_affinity=None) -> bool:
    """Pin the calling thread only.  True when the system accepted it."""
    if platform.is_windows():
        import ctypes

        bits = 0
        for cpu in mask:
            bits |= 1 << int(cpu)
        kernel32 = ctypes.windll.kernel32
        return bool(kernel32.SetThreadAffinityMask(kernel32.GetCurrentThread(), ctypes.c_size_t(bits)))
    setter = set_affinity or getattr(os, "sched_setaffinity", None)
    if setter is None:                      # a POSIX host without CPU sets, such as macOS
        return False
    setter(0, set(mask))
    return True


def pin_ui_thread(
    topology: cpu_topology.Topology | None = None,
    set_mask=None,
    say=None,
) -> bool:
    """Pin this thread to the reserved cores.  False when it was left alone.

    ``say`` gets the one sentence when pinning is not possible on this host, so
    the reason is shown once instead of a silent failure.
    """
    if os.environ.get("HYPERLAB_NO_PIN"):
        return False
    if not platform.pinning_available():
        if say is not None:
            say(platform.pinning_reason())
        return False
    try:
        topo = topology if topology is not None else cpu_topology.read_topology()
    except Exception:  # noqa: BLE001 - an unreadable layout is not a failed lab
        return False
    mask = ui_thread_mask(topo)
    if not mask:
        return False
    setter = set_mask or _set_thread_mask
    try:
        return bool(setter(mask))
    except Exception:  # noqa: BLE001 - a refused pin leaves the thread free
        return False


__all__ = ["UI_CORES", "pin_ui_thread", "ui_thread_mask"]
