"""The lane status line for the lab: it lists the queue count and the job that
is running, and when the line is too wide it cuts the job name rather than the
count."""

from __future__ import annotations

from .lane import LaneState


def lane_line(state: LaneState, width: int = 80) -> str:
    """One line of the lab's status: the queue count, then the running job."""
    if not state.total:
        return ""
    head = f"queue {state.finished}/{state.total}"
    if not state.running:
        # The queue count alone is never cut; a line too wide stays as it is.
        return head
    marker = "  running "
    full = f"{head}{marker}{state.running}"
    if len(full) <= width:
        return full
    if len(head) > width:
        return head
    # Too wide: cut the running name, never the count, and mark the cut with
    # three dots.  When even the dots do not fit, keep the count and drop the
    # name rather than cut the count.
    room = width - len(head) - len(marker)
    if room < 3:
        return head
    return f"{head}{marker}{state.running[: room - 3]}..."


__all__ = ["lane_line"]
