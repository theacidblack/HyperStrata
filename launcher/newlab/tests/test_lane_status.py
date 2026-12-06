"""The lane status line names the queue and the job, and never cuts the count."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services.lane import LaneState  # noqa: E402
from hyperlab.services.lane_status import lane_line  # noqa: E402


def test_nothing_queued_is_an_empty_line() -> None:
    assert lane_line(LaneState()) == ""


def test_finished_and_total_are_the_queue() -> None:
    assert lane_line(LaneState(finished=2, total=7)) == "queue 2/7"


def test_the_running_job_is_named() -> None:
    state = LaneState(running="start model", finished=1, total=3)
    assert lane_line(state) == "queue 1/3  running start model"


def test_a_narrow_width_cuts_the_name_not_the_count() -> None:
    state = LaneState(running="a very long job name", finished=1, total=3)
    line = lane_line(state, width=24)
    assert line.startswith("queue 1/3"), "the queue count is never cut"
    assert len(line) <= 24, "the line fits the width"
    assert line.endswith("..."), "the cut name ends with three dots"
