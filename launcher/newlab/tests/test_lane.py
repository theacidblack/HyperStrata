"""The execution lane runs work apart from the UI, in order, and never dies."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services.lane import ExecutionLane, LaneState  # noqa: E402


def test_jobs_run_in_order_off_the_caller_thread() -> None:
    seen: list[tuple[int, bool]] = []
    caller = threading.current_thread()

    def work(number: int):
        return lambda: seen.append((number, threading.current_thread() is not caller))

    lane = ExecutionLane()
    try:
        for number in range(3):
            lane.submit(f"job{number}", work(number))
        assert lane.wait_idle(5) is True
        assert [number for number, _ in seen] == [0, 1, 2]
        assert all(off for _, off in seen), "no job runs on the thread that queued it"
    finally:
        lane.close()


def test_one_key_keeps_only_the_newest_request() -> None:
    started = threading.Event()
    gate = threading.Event()
    ran: list[str] = []
    lane = ExecutionLane()
    try:
        lane.submit("block", lambda: (started.set(), gate.wait(5)), key="block")
        assert started.wait(5)
        lane.submit("old", lambda: ran.append("old"), key="load")
        lane.submit("new", lambda: ran.append("new"), key="load")
        gate.set()
        assert lane.wait_idle(5)
        assert ran == ["new"], "the superseded request never runs"
    finally:
        gate.set()
        lane.close()


def test_a_higher_priority_goes_first() -> None:
    started = threading.Event()
    gate = threading.Event()
    order: list[str] = []
    lane = ExecutionLane()
    try:
        lane.submit("block", lambda: (started.set(), gate.wait(5)))
        assert started.wait(5)
        lane.submit("low", lambda: order.append("low"), priority=0)
        lane.submit("high", lambda: order.append("high"), priority=5)
        gate.set()
        assert lane.wait_idle(5)
        assert order == ["high", "low"]
    finally:
        gate.set()
        lane.close()


def test_a_failed_job_is_recorded_and_the_lane_continues() -> None:
    results = []
    lane = ExecutionLane(on_result=results.append)
    try:
        lane.submit("bad", lambda: 1 / 0)
        lane.submit("good", lambda: 42)
        assert lane.wait_idle(5)
        state = lane.state()
        assert state.failed == 1
        assert state.finished == 1
        assert state.total == 2
        assert results[0].ok is False and "ZeroDivisionError" in results[0].error
        assert results[1].ok is True and results[1].value == 42
    finally:
        lane.close()


def test_a_pending_job_can_be_cancelled() -> None:
    started = threading.Event()
    gate = threading.Event()
    ran: list[str] = []
    lane = ExecutionLane()
    try:
        lane.submit("block", lambda: (started.set(), gate.wait(5)))
        assert started.wait(5)
        lane.submit("drop", lambda: ran.append("drop"), key="drop")
        assert lane.cancel("drop") is True
        assert lane.cancel("drop") is False
        gate.set()
        assert lane.wait_idle(5)
        assert ran == []
    finally:
        gate.set()
        lane.close()


def test_the_label_reads_the_queue() -> None:
    assert LaneState().label() == ""
    busy = LaneState(running="start model", pending=("stop", "build"), finished=1, total=4)
    assert busy.label() == "queue 1/4  running start model"
    assert busy.remaining == 3
    idle = LaneState(finished=7, total=7)
    assert idle.label() == "queue 7/7"
