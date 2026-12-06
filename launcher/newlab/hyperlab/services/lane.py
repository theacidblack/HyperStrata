"""One execution lane apart from the UI thread.

A pressed key does not run its work where it was pressed.  It becomes a job,
the job joins the end of a queue, and the lane runs it one at a time.  The UI
keeps painting and can queue more work while the lane is busy.

The lane is the lab's load balancer:

- A job with the same key replaces the pending one.  The newest request wins.
- A higher priority runs first; equal priorities keep their order.
- A job that raises is recorded as a failed result.  The lane continues.
- Nothing runs on the caller's thread, and no job failure reaches the UI as an
  exception.

The callbacks run on the lane thread.  The app passes callbacks that post to
the UI thread.
"""

from __future__ import annotations

import heapq
import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class JobResult:
    """What one job produced: a value, or a named error."""

    job_id: int
    name: str
    key: str | None
    ok: bool
    value: Any = None
    error: str = ""


@dataclass(frozen=True)
class LaneState:
    """A copy of the lane, safe to read from the UI thread."""

    running: str | None = None
    pending: tuple[str, ...] = ()
    finished: int = 0
    failed: int = 0
    total: int = 0

    @property
    def remaining(self) -> int:
        return len(self.pending) + (1 if self.running else 0)

    def label(self) -> str:
        """The line under the tabs: how much of the queued work is done."""
        if not self.total:
            return ""
        head = f"queue {self.finished}/{self.total}"
        if self.running:
            return f"{head}  running {self.running}"
        return head


@dataclass(order=True)
class _Job:
    # Negated priority: heapq is a min-heap, and the higher priority runs first.
    order: int
    seq: int
    name: str = field(compare=False)
    key: str | None = field(compare=False)
    work: Callable[[], Any] = field(compare=False)
    on_done: Callable[[JobResult], None] | None = field(compare=False)
    job_id: int = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


class ExecutionLane:
    """One worker thread, one ordered queue, no exception escapes."""

    def __init__(
        self,
        *,
        on_change: Callable[[LaneState], None] | None = None,
        on_result: Callable[[JobResult], None] | None = None,
        name: str = "hyperlab-lane",
    ) -> None:
        self._cond = threading.Condition()
        self._heap: list[_Job] = []
        self._seq = itertools.count()
        self._ids = itertools.count(1)
        self._pending_by_key: dict[str, _Job] = {}
        self._running: _Job | None = None
        self._finished = 0
        self._failed = 0
        self._total = 0
        self._closed = False
        self._thread: threading.Thread | None = None
        self._name = name
        self._on_change = on_change
        self._on_result = on_result

    # --- from the UI thread --------------------------------------------
    def submit(
        self,
        name: str,
        work: Callable[[], Any],
        *,
        key: str | None = None,
        priority: int = 0,
        on_done: Callable[[JobResult], None] | None = None,
    ) -> int:
        """Queue one job and return its id.  Never runs it here."""
        with self._cond:
            if self._closed:
                raise RuntimeError("the execution lane is closed")
            if key is not None:
                old = self._pending_by_key.get(key)
                if old is not None:
                    old.cancelled = True
            job = _Job(
                -priority,
                next(self._seq),
                name,
                key,
                work,
                on_done,
                next(self._ids),
            )
            heapq.heappush(self._heap, job)
            if key is not None:
                self._pending_by_key[key] = job
            self._total += 1
            self._ensure_thread()
            self._cond.notify()
            state = self._state()
        self._changed(state)
        return job.job_id

    def cancel(self, key: str) -> bool:
        """Drop one pending job by key.  A running job is not stopped."""
        with self._cond:
            job = self._pending_by_key.pop(key, None)
            if job is None:
                return False
            job.cancelled = True
            state = self._state()
        self._changed(state)
        return True

    def state(self) -> LaneState:
        with self._cond:
            return self._state()

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until the queue is empty.  For tests and for a clean close."""
        deadline = None if timeout is None else _now() + timeout
        with self._cond:
            while self._running is not None or self._live_pending():
                left = None if deadline is None else deadline - _now()
                if left is not None and left <= 0:
                    return False
                self._cond.wait(left)
            return True

    def close(self, *, drain: bool = True, timeout: float | None = None) -> None:
        """End the lane.  Drain runs the queue first; otherwise it is dropped."""
        if drain:
            self.wait_idle(timeout)
        with self._cond:
            self._closed = True
            if not drain:
                for job in self._heap:
                    job.cancelled = True
                self._heap.clear()
                self._pending_by_key.clear()
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    # --- the lane thread ----------------------------------------------
    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not self._live_pending():
                    self._cond.wait()
                if self._closed:
                    return
                job = heapq.heappop(self._heap)
                while job.cancelled:
                    job = heapq.heappop(self._heap)
                if job.key is not None and self._pending_by_key.get(job.key) is job:
                    del self._pending_by_key[job.key]
                self._running = job
                state = self._state()
            self._changed(state)

            result = self._execute(job)

            with self._cond:
                self._running = None
                if result.ok:
                    self._finished += 1
                else:
                    self._failed += 1
                state = self._state()
                self._cond.notify_all()
            self._changed(state)
            if job.on_done is not None:
                _guard(job.on_done, result)
            if self._on_result is not None:
                _guard(self._on_result, result)

    def _execute(self, job: _Job) -> JobResult:
        try:
            return JobResult(job.job_id, job.name, job.key, True, job.work())
        except Exception as exc:  # noqa: BLE001 - one job never ends the lane
            return JobResult(
                job.job_id,
                job.name,
                job.key,
                False,
                None,
                f"{type(exc).__name__}: {exc}",
            )

    # --- internals (the lock is held) ----------------------------------
    def _live_pending(self) -> bool:
        return any(not job.cancelled for job in self._heap)

    def _state(self) -> LaneState:
        pending = tuple(
            job.name for job in sorted(self._heap) if not job.cancelled
        )
        return LaneState(
            running=self._running.name if self._running is not None else None,
            pending=pending,
            finished=self._finished,
            failed=self._failed,
            total=self._total,
        )

    def _changed(self, state: LaneState) -> None:
        if self._on_change is not None:
            _guard(self._on_change, state)


def _guard(callback: Callable[[Any], None], value: Any) -> None:
    try:
        callback(value)
    except Exception:  # noqa: BLE001 - a listener never breaks the lane
        pass


def _now() -> float:
    import time

    return time.monotonic()


__all__ = ["ExecutionLane", "JobResult", "LaneState"]
