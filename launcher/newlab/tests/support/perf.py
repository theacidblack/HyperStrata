"""A small perf harness: key latency and a soak skeleton.

The budgets are design.md 12.1's targets, measured on the reference rig
(Ryzen 7 6800H, 16 threads).  This module invents no number: a constant here is
a target copied from that table, and a run that is not on the reference rig is
skipped with a printed reason.

    latency = measure(lambda: page.action_key_x(), presses=100)
    assert_max_budget(latency, KEY_BUDGET_MS)

A soak collects samples; it asserts only what is exact (the thread count does
not grow).  Memory is reported, not asserted, until a documented tolerance
exists.
"""

from __future__ import annotations

import gc
import os
import platform
import threading
import time
import tracemalloc
from dataclasses import dataclass, field

#: design.md 12.1: key to visible response, one frame.
KEY_BUDGET_MS = 16.0
#: design.md 12.1: UI-thread work per 1 s tick.
TICK_BUDGET_MS = 5.0
#: design.md 12.1: first frame of a page, warm cache.
FIRST_FRAME_BUDGET_MS = 50.0
#: design.md 12.7: the soak is one hour.
SOAK_SECONDS = 3600.0


def reference_rig() -> bool:
    """True on the reference rig. ``HYPER_PERF_RIG=1`` forces it, ``=0`` refuses it."""
    forced = os.environ.get("HYPER_PERF_RIG")
    if forced == "1":
        return True
    if forced == "0":
        return False
    text = " ".join(
        (
            platform.processor(),
            os.environ.get("PROCESSOR_IDENTIFIER", ""),
            platform.node(),
        )
    ).upper()
    return "6800H" in text


def require_reference_rig() -> None:
    """Skip the calling test off the reference rig, with the reason printed."""
    import pytest

    if not reference_rig():
        pytest.skip(
            "perf harness: not the reference rig (Ryzen 7 6800H, 16 threads); "
            "set HYPER_PERF_RIG=1 to force it"
        )


@dataclass
class Latency:
    """The samples of one measured call, in milliseconds."""

    samples_ms: list[float] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.samples_ms)

    @property
    def median_ms(self) -> float:
        return sorted(self.samples_ms)[self.count // 2] if self.count else 0.0

    @property
    def max_ms(self) -> float:
        return max(self.samples_ms) if self.samples_ms else 0.0

    def summary(self) -> str:
        return f"n={self.count} median={self.median_ms:.2f} ms max={self.max_ms:.2f} ms"


def measure(call, *, presses: int = 100, warmup: int = 5, clock=time.perf_counter) -> Latency:
    """Time ``call`` ``presses`` times after ``warmup`` untimed calls."""
    for _ in range(warmup):
        call()
    latency = Latency()
    for _ in range(presses):
        started = clock()
        call()
        latency.samples_ms.append((clock() - started) * 1000.0)
    return latency


def assert_max_budget(latency: Latency, budget_ms: float) -> None:
    """The strict gate: every press is inside the budget, not a percentile of it."""
    assert latency.count, "no samples: measure() was given no presses"
    assert latency.max_ms <= budget_ms, (
        f"{latency.summary()} exceeds the {budget_ms:g} ms budget"
    )


@dataclass
class SoakSample:
    at: float
    traced_bytes: int
    threads: int


@dataclass
class SoakReport:
    samples: list[SoakSample] = field(default_factory=list)

    @property
    def first(self) -> SoakSample | None:
        return self.samples[0] if self.samples else None

    @property
    def last(self) -> SoakSample | None:
        return self.samples[-1] if self.samples else None

    @property
    def thread_growth(self) -> int:
        if not self.samples:
            return 0
        return self.last.threads - self.first.threads

    @property
    def memory_growth_bytes(self) -> int:
        if not self.samples:
            return 0
        return self.last.traced_bytes - self.first.traced_bytes

    def summary(self) -> str:
        return (
            f"samples={len(self.samples)} thread_growth={self.thread_growth} "
            f"memory_growth={self.memory_growth_bytes} bytes"
        )


def soak(
    step,
    *,
    seconds: float = SOAK_SECONDS,
    interval: float = 1.0,
    clock=time.monotonic,
    sleep=time.sleep,
) -> SoakReport:
    """Run ``step`` for ``seconds``, sampling traced memory and the thread count.

    ``step`` is one idle tick of the thing under test.  The caller keeps the rig
    for the whole window; nothing here asserts a wall-clock budget.
    """
    report = SoakReport()
    tracemalloc.start()
    started = clock()
    try:
        while clock() - started < seconds:
            step()
            gc.collect()
            current, _peak = tracemalloc.get_traced_memory()
            report.samples.append(
                SoakSample(clock() - started, current, threading.active_count())
            )
            sleep(interval)
    finally:
        tracemalloc.stop()
    return report


__all__ = [
    "FIRST_FRAME_BUDGET_MS",
    "KEY_BUDGET_MS",
    "Latency",
    "SOAK_SECONDS",
    "SoakReport",
    "SoakSample",
    "TICK_BUDGET_MS",
    "assert_max_budget",
    "measure",
    "reference_rig",
    "require_reference_rig",
    "soak",
]
