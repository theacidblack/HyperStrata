"""The perf harness itself, on the reference rig only.

These are skeletons: they prove the harness measures and samples, not that a
page is fast.  A real page test passes the page's own key action to measure().
"""

from __future__ import annotations

import os

import pytest

from support.perf import (
    KEY_BUDGET_MS,
    assert_max_budget,
    measure,
    require_reference_rig,
    soak,
)


@pytest.mark.slow
def test_key_latency_skeleton() -> None:
    require_reference_rig()
    latency = measure(lambda: sum(range(100)), presses=100)
    assert latency.count == 100
    assert_max_budget(latency, KEY_BUDGET_MS)


@pytest.mark.slow
def test_soak_skeleton() -> None:
    require_reference_rig()
    if os.environ.get("HYPER_PERF_SOAK") != "1":
        pytest.skip("soak skeleton: set HYPER_PERF_SOAK=1 to run the one-hour window")
    seconds = float(os.environ.get("HYPER_PERF_SOAK_SECONDS", "3600"))
    report = soak(lambda: None, seconds=seconds, interval=0.05)
    assert report.samples, "the soak took no sample"
    # Exact, not a tolerance: an idle step must not leave a thread behind.
    assert report.thread_growth <= 0, report.summary()
