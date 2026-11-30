"""Test-wide fakes: no hardware sensor and no live server is touched.

The live pages mount without arguments, so the sampler and the server service
are replaced through their install hooks before any page is built.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from strata_lab.services import sensors, server  # noqa: E402


def fake_sampler() -> sensors.HeatSampler:
    return sensors.HeatSampler(
        run=lambda argv, timeout: (-1, "", "missing"),
        which=lambda name: None,
        cpu_reader=lambda: (None, "no counter in tests"),
        mem_reader=lambda: (None, None, "no counter in tests"),
        counts=lambda: (None, None),
        clock=lambda: 0.0,
    )


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch: pytest.MonkeyPatch):
    """Replace the sensor sampler and clear the shared server before each test."""
    monkeypatch.setattr(sensors, "_SAMPLER", fake_sampler())
    monkeypatch.setattr(server, "_SERVICE", None)
    yield
    sensors.reset_sampler()
    server.reset_service()
