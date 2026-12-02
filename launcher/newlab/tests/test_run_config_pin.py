"""The engine's pin flag comes from the saved Settings choice, never from core 0.

The record run (170-180 t/s answers on 11-30) pinned ``--cpu-cores 2,3,4,5,6,7``:
the last six cores, with the two lowest left to the system.  A saved choice that
takes a system core must not reach the engine command line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import cpu_topology as topo  # noqa: E402
from hyperlab.services import runconfig  # noqa: E402


class FakeLab:
    def __init__(self, settings_file: Path) -> None:
        self.settings_file = settings_file


def eight_cores_16_threads() -> topo.Topology:
    return topo.parse_windows(
        [{"efficiency": 1, "threads": [index * 2, index * 2 + 1]} for index in range(8)],
        groups=1,
        logical=16,
    )


def write_settings(tmp_path: Path, payload: dict) -> FakeLab:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return FakeLab(path)


def test_the_saved_threads_choice_reaches_the_engine_as_the_last_six_cores(
    tmp_path: Path, monkeypatch
) -> None:
    lab = write_settings(tmp_path, {"mode": "threads", "threads": [0, 2, 4, 6, 8, 10], "cores": [0, 1, 2, 3, 4, 5]})
    monkeypatch.setattr(runconfig.cpu_topology, "read_topology", eight_cores_16_threads)

    pin, threads_mode = runconfig._pin(lab)

    assert pin == [2, 3, 4, 5, 6, 7]
    assert threads_mode is False


def test_a_saved_choice_already_off_the_system_cores_is_unchanged(
    tmp_path: Path, monkeypatch
) -> None:
    lab = write_settings(tmp_path, {"mode": "threads", "threads": [4, 6, 8], "cores": []})
    monkeypatch.setattr(runconfig.cpu_topology, "read_topology", eight_cores_16_threads)

    pin, threads_mode = runconfig._pin(lab)

    assert pin == [4, 6, 8]
    assert threads_mode is True


def test_an_unreadable_topology_keeps_the_saved_choice(tmp_path: Path, monkeypatch) -> None:
    lab = write_settings(tmp_path, {"mode": "cores", "cores": [0, 1], "threads": []})

    def boom() -> topo.Topology:
        raise OSError("no layout")

    monkeypatch.setattr(runconfig.cpu_topology, "read_topology", boom)

    assert runconfig._pin(lab) == ([0, 1], False)
