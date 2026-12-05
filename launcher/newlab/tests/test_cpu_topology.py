"""CPU topology reading: shapes, classes, counts and the read-only facts.

Every fixture is fake data; no OS call and no engine is made.  The pin itself
is a logical mask and is tested in ``test_pin_selection.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import cpu_topology as topo  # noqa: E402


def windows_4c8t() -> topo.Topology:
    return topo.parse_windows(
        [
            {"efficiency": 1, "threads": [0, 1]},
            {"efficiency": 1, "threads": [2, 3]},
            {"efficiency": 1, "threads": [4, 5]},
            {"efficiency": 1, "threads": [6, 7]},
        ],
        groups=1,
        logical=8,
    )


def windows_hybrid() -> topo.Topology:
    return topo.parse_windows(
        [
            {"efficiency": 2, "threads": [0, 1]},
            {"efficiency": 2, "threads": [2, 3]},
            {"efficiency": 1, "threads": [4]},
            {"efficiency": 1, "threads": [5]},
        ],
        groups=1,
        logical=6,
    )


def linux_48c96t() -> topo.Topology:
    records = [
        {"cpu": cpu, "core_id": cpu // 2, "package": 0, "capacity": 1000}
        for cpu in range(96)
    ]
    return topo.parse_linux(records, allowed=range(96))


def test_windows_shape_reads_cores_siblings_and_classes() -> None:
    topology = windows_4c8t()
    assert topology.core_count == 4
    assert topology.thread_count == 8
    assert [core.threads for core in topology.cores] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert topology.describe_classes() == "? 4"  # one class: never called P
    assert topology.pinning_available


def test_windows_hybrid_marks_performance_and_efficiency() -> None:
    topology = windows_hybrid()
    assert [core.kind for core in topology.cores] == ["P", "P", "E", "E"]
    assert topology.hybrid
    assert topology.describe_classes() == "P 2, E 2"


def test_windows_groups_above_one_group_refuse_pinning_in_one_sentence() -> None:
    entries = [
        {"efficiency": 1, "groups": [{"group": 0, "threads": [0, 1]}]},
        {"efficiency": 1, "groups": [{"group": 1, "threads": [64, 65]}]},
    ]
    topology = topo.parse_windows(entries, groups=2, logical=128)
    assert topology.core_count == 2
    assert topology.pinning_available is False
    assert "\n" not in topology.pinning_reason
    assert "more than 64 logical processors" in topology.pinning_reason
    assert topology.pinning_reason.endswith("stays off")


def test_linux_shape_folds_siblings() -> None:
    topology = linux_48c96t()
    assert topology.core_count == 48
    assert topology.thread_count == 96
    assert topology.cores[0].threads == (0, 1)
    assert topology.pinning_available


def test_linux_capacity_gives_the_two_classes() -> None:
    records = [
        {"cpu": 0, "core_id": 0, "package": 0, "capacity": 1024},
        {"cpu": 1, "core_id": 1, "package": 0, "capacity": 1024},
        {"cpu": 2, "core_id": 2, "package": 0, "capacity": 512},
        {"cpu": 3, "core_id": 3, "package": 0, "capacity": 512},
    ]
    topology = topo.parse_linux(records)
    assert [core.kind for core in topology.cores] == ["P", "P", "E", "E"]


def test_linux_with_no_records_is_a_sentence_not_a_traceback() -> None:
    topology = topo.parse_linux([])
    assert topology.pinning_available is False
    assert "\n" not in topology.pinning_reason
    assert "stays off" in topology.pinning_reason


def test_parse_cpu_list_reads_ranges() -> None:
    assert topo.parse_cpu_list("0-2,4,6-7") == (0, 1, 2, 4, 6, 7)
    assert topo.parse_cpu_list("") == ()


def test_the_core_to_thread_fact_is_kept_for_settings() -> None:
    topology = windows_4c8t()
    assert topology.core_for_thread(5) == 2
    assert topology.primary_for(2) == 4
    assert topology.threads_of((1, 3)) == (2, 6)
