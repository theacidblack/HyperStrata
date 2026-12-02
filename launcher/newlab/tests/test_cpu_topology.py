"""CPU topology parsing, caps, defaults and the exact pin lists.

Every fixture is fake data; no OS call and no engine is made.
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


def test_caps_are_eighty_percent_and_leave_the_last_fifth() -> None:
    eight = windows_4c8t()  # four cores
    assert topo.core_cap(eight) == 2
    big = topo.parse_windows(
        [{"efficiency": 1, "threads": [index]} for index in range(16)],
        groups=1,
        logical=16,
    )
    assert topo.core_cap(big) == 12  # 80 percent of 16
    assert topo.thread_cap(big) == 12  # four logical processors stay
    assert topo.core_cap(linux_48c96t()) == 38
    assert topo.thread_cap(linux_48c96t()) == 92


def test_default_and_auto_take_the_last_cores_up_to_eight() -> None:
    topology = topo.parse_windows(
        [{"efficiency": 1, "threads": [index * 2, index * 2 + 1]} for index in range(16)],
        groups=1,
        logical=32,
    )
    assert topo.default_cores(topology) == (8, 9, 10, 11, 12, 13, 14, 15)
    selection = topo.resolve_selection(topology, "auto")
    assert selection.cores == (8, 9, 10, 11, 12, 13, 14, 15)
    assert selection.flags == ("--cpu-cores", "8,9,10,11,12,13,14,15")


def test_all_mode_stays_inside_the_cap() -> None:
    topology = linux_48c96t()
    selection = topo.resolve_selection(topology, "all")
    assert len(selection.cores) == 38
    assert selection.cores == tuple(range(38))


def test_fixed_cores_are_used_exactly_and_saved_order_is_not_trusted() -> None:
    topology = windows_4c8t()
    selection = topo.resolve_selection(topology, "cores", (3, 2))
    assert selection.cores == (2, 3)
    assert selection.threads == (4, 6)
    assert selection.flags == ("--cpu-cores", "2,3")


def test_fixed_threads_are_absolute_ids_and_capped() -> None:
    topology = windows_4c8t()
    selection = topo.resolve_selection(topology, "threads", (), (2, 3))
    assert selection.threads == (2, 3)
    assert selection.cores == (1,)
    assert selection.flags == ("--cpu-threads", "2,3")
    too_many = topo.resolve_selection(topology, "threads", (), (0, 1, 2, 3))
    assert len(too_many.threads) <= 4


def test_parse_cpu_list_reads_ranges() -> None:
    assert topo.parse_cpu_list("0-2,4,6-7") == (0, 1, 2, 4, 6, 7)
    assert topo.parse_cpu_list("") == ()


def test_unknown_mode_falls_back_to_auto() -> None:
    assert topo.normalize_mode("nonsense") == "auto"
    assert topo.resolve_selection(windows_4c8t(), "nonsense").mode == "auto"


def eight_cores_16_threads() -> topo.Topology:
    return topo.parse_windows(
        [{"efficiency": 1, "threads": [index * 2, index * 2 + 1]} for index in range(8)],
        groups=1,
        logical=16,
    )


def test_a_pin_on_a_system_core_is_replaced_by_the_last_cores() -> None:
    topology = eight_cores_16_threads()
    # The saved choice tonight: the first six cores, core 0 among them.
    assert topo.repair_pin(topology, "cores", (0, 1, 2, 3, 4, 5)) == ((2, 3, 4, 5, 6, 7), "cores")
    # The same cores named as logical processors, which is what the run config held.
    assert topo.repair_pin(topology, "threads", (0, 2, 4, 6, 8, 10)) == ((2, 3, 4, 5, 6, 7), "cores")


def test_a_pin_clear_of_the_system_cores_is_kept_as_it_is() -> None:
    topology = eight_cores_16_threads()
    assert topo.repair_pin(topology, "cores", (2, 3)) == ((2, 3), "cores")
    assert topo.repair_pin(topology, "threads", (4, 6)) == ((4, 6), "threads")
    assert topo.repair_pin(topology, "auto", ()) == ((), "auto")


def test_a_two_core_cpu_has_no_core_to_reserve() -> None:
    topology = topo.parse_windows(
        [{"efficiency": 1, "threads": [0, 1]}, {"efficiency": 1, "threads": [2, 3]}],
        groups=1,
        logical=4,
    )
    assert topo.system_cores(topology) == 0
    assert topo.repair_pin(topology, "cores", (0, 1)) == ((0, 1), "cores")

