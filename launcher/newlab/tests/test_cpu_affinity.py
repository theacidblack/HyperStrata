"""The UI thread is kept on the reserved cores, and the process mask is not."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services.cpu_affinity import pin_ui_thread, ui_thread_mask  # noqa: E402
from hyperlab.services.cpu_topology import CoreInfo, Topology  # noqa: E402


def topology(cores: int, threads: int = 2) -> Topology:
    rows = tuple(
        CoreInfo(
            index=index,
            group=0,
            threads=tuple(index + offset * cores for offset in range(threads)),
        )
        for index in range(cores)
    )
    return Topology(
        cores=rows,
        logical=cores * threads,
        groups=1,
        source="test",
        pinning_available=True,
    )


def test_the_ui_gets_the_lowest_reserved_cores() -> None:
    """8 physical cores, 2 threads each: the UI takes cores 0-1, the engine the rest."""
    assert ui_thread_mask(topology(8)) == [0, 1, 8, 9]
    assert ui_thread_mask(topology(4, threads=1)) == [0, 1]


def test_a_small_machine_is_left_alone() -> None:
    """No separation is possible on one or two cores, so nothing is pinned."""
    assert ui_thread_mask(topology(2)) == []
    assert ui_thread_mask(topology(1)) == []
    assert pin_ui_thread(topology(2), set_mask=lambda mask: True) is False


def test_the_pin_sets_only_the_thread_mask_it_chose() -> None:
    seen: list[list[int]] = []

    def set_mask(mask: list[int]) -> bool:
        seen.append(mask)
        return True

    assert pin_ui_thread(topology(8), set_mask=set_mask) is True
    assert seen == [[0, 1, 8, 9]]


def test_a_refused_or_failing_mask_never_raises() -> None:
    assert pin_ui_thread(topology(8), set_mask=lambda mask: False) is False

    def broken(mask: list[int]) -> bool:
        raise OSError("refused")

    assert pin_ui_thread(topology(8), set_mask=broken) is False


def test_the_escape_hatch_leaves_the_scheduler_alone(monkeypatch) -> None:
    monkeypatch.setenv("HYPERLAB_NO_PIN", "1")
    assert pin_ui_thread(topology(8), set_mask=lambda mask: True) is False
