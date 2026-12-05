"""The logical mask parser, formatter, default and resolution rules."""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import cpu_topology as topo  # noqa: E402
from hyperlab.services import pin_selection as pin  # noqa: E402


def eight_cores_16_threads() -> topo.Topology:
    return topo.parse_windows(
        [{"efficiency": 1, "threads": [index * 2, index * 2 + 1]} for index in range(8)],
        groups=1,
        logical=16,
    )


def test_the_default_mask_is_one_thread_on_the_six_highest_physical_cores() -> None:
    # The first logical processor of the six highest cores: both SMT siblings
    # are never taken.  This is the measured Ryzen 7 6800H standard.
    assert pin.default_mask(eight_cores_16_threads()) == (4, 6, 8, 10, 12, 14)


def test_a_parse_and_format_round_trip() -> None:
    assert pin.parse_mask("4,6,8,10,12,14") == (4, 6, 8, 10, 12, 14)
    assert pin.parse_mask("4-10,12") == (4, 5, 6, 7, 8, 9, 10, 12)
    assert pin.format_mask([14, 4, 6, 6]) == "4,6,14"
    assert pin.parse_mask("auto") == ()
    assert pin.parse_mask("") == ()


def test_auto_leaves_affinity_alone_and_custom_keeps_its_mask() -> None:
    settings = pin.selection("custom", [4, 6, 8])
    auto = pin.selection_from_json("auto")
    own = pin.selection_from_json("10,12")

    # Auto gives no mask: the system or Process Lasso keeps its own.
    assert pin.resolve(auto, settings) == ()
    assert pin.resolve(own, settings) == (10, 12)
    # A custom selection with no mask of its own follows Settings.
    assert pin.resolve(pin.selection("custom", []), settings) == (4, 6, 8)


def test_the_saved_shape_is_a_kind_and_a_sorted_logical_list() -> None:
    saved = pin.selection_from_json({"kind": "custom", "logical": [8, 4, 6]})
    assert saved.kind == "custom"
    assert saved.logical == (4, 6, 8)
    assert saved.as_dict() == {"kind": "custom", "logical": [4, 6, 8]}
