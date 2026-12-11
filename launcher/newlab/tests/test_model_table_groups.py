"""Models table groups by engine, visibly - not one flat list.

Rows arrive sorted by engine group; the table opens each group with a
header row.  Cursor math stays on model indexes through the header map:
a header highlights no launcher, and selection lands on the same model.
"""

from __future__ import annotations

import pytest

from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel


def _panel(rows):
    panel = object.__new__(ModelTablePanel)
    panel.rows = rows
    return panel


def test_group_labels_follow_rows():
    panel = _panel([
        {"id": "a", "family": "qwen4"},
        {"id": "b", "family": "qwen4"},
        {"id": "c", "family": "flint"},
        {"id": "d", "arch": "inkling2"},
        {"id": "e"},
    ])
    assert panel._group_labels() == ["qwen4", "qwen4", "flint", "inkling2", "unknown"]


def test_table_row_mapping_skips_headers():
    panel = _panel([{"id": "a"}, {"id": "b"}, {"id": "c"}])
    # Table layout: header, a, b, header, c (mapping survives for any
    # future header rows; identity when no map is built).
    panel._table_index = [None, 0, 1, None, 2]
    assert panel._model_index_for_table_row(0) is None
    assert panel._model_index_for_table_row(1) == 0
    assert panel._model_index_for_table_row(4) == 2
    assert panel._model_index_for_table_row(9) is None


def test_group_tag_prefixes_the_name_cell():
    cells = ModelTablePanel._rows_cells(
        "My Model", "Q4", "1 MB", "131072", "ready", 30, "dark", "ok", "dim",
        group="qwen4",
    )
    assert cells[0].plain.startswith("qwen4 My Model")


def test_updated_marker_cell_is_green_star():
    cells = ModelTablePanel._rows_cells(
        "My Model", "Q4", "1 MB", "131072", "ready", 20, "dark", "ok", "dim",
        updated=True,
    )
    plain = ModelTablePanel._rows_cells(
        "My Model", "Q4", "1 MB", "131072", "ready", 20, "dark", "ok", "dim",
    )
    assert cells[0].plain.endswith(" *")
    assert "green" in str(cells[0].spans[0].style) if cells[0].spans else False
    assert "*" not in plain[0].plain
