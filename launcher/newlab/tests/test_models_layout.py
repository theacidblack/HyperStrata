"""Models page fit: 120x36 and 80x24, no overflow, headers visible."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from textual.widgets import DataTable

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.models.panels.model_detail.panel import DetailPanel  # noqa: E402
from hyperlab.services import models  # noqa: E402

HEADERS = ["MODEL", "FAMILY", "SIZE"]


def make_lab(tmp: Path) -> catalog.LabPaths:
    home = tmp / "lab"
    dev = tmp / "dev"
    home.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def seed(tmp: Path) -> catalog.LabPaths:
    lab = make_lab(tmp)
    folder = tmp / "models"
    names = [
        ("Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_M-Extra-Long-Name-For-the-Middle", "qwen35moe"),
        ("Qwen3.6-35B-A3B-UD-Q5_K_M", "qwen35moe"),
        ("Qwen3.6-35B-A3B-UD-Q6_K", "qwen35moe"),
        ("Flint-40B-A2.5B-UD-Q4_K_XL", "flint"),
        ("Inkling-2-Mini-UD-Q4_K_M", "inkling2"),
        ("Another-Quant-For-Scroll", "qwen35moe"),
        ("A-Third-Quant-For-Scroll", "qwen35moe"),
        ("A-Fourth-Quant-For-Scroll", "qwen35moe"),
        ("A-Fifth-Quant-For-Scroll", "qwen35moe"),
        ("A-Sixth-Quant-For-Scroll", "qwen35moe"),
        ("A-Seventh-Quant-For-Scroll", "qwen35moe"),
        ("A-Eighth-Quant-For-Scroll", "qwen35moe"),
    ]
    for index, (name, arch) in enumerate(names):
        write_gguf(folder / f"{name}.gguf", arch, nextn=1 if arch == "qwen35moe" else 0)
    models.scan_folder(lab, str(folder))
    return lab


def render_lines(app) -> list[str]:  # noqa: ANN001 - Textual app
    strips = app.screen._compositor.render_strips()
    return [strip.text.rstrip() for strip in strips]


def check_geometry(app, columns: int, rows: int) -> None:  # noqa: ANN001
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.x >= 0 and region.y >= 0, f"{widget} starts outside the screen"
        assert region.right <= columns, f"{widget} leaves the right edge"
        assert region.bottom <= rows, f"{widget} leaves the bottom edge"
    for line in render_lines(app):
        assert len(line) <= columns, f"line is wider than {columns}: {line!r}"


def test_models_page_fits_120x36_and_shows_three_headers(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.3)
            columns, rows = 120, 36
            check_geometry(pilot.app, columns, rows)

            table = pilot.app.query_one("#models-table", DataTable)
            labels = [column.label.plain for column in table.columns.values()]
            assert labels == HEADERS
            assert table.virtual_size.width <= table.size.width
            header_lines = [
                line for line in render_lines(pilot.app) if all(word in line for word in HEADERS)
            ]
            assert header_lines

            detail = pilot.app.query_one(DetailPanel)
            assert detail.region.bottom <= rows
            assert detail.region.y > table.region.bottom

            # The facts line is one line at 120: a wrapped value is a defect.
            summary = pilot.app.query_one("#models-summary")
            assert summary.region.height == 1

    asyncio.run(check())


def test_models_page_fits_80x24_and_keeps_the_three_columns(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.3)
            check_geometry(pilot.app, 80, 24)

            table = pilot.app.query_one("#models-table", DataTable)
            labels = [column.label.plain for column in table.columns.values()]
            assert labels == ["MODEL", "FAMILY", "SIZE"]
            assert table.virtual_size.width <= table.size.width

            detail = pilot.app.query_one("#models-summary")
            text = str(detail.render())
            assert "ctx" in text
            assert detail.region.right <= 80

    asyncio.run(check())


def test_the_table_stops_at_its_natural_width_not_the_window(tmp_path: Path) -> None:
    """A table stretched to Inner leaves a wide empty field after SIZE."""
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.3)
            table = pilot.app.query_one("#models-table", DataTable)
            used = table.virtual_size.width
            assert used < 90, f"the table takes {used} cells; it stretched to Inner"

    asyncio.run(check())


def test_a_duplicate_name_borrows_its_folder_so_two_rows_read_apart(
    tmp_path: Path,
) -> None:
    """Two launchers over one file name must not render as the same row."""
    lab = seed(tmp_path)
    from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel

    rows = models.load_rows(lab).rows
    assert rows
    twin = dict(rows[0])
    twin["id"] = "twin"
    twin["gguf"] = str(tmp_path / "models" / "second" / "same.gguf")
    Path(twin["gguf"]).parent.mkdir(parents=True, exist_ok=True)
    Path(twin["gguf"]).write_bytes(Path(rows[0]["gguf"]).read_bytes())
    twin["name"] = rows[0]["name"]
    models.save_rows(lab, [rows[0], twin])

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.3)
            panel = pilot.app.query_one(ModelTablePanel)
            names = panel._display_names()
            assert len(names) == len(set(names)), names
            assert "second" in names[1]

    asyncio.run(check())
