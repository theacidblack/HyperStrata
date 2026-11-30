"""Headless smoke tests for the new lab."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from textual.widgets import ContentSwitcher, DataTable, RichLog, Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from strata_lab import PAGE_NAMES  # noqa: E402
from strata_lab import catalog  # noqa: E402
from strata_lab.app import StrataLab  # noqa: E402

KEYS = {"1": "engine", "2": "models", "3": "server", "4": "heat", "5": "logs", "6": "settings"}


def run(coro):
    return asyncio.run(coro)


def test_app_starts_and_all_pages_mount() -> None:
    async def check() -> None:
        async with StrataLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert pilot.app.is_running
            for page in KEYS.values():
                assert pilot.app.query_one(f"#page-{page}") is not None

    run(check())


def test_each_key_switches_page() -> None:
    async def check() -> None:
        async with StrataLab().run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            switcher = pilot.app.query_one("#page-host", ContentSwitcher)
            for key, page in KEYS.items():
                await pilot.press(key)
                await pilot.pause()
                assert pilot.app.current_page == page
                assert switcher.current == f"page-{page}"

    run(check())


def test_check_flag_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "strata_lab", "--check"],
        cwd=str(NEWLAB_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == PAGE_NAMES


def test_missing_files_do_not_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    missing = tmp_path / "no-such-lab"
    monkeypatch.setenv("LAB_HOME", str(missing))
    # Point the repo files at an empty tree too, so every path is missing.
    monkeypatch.setattr(catalog, "_DEV_ROOT", tmp_path)
    monkeypatch.setattr(catalog, "_LAUNCHER_DIR", tmp_path)

    # Every data path returns an empty value plus a status string.
    models, model_status = catalog.load_models()
    assert models == [] and "missing" in model_status
    lanes, lane_status = catalog.load_lanes()
    assert lanes == [] and "missing" in lane_status
    build = catalog.load_build()
    assert build.exists is False
    assert catalog.build_chip(build) == "NO BUILD"
    settings = catalog.load_settings()
    assert settings.exists is False
    assert catalog.newest_log() is None
    assert catalog.newest_run() is None
    assert catalog.read_heat() == {"gpu": None, "vram": None, "cpu": None}

    async def check() -> None:
        app = StrataLab()
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert "NO BUILD" in str(app.query_one("#engine-file", Static).render())
            assert "NO BUILD" in str(app.query_one("#build-chip", Static).render())
            for key in KEYS:
                await pilot.press(key)
                await pilot.pause()
            assert app.query_one("#models-table", DataTable).row_count == 0
            assert app.query_one("#logs-view", RichLog) is not None

    run(check())


def test_models_and_lanes_read_real_files() -> None:
    models, _ = catalog.load_models()
    lanes, status = catalog.load_lanes()
    assert models, "models.json should parse"
    assert len(lanes) == 12, status
    assert any(lane.note for lane in lanes)
    assert all(model.size == "--" or model.size.endswith("GiB") for model in models)


def test_log_timestamp_and_level_are_coloured() -> None:
    from strata_lab.pages.logs import colour_line

    line = colour_line("2026-11-30 12:00:01 ERROR engine stopped")
    assert line.plain == "2026-11-30 12:00:01 ERROR engine stopped"
    assert len(line.spans) >= 3

