"""Engine versions screen: rows, keys, keep clamp, .bak note, layout."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.engine.screens.versions import (  # noqa: E402
    VersionsScreen,
    detail_text,
    format_row,
)
from hyperlab.services import engines  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def make_lab(tmp_path: Path, *, backups: int = 2) -> catalog.LabPaths:
    home = tmp_path / "lab"
    (home / "backup").mkdir(parents=True)
    engine = tmp_path / "dev" / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"active-engine")
    for index in range(backups):
        stamp = f"2026-11-0{index + 1}-1000"
        (home / "backup" / f"hyper-{stamp}.exe").write_bytes(
            f"backup-{index}".encode()
        )
        os.utime(
            home / "backup" / f"hyper-{stamp}.exe",
            (1_700_000_000 + index * 1000, 1_700_000_000 + index * 1000),
        )
    return replace(
        catalog.paths(),
        dev_root=tmp_path / "dev",
        lab_home=home,
        models_file=home / "models.repo.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        engines_file=home / "engines.json",
        gpu_lanes_file=tmp_path / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def test_rows_list_every_engine_and_fit_the_width(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=3)
    rows = engines.list_engines(lab)
    assert len(rows) == 4
    assert rows[0]["active"] is True
    for width in (40, 60, 80, 120):
        for index, row in enumerate(rows):
            line = format_row({**row, "number": index + 1}, width, index == 0)
            assert len(line) <= width
            assert row["label"] or row["file"]
    assert "*" in format_row({**rows[0], "number": 1}, 80, True)


def test_detail_shows_version_arch_sha_size_and_time(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=1)
    row = engines.add_row(lab, lab.engine_file, "this-pc", ["86", "89"], "9.9.9")
    assert row is not None
    text = detail_text(row)
    assert "9.9.9" in text
    assert "sm_86;89" in text
    assert "MB" in text
    assert "date unknown" not in text or "build" in text.lower()
    assert "hyper.exe" in text


def test_state_reads_bak_and_says_so(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=1)
    good = {"keep": 7, "engines": []}
    lab.engines_file.write_text(json.dumps(good), encoding="utf-8")
    lab.engines_file.with_name("engines.json.bak").write_text(
        json.dumps({"keep": 9, "engines": []}), encoding="utf-8"
    )
    lab.engines_file.write_text("{ not json", encoding="utf-8")
    state = engines.load_state(lab)
    assert state.keep == 9
    assert ".bak" in engines.state_note(lab)


def test_keys_activate_delete_and_keep(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=2)
    screen = VersionsScreen(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app.push_screen(screen)
            await pilot.pause()
            assert len(screen.rows) == 3
            assert screen.current()["active"] is True

            refused_active = screen.remove_engine()
            assert refused_active[0] is False and "active" in refused_active[1]

            screen.action_down()
            assert screen.current()["active"] is False
            unconfirmed = screen.activate()
            assert unconfirmed[0] is False and "confirm" in unconfirmed[1]
            from hyperlab.components import Dialog

            assert isinstance(app.screen, Dialog)
            app.screen.dismiss(True)
            await pilot.pause()
            assert lab.engine_file.read_bytes().startswith(b"backup-")

            screen.reload_rows()
            target = None
            for index, row in enumerate(screen.rows):
                if not row["active"]:
                    screen.selected = index
                    target = Path(row["file"])
                    break
            assert target is not None and target.is_file()
            deleted = screen.remove_engine(confirm=True)
            assert deleted[0], deleted[1]
            assert not target.exists()

            assert screen.apply_keep(999) == 20
            assert screen.apply_keep(0) == 1
            saved = json.loads(lab.engines_file.read_text(encoding="utf-8"))
            assert saved["keep"] == 1

            screen.action_close()
            await pilot.pause()
            assert app.screen is not screen

    run(check())


def test_delete_refuses_the_active_and_the_last_one(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=0)
    screen = VersionsScreen(lab)
    screen.reload_rows()
    active = screen.remove_engine(confirm=True)
    assert active[0] is False and "active" in active[1]

    single = make_lab(tmp_path / "single", backups=1)
    single.engine_file.unlink()
    only = VersionsScreen(single)
    only.reload_rows()
    assert len(only.rows) == 1 and only.rows[0]["active"] is False
    last = only.remove_engine(confirm=True)
    assert last[0] is False and "only engine" in last[1]


def test_digits_restore_a_backup_after_a_confirm(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=3)
    screen = VersionsScreen(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app.push_screen(screen)
            await pilot.pause()

            from hyperlab.components import Dialog

            backups = engines.backup_rows(lab)
            assert len(backups) >= 2
            target = Path(backups[1]["path"])
            original = lab.engine_file.read_bytes()

            await pilot.press("2")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            body = str(app.screen.query_one(".dialog-body", Static).render())
            assert target.name in body
            app.screen.dismiss(False)
            await pilot.pause()
            assert lab.engine_file.read_bytes() == original

            await pilot.press("2")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            app.screen.dismiss(True)
            await pilot.pause(0.1)
            assert lab.engine_file.read_bytes() == target.read_bytes()

    run(check())


def test_activate_and_restore_refuse_while_a_model_runs(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=2)
    screen = VersionsScreen(
        lab,
        is_running=lambda: True,
        running_model=lambda: ("Cyber-Tiel", 4242),
    )
    screen.reload_rows()
    screen.selected = next(
        index for index, row in enumerate(screen.rows) if not row["active"]
    )
    before = lab.engine_file.read_bytes()
    saved = len(list((lab.lab_home / "backup").glob("*.exe")))

    activated = screen.activate()
    assert activated[0] is False
    assert "running" in activated[1]
    assert "Cyber-Tiel" in activated[1] and "4242" in activated[1]
    assert lab.engine_file.read_bytes() == before

    restored = screen.restore_backup(1)
    assert restored[0] is False
    assert "running" in restored[1]
    assert "Cyber-Tiel" in restored[1] and "4242" in restored[1]
    assert lab.engine_file.read_bytes() == before
    assert len(list((lab.lab_home / "backup").glob("*.exe"))) == saved


def test_w_s_move_the_cursor_like_the_arrows(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=2)
    screen = VersionsScreen(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app.push_screen(screen)
            await pilot.pause()
            assert screen.selected == 0
            await pilot.press("s")
            await pilot.pause()
            assert screen.selected == 1
            await pilot.press("w")
            await pilot.pause()
            assert screen.selected == 0

    run(check())


def test_the_header_does_not_print_a_read_failure(tmp_path: Path) -> None:
    lab = make_lab(tmp_path, backups=1)
    assert not lab.engines_file.is_file()
    screen = VersionsScreen(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app.push_screen(screen)
            await pilot.pause()
            head = str(screen.query_one("#versions-head", Static).render())
            assert "missing" not in head
            assert head.startswith("* active")
            assert "keeps the newest" in head

    run(check())


@pytest.mark.parametrize(("width", "height"), ((120, 36), (80, 24)))
def test_versions_screen_fits_both_sizes(
    width: int, height: int, tmp_path: Path
) -> None:
    lab = make_lab(tmp_path, backups=3)
    screen = VersionsScreen(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app.push_screen(screen)
            await pilot.pause(0.2)
            rows = str(screen.query_one("#versions-rows").render())
            assert rows
            for line in rows.splitlines():
                assert len(line) <= width, (len(line), line)
            for widget in screen.walk_children():
                if not widget.display:
                    continue
                assert widget.region.right <= width, (type(widget).__name__, widget.region)
                assert widget.region.bottom <= height, (type(widget).__name__, widget.region)

    run(check())
