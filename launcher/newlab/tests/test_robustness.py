"""Robustness: a wrong disk or a wrong PC yields a reason, never a traceback.

Every group builds its own temp LAB_HOME, mounts the whole shell at 120x36 and
80x24, and visits every visible page.  No engine, server, cmake, nvidia-smi,
browser or clipboard is started: probes are replaced at their module boundary.

Cases are grouped by the page they exercise, so one Textual mount covers
several bad files and keeps the module inside its runtime budget.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from support.labfixtures import (  # noqa: E402
    assert_clean,
    assert_readable,
    bare_host,
    case_walk,
    install_world,
    make_lab,
    model_row,
    read_only_write,
    resize_app,
    screen_text,
    show_page,
    text_at,
    write_json,
    write_text,
)
from hyperlab import catalog  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.engine.screens.build_screen import BuildScreen  # noqa: E402
from hyperlab.pages.logs.tail import LogFollower  # noqa: E402
from hyperlab.pages.settings.store import SettingsStore  # noqa: E402
from hyperlab.services import (  # noqa: E402
    build_config,
    catalog_store,
    engines,
    heat_profile,
    models as model_service,
    runconfig,
    sensors,
)


def new_app(lab: catalog.LabPaths) -> HyperLab:
    app = HyperLab(lab_paths=lab)
    app.animation_level = "none"
    return app


async def settle() -> None:
    """Let a synchronous page reload and its repaint happen."""
    await asyncio.sleep(0.04)


def assert_seen(seen, page: str, *needles: str) -> None:
    text = text_at(seen, page).lower()
    for needle in needles:
        assert needle.lower() in text, (page, text[-600:])


# --------------------------------------------------------------------------
# Cases 1-5 and 7: models, build, settings, engines and run files
# --------------------------------------------------------------------------
def test_bad_data_files_keep_every_page_alive(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    install_world(monkeypatch, lab)
    app = new_app(lab)

    async def prepare(pilot) -> None:
        # Case 1: models.json is not JSON, is an array, is {}, or holds a row
        # with no field.  The store keeps the damaged copy and a note.
        write_text(lab.runtime_models_file, "{not json at all")
        state = catalog_store.load_catalog(lab)
        assert state.notes and "damaged" in state.notes[0].lower()
        variants = (
            ("not json", "{not json at all"),
            ("bare array", json.dumps([model_row("")])),
            ("empty object", "{}"),
            ("empty row", json.dumps({"models": [{}]})),
        )
        for name, text in variants:
            write_text(lab.runtime_models_file, text)
            await show_page(app, "models")
            assert_clean(app, 120, 36)
            assert "models" in screen_text(app).lower(), name

        # Case 2: one model file is missing, one path is a directory.
        missing = tmp_path / "gone" / "Qwen.gguf"
        folder = tmp_path / "a-folder.gguf"
        folder.mkdir()
        write_json(
            lab.runtime_models_file,
            {
                "models": [
                    model_row(str(missing), id="a-missing"),
                    model_row(str(folder), id="b-folder"),
                ]
            },
        )
        loaded = model_service.load_rows(lab)
        assert len(loaded.rows) == 2
        assert all(model_service.model_state(row).word == "missing" for row in loaded.rows)
        await show_page(app, "models")
        assert_clean(app, 120, 36)
        assert "missing" in screen_text(app).lower()
        assert "not there" in screen_text(app).lower()

        # Case 3: build.json is absent, empty, wrong-typed and has lane 999.
        page = app.query_one("#page-engine")
        for name, text, needle in (
            ("absent", None, "not built yet"),
            ("empty", "", "not built yet"),
            ("wrong types", json.dumps({"jobs": [], "lane": {}}), "engine"),
            ("lane 999", json.dumps({"lane": "999"}), "sm_999"),
        ):
            lab.build_file.unlink(missing_ok=True)
            if text is not None:
                write_text(lab.build_file, text)
            page.settings = None
            await show_page(app, "engine")
            assert_clean(app, 120, 36)
            assert needle in screen_text(app).lower(), name
            if name == "wrong types":
                page.open_build()
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, BuildScreen)
                screen.action_build()
                await pilot.pause(0.05)
                assert app.screen is screen, "an invalid Jobs value must refuse"
                assert page.build_lines and page.build_lines[-1].startswith("[STOP]")
                assert "Jobs must be a whole number" in page.build_lines[-1]
                screen.action_close()
                await pilot.pause(0.1)
        lab.build_file.unlink(missing_ok=True)
        page.settings = None
        await show_page(app, "engine")

        # Case 4: settings.json is absent, has unknown keys and bad values.
        lab.settings_file.unlink(missing_ok=True)
        app._read_prefs()
        assert app.refresh_tick == 1.0
        write_json(lab.settings_file, {"keep_me": 42, "tick": 2, "cores": []})
        app._read_prefs()
        assert app.refresh_tick == 2.0
        assert catalog.load_settings(lab).raw["keep_me"] == 42
        assert SettingsStore(lab).values.pin.logical == ()
        write_json(lab.settings_file, {"tick": 0, "cores": "all"})
        app._read_prefs()
        assert app.refresh_tick == 1.0
        assert SettingsStore(lab).values.tick == 1
        write_json(lab.settings_file, {"tick": 99, "cores": []})
        app._read_prefs()
        assert app.refresh_tick == 5.0
        assert SettingsStore(lab).values.tick == 5
        await show_page(app, "settings")
        assert_clean(app, 120, 36)

        # Case 5: engines.json is absent, damaged, has no active row, or names
        # an active file that is not there.
        for name, value, needle in (
            ("absent", None, "not built yet"),
            ("damaged", "{not json", "not built yet"),
            ("no active", {"keep": 5, "engines": [{"id": "old", "file": "x.exe"}]}, "not built yet"),
            (
                "missing active file",
                {
                    "keep": 5,
                    "engines": [
                        {
                            "id": "gone",
                            "file": str(tmp_path / "nowhere" / "hyper.exe"),
                            "active": True,
                            "arch": ["86"],
                        }
                    ],
                },
                "not built yet",
            ),
        ):
            lab.engines_file.unlink(missing_ok=True)
            if value is not None:
                if isinstance(value, str):
                    write_text(lab.engines_file, value)
                else:
                    write_json(lab.engines_file, value)
            assert engines.load_state(lab).status
            page.settings = None
            await show_page(app, "engine")
            assert_clean(app, 120, 36)
            assert needle in screen_text(app).lower(), name

        # Case 7: run/ holds a truncated JSON and one huge config.
        lab.run_dir.mkdir(parents=True, exist_ok=True)
        bad = lab.run_dir / "broken.json"
        write_text(bad, '{"launcher_id": "broken", ')
        assert not catalog_store.read_json_state(bad).ok
        await show_page(app, "server")
        assert_clean(app, 120, 36)
        assert app.query_one("#page-server").service.snapshot().run_file == bad
        huge = lab.run_dir / "huge.json"
        write_text(huge, json.dumps({"launcher_id": "huge", "pad": "z" * 2_000_000}))
        assert catalog.newest_run(lab) == huge
        await show_page(app, "server")
        assert_clean(app, 120, 36)
        assert app.query_one("#page-server").service.snapshot().run_file == huge

        # Leave every data file broken for the full walk.
        write_text(lab.runtime_models_file, "{not json")
        write_text(lab.build_file, "{not json")
        write_text(lab.settings_file, "{not json")
        write_text(lab.engines_file, "{not json")

    seen = case_walk(app, prepare)
    assert_readable(seen)
    assert "models" in text_at(seen, "models").lower()
    assert "engine" in text_at(seen, "engine").lower()
    assert "server" in text_at(seen, "server").lower()
    assert "settings" in text_at(seen, "settings").lower()


# --------------------------------------------------------------------------
# Case 6: the logs folder is missing, zero-byte, binary or 5 MB
# --------------------------------------------------------------------------
def test_logs_folder_missing_zero_binary_and_huge(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    install_world(monkeypatch, lab)
    app = new_app(lab)

    async def prepare(pilot) -> None:
        page = app.query_one("#page-logs")
        shutil.rmtree(lab.logs_dir, ignore_errors=True)
        await show_page(app, "logs")
        assert_clean(app, 120, 36)
        assert "no log yet" in screen_text(app).lower()

        lab.logs_dir.mkdir(parents=True, exist_ok=True)
        (lab.logs_dir / "empty.log").write_bytes(b"")
        await show_page(app, "logs")
        assert_clean(app, 120, 36)
        assert "> empty" in screen_text(app).lower()

        (lab.logs_dir / "binary.log").write_bytes(bytes(range(256)) * 64)
        page.open_file(lab.logs_dir / "binary.log")
        await settle()
        assert_clean(app, 120, 36)
        assert page.follower.load().path is not None

        huge = lab.logs_dir / "huge.log"
        with huge.open("wb") as handle:
            handle.write(b"2026-12-01 12:00:00 INFO  " + b"x" * 1023 + b"\n")
            for _ in range(4800):
                handle.write(b"y" * 1023 + b"\n")
        page.open_file(huge)
        await settle()
        assert_clean(app, 120, 36)
        assert len(LogFollower(lab.logs_dir).load().lines) <= 400
        assert len(catalog.tail_text(huge, max_lines=200).splitlines()) <= 200

    async def walk(pilot, width: int, height: int) -> dict[str, str]:
        """Every page, including the hidden Logs surface, at one size.

        Logs has no painted tab (design 8.10), so ``visible_pages`` leaves it
        out; visiting it here is the only way its list and viewer are checked
        at 80x24 as well as 120x36.
        """
        seen: dict[str, str] = {}
        pages = list(app.visible_pages())
        if "logs" not in pages:
            pages.append("logs")
        for page in pages:
            await show_page(app, page)
            assert_clean(app, width, height)
            seen[page] = screen_text(app)
        return seen

    async def check() -> None:
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            await prepare(pilot)
            seen = await walk(pilot, 120, 36)
            assert "huge" in seen["logs"].lower()

            resize_app(app, 80, 24)
            await asyncio.sleep(0.22)
            seen = await walk(pilot, 80, 24)
            assert "huge" in seen["logs"].lower()

            # The list shares the page with the viewer: check it narrow too.
            page = app.query_one("#page-logs")
            page.back()
            await pilot.pause()
            assert_clean(app, 80, 24)

            if app._layout_timer is not None:
                app._layout_timer.stop()
                app._layout_timer = None
            await asyncio.sleep(0.1)

    asyncio.run(check())


# --------------------------------------------------------------------------
# Cases 8 and 10: nvidia-smi and the heat profile
# --------------------------------------------------------------------------
def _grid_profile(model_bytes: str = "10", version: str = "2") -> str:
    return "\n".join(
        [
            f"hyper-expert-profile {version}",
            f"model-bytes {model_bytes}",
            "model-arch qwen35moe",
            "model-layer 2",
            "model-expert 4",
            "saved 1700000000",
            "layer expert used hot",
            "0 0 5 5",
            "0 1 3 3",
            "1 0 2 2",
            "1 1 1 1",
        ]
    ) + "\n"


def _live_text(saved: int) -> str:
    return "\n".join(
        [
            "hyper-expert-live 1",
            "model-arch qwen35moe",
            "model-layer 2",
            "model-expert 4",
            "live-cached 8",
            "live-total 8",
            "live-hit 50",
            "live-swaps 0",
            "live-vram-free 100",
            "live-reserve 10",
            f"saved {saved}",
            "layer expert used hot vram age",
            "0 0 5 5 1 0",
            "1 1 1 1 0 0",
        ]
    ) + "\n"


def test_build_screen_refuses_with_every_tool_missing(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    host = bare_host(gpu_cc="8.6", gpu_name="NVIDIA GeForce RTX 3090")
    install_world(monkeypatch, lab, host=host)
    app = new_app(lab)

    async def prepare(pilot) -> None:
        page = app.query_one("#page-engine")
        page.settings = None
        page.reload()
        await settle()
        assert page.current_plan is not None and page.current_plan.blockers
        blocked = " ".join(page.current_plan.blockers).lower()
        assert "cmake is missing" in blocked
        assert "ninja is missing" in blocked
        assert "vcvars64.bat" in blocked
        assert page.query_one("FactsPanel").rendered_values["fact-blocker"].startswith(
            "CMake is mi"
        )

        page.open_build()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, BuildScreen)
        # The screen no longer repeats settings; the blocker is on the page
        # facts, and the screen still opens with its state row.
        assert page.query_one("FactsPanel").rendered_values["fact-blocker"]
        assert screen.query_one("#build-progress-state", Static) is not None
        screen.action_build()
        await pilot.pause(0.05)
        assert app.screen is screen, "the Build screen must refuse, not start"
        assert page.build_lines and page.build_lines[-1].startswith("[STOP]")
        result = page.build(confirm=True)
        assert result.ok is False and "blocked" in result.message.lower()
        screen.action_close()
        await pilot.pause(0.1)

    seen = case_walk(app, prepare)
    assert_readable(seen)
    assert "not built yet" in text_at(seen, "engine").lower()


# --------------------------------------------------------------------------
# Case 11: a read-only LAB_HOME reports one sentence from every save path
# --------------------------------------------------------------------------
def _settings_save(lab) -> str:
    store = SettingsStore(lab)
    store.set_tick(3)
    return store.save()


def _models_save(lab) -> str:
    return _result_message(catalog_store.save_catalog(lab, [model_row("")]))


def _build_save(lab) -> str:
    return _result_message(build_config.save(lab, build_config.BuildSettings(jobs="4")))


def _engines_save(lab) -> str:
    return _result_message(engines.save_state(lab, 5, []))


def _runconfig_save(lab) -> str:
    return _result_message(runconfig.write_run_config(lab, model_row("")))


def _result_message(result) -> str:
    """A save result is a Path or a false result carrying one sentence."""
    if isinstance(result, str):
        return result
    if isinstance(result, Path):
        return f"saved to {result}"
    assert getattr(result, "ok", True) is False, result
    return str(getattr(result, "message", result))


SAVE_CALLS = {
    "settings": _settings_save,
    "models": _models_save,
    "build": _build_save,
    "engines": _engines_save,
    "runconfig": _runconfig_save,
}


def _save_target(lab, name: str) -> Path:
    return {
        "settings": lab.settings_file,
        "models": lab.runtime_models_file,
        "build": lab.build_file,
        "engines": lab.engines_file,
        "runconfig": lab.run_dir / "qwen-test.json",
    }[name]


@pytest.mark.parametrize("name", sorted(SAVE_CALLS))
def test_read_only_lab_home_save_reports_one_sentence(
    tmp_path: Path, monkeypatch, name: str
) -> None:
    lab = make_lab(tmp_path)
    install_world(monkeypatch, lab)
    # A real save first, so the failure has an old file that must survive.
    SAVE_CALLS[name](lab)
    target = _save_target(lab, name)
    before = target.read_bytes()
    # Windows has no folder chmod that blocks a new file, so the write itself is
    # patched to raise PermissionError, as a read-only folder would.
    read_only_write(monkeypatch)
    message = SAVE_CALLS[name](lab)
    assert isinstance(message, str) and message.strip(), name
    assert "\n" not in message.strip(), name
    assert len(message) <= 300, name
    assert "could not be saved" in message.lower(), name
    assert str(target.parent).lower() in message.lower(), name
    # The old file still opens, and no temporary file was left behind.
    assert target.read_bytes() == before, name
    assert not list(lab.lab_home.rglob("*.tmp")), name


def test_atomic_write_removes_the_temporary_file_when_replace_fails(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "models.json"
    write_text(path, '{"models": []}')
    read_only_write(monkeypatch, mode="replace")
    with pytest.raises(PermissionError):
        catalog_store.atomic_write(path, "new")
    assert path.read_text(encoding="utf-8") == '{"models": []}'
    assert not path.with_name("models.json.tmp").exists()


def test_damaged_catalog_note_reaches_the_models_page(
    tmp_path: Path, monkeypatch
) -> None:
    lab = make_lab(tmp_path)
    install_world(monkeypatch, lab)
    app = new_app(lab)

    async def prepare(pilot) -> None:
        await show_page(app, "models")
        write_text(lab.runtime_models_file, "{not json at all")
        page = app.query_one("#page-models")
        page.reload()
        await pilot.pause()
        await settle()
        text = screen_text(app).lower()
        assert "damaged" in text, text[-600:]
        # A read never writes: the damaged file stays until the repair step.
        assert not list(lab.lab_home.glob("models.json.bad-*"))
        catalog_store.repair_catalog(lab)
        quarantined = list(lab.lab_home.glob("models.json.bad-*"))
        assert quarantined, "the damaged file must be kept aside on repair"
        assert_clean(app, 120, 36)

    seen = case_walk(app, prepare)
    assert_readable(seen)


def test_a_failed_run_names_x_not_k(tmp_path: Path) -> None:
    """V-SRV-17: the Server page and the global key are x, never k."""
    from hyperlab.services.server import ServerService

    lab = make_lab(tmp_path)
    svc = ServerService(
        lab,
        http=lambda url, timeout: (200, "{}"),
        probe=lambda port: False,
        holder=lambda port: None,
        clock=lambda: 1.0,
    )
    svc._last_error = "the server exited (code 1)"
    result = svc.stop()
    assert result.ok is False
    assert "press x to clear it" in result.message
    assert "press k" not in result.message
