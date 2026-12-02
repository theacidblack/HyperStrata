"""Settings page: every block, the tick, run logs, reset, the shim and CPU choice.

Every test runs on a temporary LAB_HOME.  No engine, server, real PATH or real
lab folder is touched.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.settings import store as store_module  # noqa: E402
from hyperlab.pages.settings import SettingsPage  # noqa: E402
from hyperlab.pages.settings.panels.lab import ops  # noqa: E402
from hyperlab.pages.settings.panels.lab.panel import LabPanel  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402
from hyperlab.services import cpu_topology as topo  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def four_core_topology() -> topo.Topology:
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


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    dev.mkdir()
    home = tmp_path / "lab"
    home.mkdir()
    launcher = tmp_path / "launcher"
    launcher.mkdir()
    monkeypatch.setenv("LAB_HOME", str(home))
    monkeypatch.setattr(catalog, "_DEV_ROOT", dev)
    monkeypatch.setattr(catalog, "_LAUNCHER_DIR", launcher)
    monkeypatch.setattr(topo, "read_topology", four_core_topology)
    return catalog.paths()


def write_settings(lab: catalog.LabPaths, **overrides) -> None:
    data = {
        "mode": "cores",
        "cores": [2, 3],
        "threads": [4, 6],
        "tick": 2,
        "run_logs": True,
        "model_folders": ["D:/models-one", "D:/models-two"],
    }
    data.update(overrides)
    lab.settings_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_models(lab: catalog.LabPaths, gguf: Path | None = None) -> None:
    rows = [
        {"id": "one", "family": "qwen36", "name": "One", "arch": "qwen35moe", "gguf": str(gguf or "")},
        {"id": "two", "family": "flint", "name": "Two", "arch": "flint", "gguf": ""},
    ]
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")


def text(page: SettingsPage, row_id: str) -> str:
    return str(page.query_one(f"#{row_id}", Static).render())


def rendered_lines(app: HyperLab) -> list[str]:
    update = app.screen._compositor.render_full_update()
    lines: list[str] = []
    for item in update.strips:
        if hasattr(item, "values"):
            candidates = list(item.values())
            item = candidates[0] if candidates else None
        elif isinstance(item, dict):
            candidates = list(item.values())
            item = candidates[0] if candidates else None
        lines.append("".join(segment.text for segment in item) if item is not None else "")
    return lines


def test_every_settings_block_renders(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert text(page, "settings-engine-path").startswith(str(lab.engine_file))
            assert "default" in text(page, "settings-engine-path")
            assert text(page, "settings-engine-path").endswith("saved in settings.json")
            assert text(page, "settings-engine-built")
            assert text(page, "settings-engine-size")
            assert text(page, "settings-engine-kept") == "5   V versions"
            assert text(page, "settings-lab-tick") == (
                "2 s   T changes   default 1 s   saved in settings.json"
            )
            assert text(page, "settings-lab-theme") == (
                "sand  (Space Sand)   enter to pick, 4 themes   default sand"
                "   saved in settings.json"
            )
            assert "7 paths" in text(page, "settings-lab-paths")
            assert "Z restores" in text(page, "settings-lab-defaults")
            assert "on" in text(page, "settings-lab-logs")
            assert "off keeps no file after a run" in text(page, "settings-lab-logs")
            assert text(page, "settings-lab-command").split()[0] in {"installed", "off"}
            assert text(page, "settings-models-folders") == "2 model folder(s)"
            assert text(page, "settings-models-ready") == "0 of 2 models"
            assert text(page, "settings-cpu-mode").startswith("cores")
            assert "M in the picker switches mode" in text(page, "settings-cpu-mode")
            assert "logical" in text(page, "settings-cpu-use")
            assert text(page, "settings-cpu-limit").endswith(
                "80% of cores, 2 cores left for the system"
            )
            assert text(page, "settings-cpu-source") in {
                "saved choice",
                "default, no settings file",
            }
            assert "one thread per chosen physical core" in text(page, "settings-cpu-note").lower()

    run(check())


def test_settings_engine_rows_show_saved_keep_and_restore(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    lab.engines_file.write_text(
        json.dumps({"keep": 50, "engines": []}), encoding="utf-8"
    )
    lab.backup_dir.mkdir(parents=True, exist_ok=True)
    older = lab.backup_dir / "hyper-2026-11-01-1000.exe"
    newer = lab.backup_dir / "hyper-2026-11-02-1000.exe"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_700_100_000, 1_700_100_000))

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            kept = text(page, "settings-engine-kept")
            assert kept == "20   V versions"

    run(check())


class PanelHarness(App):
    def __init__(self, panel: LabPanel) -> None:
        super().__init__()
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME
        self.panel = panel

    def compose(self):
        yield self.panel


def panel_text(panel: LabPanel, row_id: str) -> str:
    return str(panel.query_one(f"#{row_id}", Static).render())


def test_lab_panel_rows_and_the_shim_state(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    write_settings(lab, tick=3, run_logs=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    launcher = tmp_path / "newlab.bat"
    launcher.write_text("@echo off\n", encoding="utf-8")
    path_value = str(bin_dir)
    store = store_module.SettingsStore(lab)
    panel = LabPanel(store, path_value=path_value, bin_dir=str(bin_dir))

    async def check() -> None:
        async with PanelHarness(panel).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            panel.reload()
            assert panel_text(panel, "settings-lab-tick") == (
                "3 s   T changes   default 1 s   saved in settings.json"
            )
            assert panel_text(panel, "settings-lab-logs") == (
                "off   L toggles; off keeps no file after a run   default on"
                "   saved in settings.json"
            )
            assert panel.command_text().startswith("off")
            assert not panel.shim().installed

            ok, message = ops.install_shim(
                launcher, bin_dir=bin_dir, path_value=path_value
            )
            assert ok, message
            panel.reload()
            assert panel.command_text().startswith("installed")
            assert panel.shim().installed

            removed, message = ops.remove_shim(bin_dir=bin_dir, path_value=path_value)
            assert removed, message
            panel.reload()
            assert panel.command_text().startswith("off")
            assert not panel.shim().installed

    run(check())


def test_tick_cycles_and_the_app_refreshes_with_it(lab: catalog.LabPaths) -> None:
    write_settings(lab, tick=2)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert app.refresh_tick == 2
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            await pilot.press("t")
            await pilot.pause()
            assert app.refresh_tick == 3
            assert app._refresh_timer is not None
            assert app._refresh_timer._interval == 3
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["tick"] == 3

    run(check())


def test_run_logs_toggle_hides_the_tab_and_keeps_the_page(lab: catalog.LabPaths) -> None:
    write_settings(lab, run_logs=False)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert app.run_logs is False
            assert app.query_one("#nav-logs").display is False
            assert app.query_one("#page-logs") is not None
            # A hidden tab has no number: it cannot be opened by a digit.
            assert app.page_number("logs") == 0
            await pilot.press("7")
            await pilot.pause()
            assert app.current_page == "engine"
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert page.toggle_run_logs().ok
            await pilot.pause()
            assert app.run_logs is True
            assert app.query_one("#nav-logs").display is True
            assert f"{app.page_number('logs')}  Logs" in app._key_help()
            await pilot.press(str(app.page_number("logs") or 0))
            await pilot.pause()
            assert app.current_page == "logs"

            # Turning it off while Logs is the visible page moves away safely.
            app.set_run_logs(False)
            await pilot.pause()
            assert app.current_page == "engine"
            assert app.query_one("#page-logs") is not None
            assert "Logs" not in app._key_help()

    run(check())


def test_reset_refuses_while_running_then_backs_up_and_clears(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    write_models(lab)
    lab.run_dir.mkdir(parents=True)
    (lab.run_dir / "one.json").write_text("{}", encoding="utf-8")
    lab.logs_dir.mkdir(parents=True)
    (lab.logs_dir / "one.log").write_text("line", encoding="utf-8")
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"engine")

    from hyperlab.pages.settings.store import SettingsStore

    page = SettingsPage(SettingsStore(lab), topology=four_core_topology(), is_running=lambda: False)
    refused = page.reset_now(running=True)
    assert refused.ok is False and "running" in refused.message
    assert lab.runtime_models_file.is_file()

    result = page.reset_now(running=False)
    assert result.ok, result.message
    backups = list((lab.lab_home / "backup").glob("reset-*"))
    assert len(backups) == 1
    copy = backups[0]
    assert (copy / "models.json").is_file()
    assert (copy / "run" / "one.json").is_file()
    assert (copy / "logs" / "one.log").is_file()
    assert not lab.runtime_models_file.exists()
    assert list(lab.run_dir.glob("*.json")) == []
    assert list(lab.logs_dir.iterdir()) == []
    assert lab.engine_file.read_bytes() == b"engine"
    assert lab.settings_file.is_file()


def test_reset_dialog_names_the_folders_cancels_and_backs_up(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    write_models(lab)
    lab.run_dir.mkdir(parents=True)
    (lab.run_dir / "one.json").write_text("{}", encoding="utf-8")
    lab.logs_dir.mkdir(parents=True)
    (lab.logs_dir / "one.log").write_text("line", encoding="utf-8")

    async def check() -> None:
        from hyperlab.components import Dialog

        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()

            await pilot.press("r")
            await pilot.pause()
            dialog = app.screen
            assert isinstance(dialog, Dialog)
            body = str(dialog.query_one(".dialog-body", Static).render())
            assert str(lab.runtime_models_file) in body
            assert str(lab.run_dir) in body
            assert str(lab.logs_dir) in body
            assert str(lab.engine_file) not in body

            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is not dialog
            assert lab.runtime_models_file.is_file()
            backup_dir = lab.lab_home / "backup"
            assert list(backup_dir.glob("reset-*")) == []

            await pilot.press("r")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            await pilot.press("r", "e", "s", "e", "t")
            await pilot.press("enter")
            await pilot.pause(0.2)

            backups = list(backup_dir.glob("reset-*"))
            assert len(backups) == 1
            assert re.fullmatch(r"reset-\d{4}-\d{2}-\d{2}-\d{6}", backups[0].name)
            copy = backups[0]
            assert (copy / "models.json").is_file()
            assert (copy / "run" / "one.json").is_file()
            assert (copy / "logs" / "one.log").is_file()
            assert not lab.runtime_models_file.exists()
            assert list(lab.run_dir.glob("*.json")) == []
            assert list(lab.logs_dir.iterdir()) == []

    run(check())


def test_shim_installs_and_removes_in_an_injected_folder(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    launcher = tmp_path / "newlab.bat"
    launcher.write_text("@echo off\n", encoding="utf-8")
    path_value = str(bin_dir)

    ok, message = ops.install_shim(launcher, bin_dir=bin_dir, path_value=path_value)
    assert ok, message
    target = bin_dir / ops.shim_name()
    assert target.is_file()
    body = target.read_text(encoding="utf-8")
    assert str(launcher) in body
    state = ops.shim_state(bin_dir=bin_dir, path_value=path_value)
    assert state.installed

    removed, message = ops.remove_shim(bin_dir=bin_dir, path_value=path_value)
    assert removed, message
    assert not target.exists()
    assert bin_dir.is_dir()


def test_shim_refuses_without_a_writable_path_folder(tmp_path: Path) -> None:
    launcher = tmp_path / "newlab.bat"
    launcher.write_text("@echo off\n", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    ok, message = ops.install_shim(launcher, path_value=str(empty / "missing"))
    assert ok is False
    assert "no writable folder" in message


def test_unknown_settings_keys_are_preserved_and_every_field_is_read(lab: catalog.LabPaths) -> None:
    write_settings(lab, custom_key={"kept": True}, mode="threads", threads=[0, 2], tick=4)
    values = store_module.SettingsStore(lab).values
    assert values.mode == "threads"
    assert values.cores == (2, 3)
    assert values.threads == (0, 2)
    assert values.tick == 4
    assert values.run_logs is True

    store = store_module.SettingsStore(lab)
    assert store.set_tick(5) == 5
    assert store.set_run_logs(False) is False
    assert store.save() == ""
    saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
    assert saved["custom_key"] == {"kept": True}
    assert saved["tick"] == 5 and saved["run_logs"] is False
    assert saved["mode"] == "threads"


def test_cpu_modes_and_exact_flags_are_saved(lab: catalog.LabPaths) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert page.set_cpu("threads", (), (0, 2)).ok
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["mode"] == "threads"
            assert saved["threads"] == [0, 2]
            assert page.cpu_panel.selection().flag_text == "--cpu-threads 0,2"
            assert page.set_cpu("all", (), ()).ok
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["mode"] == "all"
            assert saved["cores"] == [0, 1]

    run(check())


def test_settings_status_is_a_sentence_not_the_tab_name(lab: catalog.LabPaths) -> None:
    write_settings(lab, model_folders=["D:/models-one"])
    write_models(lab)
    page = SettingsPage(
        store_module.SettingsStore(lab), topology=four_core_topology(), is_running=lambda: False
    )
    sentence = page.status
    assert sentence != "SETTINGS"
    assert sentence.startswith("settings from settings.json")
    assert "1 folder" in sentence


def test_settings_has_the_old_sections_in_order(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            titles = [str(node.render()) for node in page.query("Static.section")]
            assert titles == ["ENGINE", "LAB", "MODELS", "PERFORMANCE"]
            assert "PATHS" not in titles
            # The engine path is whole, not cut to its first twelve cells.
            flat = "".join(line.replace(" ", "") for line in rendered_lines(app))
            assert str(lab.engine_file).replace(" ", "") in flat

    run(check())


@pytest.mark.parametrize(("columns", "rows"), ((120, 36), (80, 24)))
def test_settings_fits_and_scrolls_at_both_sizes(
    columns: int, rows: int, lab: catalog.LabPaths
) -> None:
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(columns, rows)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert page.styles.overflow_y == "auto"
            for line in rendered_lines(app):
                assert len(line) <= columns, (columns, len(line), line[: columns + 10])
            for widget in page.query("*"):
                if widget.display:
                    assert widget.region.right <= columns, (type(widget).__name__, widget.region)

    run(check())

# --------------------------------------------------------------------------
# Repair round 1: every row persists, Enter acts, Space and +/- step, theme
# --------------------------------------------------------------------------
def test_every_settings_row_persists_and_reads_back(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    home = tmp_path / "moved-lab"
    store = store_module.SettingsStore(lab)
    assert store.set("lab_home", str(home)) == ""
    for key in store_module.PATH_KEYS:
        assert store.set(key, str(home / key)) == ""
    assert store.set_mode("threads") == "threads"
    assert store.set_cores([1, 2]) == (1, 2)
    assert store.set_threads([0, 4]) == (0, 4)
    assert store.set_tick(4) == 4
    assert store.set_run_logs(False) is False
    assert store.set_theme("acid") == "acid"
    assert store.save() == ""

    # A second store is what a restart does: it must read every row back.
    again = store_module.SettingsStore(lab)
    values = again.values
    assert values.lab_home == str(home)
    for key in store_module.PATH_KEYS:
        assert str(values.as_dict()[key]) == str(home / key)
    assert values.mode == "threads"
    assert values.cores == (1, 2)
    assert values.threads == (0, 4)
    assert values.tick == 4
    assert values.run_logs is False
    assert values.theme == "acid"
    assert again.paths().lab_home == home


def test_enter_opens_the_cpu_picker_and_the_pick_is_saved(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, mode="cores", cores=[2, 3], threads=[])

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            # With no row chosen, Enter opens the CPU picker (legacy).  S
            # selected the first row on the way in, so clear it here.
            page.selected_row = ""
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "CpuPicker"
            await pilot.press("space")  # tick the first core
            await pilot.press("s")  # save and close
            await pilot.pause(0.2)

            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            again = store_module.SettingsStore(lab)
            assert saved["mode"] == again.values.mode == page.store.values.mode
            assert list(again.values.cores) == list(page.store.values.cores)
            # The first listed core was ticked in the picker; a restart sees it.
            assert 0 in again.values.cores
            assert again.values.cores != (2, 3)

    run(check())


def test_space_toggles_run_logs_and_plus_minus_step_the_tick(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, tick=2, run_logs=True)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            assert app.run_logs is False
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["run_logs"] is False
            assert "run logs" in app.toast_text()

            await pilot.press("plus")
            await pilot.pause()
            assert app.refresh_tick == 3
            assert json.loads(lab.settings_file.read_text(encoding="utf-8"))["tick"] == 3
            await pilot.press("minus")
            await pilot.pause()
            assert app.refresh_tick == 2
            assert json.loads(lab.settings_file.read_text(encoding="utf-8"))["tick"] == 2

    run(check())


def test_the_tick_cycle_confirms_on_the_status_line(lab: catalog.LabPaths) -> None:
    write_settings(lab, tick=2)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            await pilot.press("t")
            await pilot.pause()
            assert "refresh every 3 s" in app.toast_text()

    run(check())


def test_the_theme_key_cycles_paints_and_survives_a_restart(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            assert app.theme == "sand"
            await pilot.press("y")
            await pilot.pause()
            assert app.theme == "acid"
            assert "theme acid" in app.toast_text()
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["theme"] == "acid"
            page = app.query_one("#page-settings", SettingsPage)
            assert str(page.query_one("#settings-lab-theme", Static).render()) == (
                "acid  (Acid Green)   enter to pick, 4 themes   default sand"
                "   saved in settings.json"
            )

    run(check())

    fresh = HyperLab(lab_paths=lab)
    assert fresh.theme == "acid"
    assert store_module.SettingsStore(lab).values.theme == "acid"


def test_the_theme_row_opens_a_picker_that_previews_and_cancels(
    lab: catalog.LabPaths,
) -> None:
    from hyperlab.pages.settings.panels.lab.picker import ThemePicker

    write_settings(lab, theme="sand")

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            target = next(
                row for row in page.rows() if page.row_id(row) == "settings-lab-theme"
            )
            target.select()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, ThemePicker)
            assert app.theme == "sand"

            # Moving previews live.
            await pilot.press("s")
            await pilot.pause()
            assert app.theme == "acid"
            await pilot.press("s")
            await pilot.pause()
            assert app.theme == "violet"

            # Leaving without Enter puts the old theme back and saves nothing.
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, ThemePicker)
            assert app.theme == "sand"
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved.get("theme", "sand") == "sand"

    run(check())


def test_the_theme_picker_applies_with_enter_and_a_restart_reads_it(
    lab: catalog.LabPaths,
) -> None:
    from hyperlab.pages.settings.panels.lab.picker import ThemePicker

    write_settings(lab, theme="sand")

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            page.action_theme_picker()
            await pilot.pause()
            assert isinstance(app.screen, ThemePicker)
            await pilot.press("s")  # preview acid
            await pilot.pause()
            assert app.theme == "acid"
            await pilot.press("enter")  # apply
            await pilot.pause(0.2)
            assert not isinstance(app.screen, ThemePicker)
            assert app.theme == "acid"
            assert "theme acid" in app.toast_text()
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["theme"] == "acid"
            again = store_module.SettingsStore(lab)
            assert again.values.theme == "acid"

    run(check())

    fresh = HyperLab(lab_paths=lab)
    assert fresh.theme == "acid"


def test_a_selected_row_acts_on_enter_and_enter_alone_opens_the_picker(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, run_logs=True)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            rows = page.rows()
            assert rows, "the page must show its rows"
            target = next(row for row in rows if page.row_id(row) == "settings-lab-logs")
            target.select()
            await pilot.pause()
            assert target.has_class("-selected")
            assert page.selected_row == "settings-lab-logs"
            await pilot.press("enter")
            await pilot.pause()
            assert app.run_logs is False

    run(check())


def test_settings_hint_bar_shows_several_keys_at_narrow_widths() -> None:
    from rich.cells import cell_len

    from hyperlab import keymap

    for width in (80, 100, 120, 160):
        pairs = keymap.hint_pairs("settings", width)
        assert pairs[-1] == ("?", "keys"), width
        assert len(pairs) >= 3, (width, pairs)
        # The footer wraps; every row of it fits the window.
        for row in keymap.wrap_pairs(pairs, width):
            line = "   ".join(f"{key} {what}" for key, what in row)
            assert cell_len(line) <= width, (width, line)

def test_a_saved_models_file_feeds_the_shell_and_every_page(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab)
    write_models(lab)
    alt = lab.lab_home / "alt-models.json"
    alt.write_text(json.dumps({"models": []}), encoding="utf-8")

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            result = page.edit_paths({"models_file": str(alt)})
            assert result.ok, result.message
            assert app.lab_paths.runtime_models_file == alt
            again = store_module.SettingsStore(lab)
            assert again.values.models_file == str(alt)
            # The Models page asks the shell for its file, so it sees the new one.
            await pilot.press(str(app.page_number("models")))
            await pilot.pause()
            assert app.lab_paths.runtime_models_file == alt

    run(check())

def test_restore_defaults_backs_up_then_resets_settings_build_and_theme(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, tick=4, run_logs=False, theme="paper")
    write_models(lab)
    lab.build_file.write_text(
        json.dumps({"arch": "86", "jobs": "9", "dir": "build-x", "cuda": "13.0"}),
        encoding="utf-8",
    )
    lab.logs_dir.mkdir(parents=True)
    (lab.logs_dir / "one.log").write_text("line", encoding="utf-8")

    page = SettingsPage(
        store_module.SettingsStore(lab),
        topology=four_core_topology(),
        is_running=lambda: False,
    )
    result = page.restore_defaults()
    assert result.ok, result.message
    assert "models, logs and engine backups stay" in result.message

    saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
    assert saved["tick"] == 1
    assert saved["run_logs"] is True
    assert saved["theme"] == "sand"
    assert saved["mode"] == "auto"
    assert saved["cores"] == [] and saved["threads"] == []
    assert saved["lab_home"] == str(lab.lab_home)

    build = json.loads(lab.build_file.read_text(encoding="utf-8"))
    assert build["arch"] == "auto"
    assert build["cuda"] == "auto"
    assert build["dir"] == "build-hyper"
    assert build["jobs"] == "3"  # four cores, one left for the system

    backups = list((lab.lab_home / "backup").glob("defaults-*"))
    assert len(backups) == 1
    assert (backups[0] / "settings.json").is_file()
    assert (backups[0] / "build.json").is_file()

    # Nothing the owner keeps is touched.
    assert lab.runtime_models_file.is_file()
    assert (lab.logs_dir / "one.log").is_file()


def test_restore_defaults_asks_one_question_and_the_lab_stays_open(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, tick=4, theme="paper")

    async def check() -> None:
        from hyperlab.components import Dialog

        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")  # 0 opens the tab at nav; S engages it
            await pilot.pause()
            await pilot.press("z")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            # Enter with no cursor movement takes the safe answer, Cancel.
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, Dialog)
            assert "defaults restored" not in app.toast_text()
            await pilot.press("z")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            await pilot.press("y")
            await pilot.pause(0.2)
            assert not isinstance(app.screen, Dialog)
            assert app.is_running
            assert "defaults restored" in app.toast_text()
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["tick"] == 1 and saved["theme"] == "sand"
            assert app.theme == "sand"

    run(check())


def test_paths_validate_before_save_and_rows_say_where_they_are_stored(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    write_settings(lab)
    page = SettingsPage(
        store_module.SettingsStore(lab),
        topology=four_core_topology(),
        is_running=lambda: False,
    )

    # A relative folder is refused before the store is touched.
    refused = page.edit_paths({"logs_dir": "relative-logs"})
    assert refused.ok is False
    assert "full path" in refused.message
    assert page.store.values.logs_dir == str(lab.logs_dir)

    # The reset text says what it does not delete.
    assert "does not delete model files or launchers" in page.reset_text()

    panel = LabPanel(page.store, path_value="", bin_dir=str(tmp_path / "bin"))

    async def check() -> None:
        async with PanelHarness(panel).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            panel.reload()
            assert "settings.json" in panel_text(panel, "settings-lab-tick")
            assert "restart the server" in panel_text(panel, "settings-lab-paths")
            assert "launchers" in panel_text(panel, "settings-lab-defaults")

    run(check())

    # A full path saves, and the message says what does not move.
    new_logs = tmp_path / "new-logs"
    accepted = page.edit_paths({"logs_dir": str(new_logs)})
    assert accepted.ok, accepted.message
    assert "stay where they are" in accepted.message
    assert not new_logs.exists()
    assert page.store.values.logs_dir == str(new_logs)


def test_the_keep_running_row_saves_and_reaches_the_shell(
    lab: catalog.LabPaths,
) -> None:
    """The one setting that leaves VRAM held must actually reach the app."""
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert app.keep_running is False
            result = page.toggle_keep_running()
            assert result.ok, result.message
            assert page.store.values.keep_running is True
            assert app.keep_running is True
            assert "on" in text(page, "settings-lab-keep")
            assert "leaves the engine running" in result.message
            result = page.toggle_keep_running()
            assert page.store.values.keep_running is False
            assert app.keep_running is False
            assert "unloads the model and stops the server" in result.message

    run(check())
