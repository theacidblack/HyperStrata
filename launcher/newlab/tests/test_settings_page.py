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
from hyperlab.components import ElidedValue  # noqa: E402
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
        "pin": {"kind": "custom", "logical": [4, 6]},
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


def row_note(page: SettingsPage, row_id: str) -> str:
    """The note column of one row: defaults, storage and the changed marker."""
    row = page.query_one(f"#{row_id}", Static).parent
    return str(row.query_one(".hint", Static).render())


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


def test_the_cpu_choice_auto_keeps_the_system_mask_and_custom_sends_one_flag(lab: catalog.LabPaths) -> None:
    """Auto is not an override: it leaves the affinity alone.

    The old panel claimed every launcher was pinned to the Settings mask.  That
    is gone: auto sends no flag and keeps the system or Process Lasso mask, and
    only a custom pin sends one --cpu-threads mask to the launchers that follow
    Settings.
    """
    store = store_module.SettingsStore(lab)
    write_settings(lab, pin={"kind": "auto", "logical": [4, 6]})
    auto_page = SettingsPage(store, topology=four_core_topology(), is_running=lambda: False)
    auto_note = auto_page.cpu_panel.note_text()
    assert "system" in auto_note
    assert "no pin flag" in auto_note
    assert "every launcher" not in auto_note

    write_settings(lab, pin={"kind": "custom", "logical": [4, 6]})
    custom_page = SettingsPage(store_module.SettingsStore(lab), topology=four_core_topology(),
                               is_running=lambda: False)
    custom_note = custom_page.cpu_panel.note_text()
    assert "--cpu-threads" in custom_note
    assert "every launcher" not in custom_note
    assert custom_note != auto_note


def test_every_settings_block_renders(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            # design.md 2.3: a digit opens the tab *and* engages the page.  The
            # old test pressed Enter afterwards; that now acts on the first row.
            page = app.query_one("#page-settings", SettingsPage)
            # Build and Models own the engine and the library; Settings shows
            # neither, so no fact is stated twice.
            assert len(page.query("#settings-engine-path")) == 0
            assert len(page.query("#settings-models-folders")) == 0
            # A value carries no key name and no sentence: it reads alone.
            assert text(page, "settings-lab-tick") == "every 2 s"
            assert "1 to 5 s" in row_note(page, "settings-lab-tick")
            assert "default" not in row_note(page, "settings-lab-tick")
            assert text(page, "settings-lab-theme") == "sand - Space Sand"
            assert "enter previews" in row_note(page, "settings-lab-theme")
            assert "default" not in row_note(page, "settings-lab-theme")
            assert text(page, "settings-lab-paths") == "7 paths"
            assert text(page, "settings-lab-defaults") == "restore shipped settings"
            assert "copies settings and build to backup" in row_note(
                page, "settings-lab-defaults"
            )
            assert text(page, "settings-lab-logs") == "on"
            assert "off keeps none" in row_note(page, "settings-lab-logs")
            assert text(page, "settings-lab-command") in {"installed", "off"}
            assert text(page, "settings-cpu-selection") == "4,6"
            assert text(page, "settings-cpu-use").startswith("2 of 8")
            assert text(page, "settings-cpu-cores") == (
                "4 physical cores, 8 logical threads"
            )
            assert text(page, "settings-cpu-flag").startswith("--cpu-threads")
            assert text(page, "settings-cpu-source") in {
                "saved mask",
                "default, no settings file",
            }
            assert "one logical mask" in text(page, "settings-cpu-note").lower()
            # The page shows one group at a time and the strip names them all.
            assert page.category == "all"
            chips = [
                str(chip.render()) for chip in page.query_one("#settings-categories").chips.values()
            ]
            assert chips == [
                "All",
                "Behaviour",
                "Files",
                "Performance",
                "Maintenance",
            ]

    run(check())


def test_engine_copies_are_not_duplicated_on_settings(lab: catalog.LabPaths) -> None:
    """Build owns the engine rows; Settings keeps no copy of them."""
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert len(page.query("#settings-engine-kept")) == 0
            # The action still exists for the key path and reads the real copies.
            assert len(page.backups()) == 2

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


def panel_note(panel: LabPanel, row_id: str) -> str:
    row = panel.query_one(f"#{row_id}", Static).parent
    return str(row.query_one(".hint", Static).render())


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
            assert panel_text(panel, "settings-lab-tick") == "every 3 s"
            assert "1 to 5 s" in panel_note(panel, "settings-lab-tick")
            assert "default" not in panel_note(panel, "settings-lab-tick")
            assert panel_text(panel, "settings-lab-logs") == "off"
            assert panel_note(panel, "settings-lab-logs") == (
                "each run writes one file; off keeps none"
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
            # design.md 2.3: the digit already engages the page, so no Enter.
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
            # design.md 2.3: the digit already engages the page, so no Enter.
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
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

            await pilot.pause(0.2)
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
    write_settings(
        lab,
        custom_key={"kept": True},
        pin={"kind": "custom", "logical": [0, 2]},
        tick=4,
    )
    values = store_module.SettingsStore(lab).values
    assert values.pin.kind == "custom"
    assert values.pin.logical == (0, 2)
    assert values.tick == 4
    assert values.run_logs is True

    store = store_module.SettingsStore(lab)
    assert store.set_tick(5) == 5
    assert store.set_run_logs(False) is False
    assert store.save() == ""
    saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
    assert saved["custom_key"] == {"kept": True}
    assert saved["tick"] == 5 and saved["run_logs"] is False
    assert saved["pin"] == {"kind": "custom", "logical": [0, 2]}


def test_cpu_pin_is_saved_as_one_logical_mask(lab: catalog.LabPaths) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert page.set_cpu("threads", (), (0, 2)).ok
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["pin"] == {"kind": "custom", "logical": [0, 2]}
            assert page.cpu_panel.selection().flag_text == "--cpu-threads 0,2"
            assert page.set_cpu("threads", (), (4, 6)).ok
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["pin"] == {"kind": "custom", "logical": [4, 6]}
            assert page.set_cpu("auto", (), ()).ok
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["pin"]["kind"] == "auto"
            assert page.cpu_panel.selection().flag_text == ""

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
    # V-SET-06: Settings shows only its own state; model counts belong to
    # Models, so the sentence points there instead of counting folders.
    assert "model folders are on the Models tab" in sentence


def test_settings_has_the_old_sections_in_order(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            titles = [str(node.render()) for node in page.query("Static.section")]
            assert titles == [
                "BEHAVIOUR",
                "FILES",
                "PERFORMANCE",
                "MAINTENANCE",
            ]
            # The engine path is whole in the row, not cut to its first twelve
            # cells; the painted line may elide the middle to fit its column.
            value = page.query_one("#settings-path-engine_file", ElidedValue)
            assert value.full_text == str(lab.engine_file)
            painted = str(value.render())
            assert len(painted) <= int(value.size.width)
            if len(str(lab.engine_file)) > int(value.size.width):
                assert "\u2026" in painted
                assert painted.startswith(str(lab.engine_file)[:2])
                assert painted.endswith(str(lab.engine_file)[-4:])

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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            # One scroll context: the table of rows scrolls, the head and the
            # scroll line stay put, so the "rows below" line is always visible.
            assert page.styles.overflow_y == "hidden"
            assert page.query_one(".settings-body").styles.overflow_y == "auto"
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
    pin = store.set_pin([0, 4])
    assert pin.logical == (0, 4)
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
    assert values.pin.kind == "custom"
    assert values.pin.logical == (0, 4)
    assert values.tick == 4
    assert values.run_logs is False
    assert values.theme == "acid"
    assert again.paths().lab_home == home


def test_enter_opens_the_cpu_picker_and_the_mask_is_saved(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            # Enter acts on the selected row only (V-SET-03): with no row
            # selected it says so and opens nothing.
            page.selected_row = ""
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ != "CpuPicker"
            assert "no row is selected" in page.last_message
            # Select the CPU row, then Enter opens the picker.
            page.selected_row = "settings-cpu-kind"
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "CpuPicker"
            picker = app.screen
            # The migrated mask is the two saved cores' first threads.
            assert picker.threads == {4, 6}
            # Add thread 0, then save.
            picker.query_one("#cpu-options").highlighted = 0
            await pilot.press("space")
            await pilot.pause()
            await pilot.press("ctrl+s")  # save and close
            await pilot.pause(0.2)

            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["pin"] == {"kind": "custom", "logical": [0, 4, 6]}
            again = store_module.SettingsStore(lab)
            assert again.values.pin.logical == (0, 4, 6)
            assert page.store.values.pin.logical == (0, 4, 6)

    run(check())


def test_space_toggles_the_selected_row_and_plus_minus_step_the_tick(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, tick=2, run_logs=True)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            # design.md 2.3: the digit already engages the page, so no Enter.
            page = app.query_one("#page-settings", SettingsPage)
            # Space acts on the row under the cursor, not on a fixed setting.
            target = next(
                row for row in page.rows() if page.row_id(row) == "settings-lab-logs"
            )
            target.select()
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            assert app.run_logs is False
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["run_logs"] is False
            assert "run logs" in app.toast_text()

            # On a row that is not a toggle, Space opens that row instead.
            theme = next(
                row for row in page.rows() if page.row_id(row) == "settings-lab-theme"
            )
            theme.select()
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            assert type(app.screen).__name__ == "ThemePicker"
            await pilot.press("escape")
            await pilot.pause(0.2)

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
            # design.md 2.3: the digit already engages the page, so no Enter.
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            assert app.theme == "sand"
            await pilot.press("y")
            await pilot.pause()
            assert app.theme == "acid"
            assert "theme acid" in app.toast_text()
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["theme"] == "acid"
            page = app.query_one("#page-settings", SettingsPage)
            assert text(page, "settings-lab-theme") == "acid - Acid Green"
            assert "enter previews" in row_note(page, "settings-lab-theme")
            assert "default" not in row_note(page, "settings-lab-theme")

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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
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
    assert saved["pin"] == {"kind": "auto", "logical": []}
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
            await pilot.press("enter")  # the digit shows the page; Enter engages it
            await pilot.pause()
            await pilot.press("z")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            # Enter with no cursor movement takes the safe answer, Cancel.
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, Dialog)
            assert "defaults restored" not in app.toast_text()
            await pilot.pause(0.2)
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


def test_pathyper_validate_before_save_and_rows_say_where_they_are_stored(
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

    pathyper_panel = page.pathyper_panel
    maintenance = page.maintenance_panel

    async def check() -> None:
        async with PanelHarness(pathyper_panel).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            pathyper_panel.reload()
            assert "settings.json" in panel_text(pathyper_panel, "settings-paths-note")
            assert "next run" in panel_text(pathyper_panel, "settings-paths-note")
            # An unchanged path says only its role; "default" is not a badge.
            note = panel_note(pathyper_panel, "settings-path-lab_home")
            assert "settings, logs, runs" in note
            assert "default" not in note
        async with PanelHarness(maintenance).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            maintenance.reload()
            assert "backup" in panel_note(maintenance, "settings-lab-defaults")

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
            await pilot.press("enter")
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


# --------------------------------------------------------------------------
# Repair round 2: two levels, save feedback, changed rows, columns, 80x24
# --------------------------------------------------------------------------
def test_tab_level_enter_opens_the_page_and_never_runs_a_row(
    lab: catalog.LabPaths,
) -> None:
    """One Enter at the tab row opens Settings; it does not open a dialog.

    A row action may push a screen.  Enter at the tab row must not run it from
    inside the shell's key handler; the page has the same two levels as every
    other page: Enter opens, the next Enter acts.
    """
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            # design.md 2.3: a digit opens the tab *and* engages the page.  This
            # used to assert "nav" and wait for an Enter to open it.
            assert app.focus_level == "page"
            page = app.query_one("#page-settings", SettingsPage)
            # Escape climbs back to the tab row without changing a row.
            await pilot.press("escape")
            await pilot.pause()
            assert app.focus_level == "nav"
            before_tick = page.store.values.tick
            await pilot.press("enter")
            await pilot.pause()
            # Nothing was pushed over the page and the screens settled; Enter
            # at the tab row opens the page and never runs the selected row.
            assert type(app.screen).__name__ == "Screen"
            assert app.focus_level == "page"
            assert page.selected_row == page.row_id(page.rows()[0])
            assert page.store.values.tick == before_tick

            # The next Enter is the one that acts on the selected row.  The
            # first row is the refresh choice, so it steps the tick.
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "Screen"
            assert page.store.values.tick != before_tick

            # A row whose action opens a screen still opens it on Enter.
            target = next(
                row for row in page.rows() if page.row_id(row) == "settings-lab-paths"
            )
            target.select()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert type(app.screen).__name__ == "PathsEditor"
            await pilot.press("escape")
            await pilot.pause()

            # Every row action returns and the page still takes a movement key:
            # the tick action used to freeze the loop on the refresh row.
            await pilot.press("t")
            await pilot.pause()
            assert "refresh every" in app.toast_text()
            chosen = page.selected_row
            await pilot.press("s")  # WASD is movement: down one row
            await pilot.pause()
            assert page.selected_row != chosen
            assert type(app.screen).__name__ == "Screen"

    run(check())


def test_ctrl_s_always_reports_whether_the_file_was_written(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, tick=2)
    page = SettingsPage(
        store_module.SettingsStore(lab),
        topology=four_core_topology(),
        is_running=lambda: False,
    )
    page.store.set_tick(4)
    saved = page.save()
    assert saved.ok, saved.message
    assert "settings saved to settings.json" in saved.message
    assert page.last_message == saved.message

    # A second Ctrl+S with nothing changed still answers; it never goes quiet.
    page.action_save()
    assert "nothing to save" in page.last_message
    assert "settings.json" in page.last_message


def test_rows_mark_what_changed_since_load_and_clear_after_save(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    write_settings(lab, tick=2)
    store = store_module.SettingsStore(lab)
    panel = LabPanel(store, path_value="", bin_dir=str(tmp_path / "bin"))

    before = panel.row_texts()
    assert not [row for row, (_v, note) in before.items() if "changed" in note]

    store.set_tick(4)
    after = panel.row_texts()
    assert after["settings-lab-tick"][0] == "every 4 s"
    changed = [row for row, (_v, note) in after.items() if "changed" in note]
    assert changed == ["settings-lab-tick"]
    assert after["settings-lab-tick"][1].startswith("changed, not saved")
    assert store.is_changed("tick") and not store.is_changed("theme")
    assert store.changed_keys() == ("tick",)

    # Saving clears the marker and the store remembers the new baseline.
    assert store.save() == ""
    assert store.changed_keys() == ()
    assert not [row for row, (_v, note) in panel.row_texts().items() if "changed" in note]


def test_a_row_value_reads_alone_and_names_no_key(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    from hyperlab.pages.settings.panels.cpu.panel import CpuPanel
    from hyperlab.pages.settings.panels.maintenance.panel import MaintenancePanel

    write_settings(lab, tick=3, run_logs=False)
    store = store_module.SettingsStore(lab)
    texts = {
        **LabPanel(store, path_value="", bin_dir=str(tmp_path / "bin")).row_texts(),
        **CpuPanel(store, four_core_topology()).row_texts(),
        **MaintenancePanel().row_texts(),
    }
    assert texts["settings-lab-tick"][0] == "every 3 s"
    assert texts["settings-lab-command"][0] in {"off", "installed"}
    assert texts["settings-lab-defaults"][0] == "restore shipped settings"
    assert texts["settings-cpu-selection"][0] == "4,6"
    # Notes carry defaults and storage, never a key letter that the bindings
    # do not have (the page used to say "T changes", "V versions", "Z restores").
    for row_id, (value, note) in texts.items():
        words = f"{value} {note}"
        assert not re.search(r"(?<!\w)[A-Z](?!\w)", words), (row_id, words)
        for stale in ("T changes", "V versions", "Z restores", "P installs", "P removes"):
            assert stale not in words, (row_id, words)


def test_80x24_says_how_many_rows_are_hidden_and_scrolls_by_key(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            body = page.query_one(".settings-body")
            first = page.scroll_hint()
            assert "below" in first and "PgUp/PgDn" in first
            assert body.scroll_offset.y == 0

            # PgDn moves the rows, and the line says rows are now above.
            await pilot.press("pagedown")
            await pilot.pause()
            assert body.scroll_offset.y > 0
            assert "above" in page.scroll_hint()

            # s keeps moving the cursor through the hidden rows.
            before = page.selected_row
            for _ in range(3):
                await pilot.press("s")
                await pilot.pause()
            assert page.selected_row != before
            assert type(app.screen).__name__ == "Screen"

    run(check())

def test_an_unsaved_change_is_named_on_the_filter_line(
    lab: catalog.LabPaths,
) -> None:
    """The page says its own save state without reading the shell status row."""
    store = store_module.SettingsStore(lab)
    page = SettingsPage(store, topology=four_core_topology(), is_running=lambda: False)
    assert "unsaved" not in page.filter_line_text()
    store.set_tick(3)
    assert "unsaved changes" in page.filter_line_text()


def test_exactly_one_settings_row_is_marked_after_moving_between_panels(
    lab: catalog.LabPaths,
) -> None:
    """The old clear walked one panel only, so two panels showed a cursor."""
    from hyperlab.pages.settings.report import KvRow

    write_settings(lab)
    write_models(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press(str(app.page_number("settings")))
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            rows = list(page.query(KvRow))
            assert len(rows) > 2
            first = rows[0]
            second = next(row for row in rows if row.parent is not first.parent)
            first.select()
            await pilot.pause()
            assert len(page.query("KvRow.-selected")) == 1
            second.select()
            await pilot.pause()
            marked = list(page.query("KvRow.-selected"))
            assert len(marked) == 1 and marked[0] is second

    asyncio.run(check())
