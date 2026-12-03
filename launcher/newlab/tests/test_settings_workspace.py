"""Settings workspace: groups, find, real action rows, CPU truth, validation.

These tests guard the 2026-12-03 redesign.  Each one fails when its behaviour
is reverted.  Whole-shell tests are marked ``slow``; the panel and picker
tests mount one screen only.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (NEWLAB_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_engine_wiring import make_paths  # noqa: E402

from hyperlab import catalog  # noqa: E402
from hyperlab import keymap  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components import Dialog  # noqa: E402
from hyperlab.pages.settings import store as store_module  # noqa: E402
from hyperlab.pages.settings.page import CATEGORIES, SettingsPage  # noqa: E402
from hyperlab.pages.settings.panels.cpu.panel import CpuPanel  # noqa: E402
from hyperlab.pages.settings.panels.cpu.picker import CpuPicker  # noqa: E402
from hyperlab.pages.settings.panels.maintenance.panel import MaintenancePanel  # noqa: E402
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


def eight_core_topology() -> topo.Topology:
    return topo.parse_windows(
        [
            {"efficiency": 1, "threads": [index * 2, index * 2 + 1]}
            for index in range(8)
        ],
        groups=1,
        logical=16,
    )


def write_settings(lab: catalog.LabPaths, **overrides) -> None:
    data = {
        "mode": "cores",
        "cores": [2, 3],
        "threads": [4, 6],
        "tick": 2,
        "run_logs": True,
    }
    data.update(overrides)
    lab.settings_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def text(page: SettingsPage, row_id: str) -> str:
    return str(page.query_one(f"#{row_id}", Static).render())


def row(page: SettingsPage, row_id: str):
    return next(item for item in page.rows() if page.row_id(item) == row_id)


class PanelHarness(App):
    """A minimal host for one settings panel."""

    def __init__(self, panel) -> None:
        super().__init__()
        from hyperlab.tokens import palette
        from hyperlab.tokens.theme import build_themes

        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME
        self.panel = panel

    def compose(self):
        yield self.panel


class PickerHarness(App):
    """A minimal host for the modal picker."""

    def __init__(self, picker: CpuPicker) -> None:
        super().__init__()
        from hyperlab.tokens import palette
        from hyperlab.tokens.theme import build_themes

        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME
        self.picker = picker

    def compose(self):
        yield Static("base")

    def on_mount(self) -> None:
        self.push_screen(self.picker)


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


@pytest.mark.slow
def test_the_strip_lists_the_groups_and_bracket_keys_change_them(lab: catalog.LabPaths) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            strip = page.query_one("#settings-categories")
            assert [chip.key for chip in strip.chips.values()] == [
                key for key, _label in CATEGORIES
            ]
            assert page.category == "all"
            assert page.rows(), "all groups are shown at first"

            await pilot.press("j")
            await pilot.pause()
            assert page.category == "behaviour"
            visible = {page.row_id(item) for item in page.rows()}
            assert visible and all(item.startswith("settings-lab-") for item in visible)
            assert "settings-engine-path" not in visible
            assert strip.chips["behaviour"].has_class("-active")

            await pilot.press("j")
            await pilot.pause()
            assert page.category == "files"
            assert "settings-engine-path" not in {page.row_id(item) for item in page.rows()}

            await pilot.press("k")
            await pilot.pause()
            assert page.category == "behaviour"

    run(check())


@pytest.mark.slow
def test_find_filters_every_group_and_escape_clears_it(lab: catalog.LabPaths) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)

            await pilot.press("slash")
            await pilot.pause()
            assert type(app.screen).__name__ == "SearchPrompt"
            await pilot.press(*"backup")
            await pilot.press("enter")
            await pilot.pause()
            assert page.query_text == "backup"
            rows = page.rows()
            assert rows, "the find must return the backup rows"
            for item in rows:
                assert "backup" in item.search_text()
            assert 'find "backup"' in str(page.query_one("#settings-filter").render())

            await pilot.press("escape")
            await pilot.pause()
            assert page.query_text == ""
            assert app.focus_level == "page", "the first Esc clears the find only"
            assert page.row_visible("settings-lab-tick")

    run(check())


@pytest.mark.slow
def test_engine_actions_are_rows_and_enter_reaches_the_real_action(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(160, 48)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            for row_id, kind in (
                ("settings-engine-update", "action"),
                ("settings-engine-build", "action"),
                ("settings-engine-versions", "action"),
                ("settings-engine-restore", "danger"),
                ("settings-engine-probe", "action"),
            ):
                assert row(page, row_id).kind == kind

            calls: list[str] = []
            page.action_update_engine = lambda: calls.append("update")
            page.action_source_build = lambda: calls.append("build")
            page.action_versions = lambda: calls.append("versions")
            page.action_probe_engine = lambda: calls.append("probe")
            for row_id, name in (
                ("settings-engine-update", "update"),
                ("settings-engine-build", "build"),
                ("settings-engine-versions", "versions"),
                ("settings-engine-probe", "probe"),
            ):
                target = row(page, row_id)
                target.select()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert calls[-1] == name, (row_id, calls)

    run(check())


@pytest.mark.slow
def test_restore_asks_before_it_replaces_the_engine(lab: catalog.LabPaths) -> None:
    write_settings(lab)
    lab.backup_dir.mkdir(parents=True, exist_ok=True)
    backup = lab.backup_dir / "hyper-2026-12-01-1000.exe"
    backup.write_bytes(b"older")
    page = SettingsPage(
        store_module.SettingsStore(lab),
        topology=four_core_topology(),
        is_running=lambda: False,
    )

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            await pilot.press("B")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            body = str(app.screen.query_one(".dialog-body", Static).render())

            title = str(app.screen.query_one(".dialog-title", Static).render())

            assert backup.name in title + body
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, Dialog)

    run(check())


def test_the_cpu_panel_shows_the_pin_the_run_really_gets(lab: catalog.LabPaths) -> None:
    # "all" saves cores from 0, but the run replaces a pin on a system core.
    write_settings(lab, mode="all", cores=[0, 1, 2, 3], threads=[])
    panel = CpuPanel(store_module.SettingsStore(lab), eight_core_topology())
    effective, repaired = panel.effective()
    assert repaired is True
    assert effective.mode == "cores"
    assert effective.cores == (2, 3, 4, 5, 6, 7)
    texts = panel.row_texts()
    assert texts["settings-cpu-flag"][0] == "--cpu-cores 2,3,4,5,6,7"
    assert "run uses the default cores" in texts["settings-cpu-flag"][1]

    write_settings(lab, mode="cores", cores=[2, 3], threads=[])
    panel = CpuPanel(store_module.SettingsStore(lab), eight_core_topology())
    effective, repaired = panel.effective()
    assert repaired is False
    assert effective.cores == (2, 3)

    lines = panel.map_lines(120)
    assert any("sys" in line for line in lines)
    assert any("pin" in line for line in lines)


def test_the_cpu_picker_states_the_cap_and_refuses_to_drop_cores() -> None:
    topology = four_core_topology()
    selection = topo.resolve_selection(topology, "cores", [2, 3], [])
    picker = CpuPicker(topology, selection)

    async def check() -> None:
        async with PickerHarness(picker).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            assert picker.mode == "cores"
            assert "limit" in str(picker.query_one("#cpu-counts").render())
            # core 0 and 1 are free; add both.  The cap is 1 core on a four-core
            # CPU because two cores stay with the system and 80% also applies.
            cap = topo.core_cap(topology)
            assert cap == 2
            # The saved two cores already fill the cap; the picker must refuse
            # a third rather than slice a list at save.
            await pilot.press("space")
            await pilot.pause()
            assert str(picker.query_one("#cpu-message").render())
            assert len(picker.cores) <= cap
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert not isinstance(picker.app.screen, CpuPicker)

    run(check())


@pytest.mark.slow
def test_the_paths_form_keeps_a_refused_value_on_screen(tmp_path: Path, lab: catalog.LabPaths) -> None:
    write_settings(lab)
    page = SettingsPage(
        store_module.SettingsStore(lab),
        topology=four_core_topology(),
        is_running=lambda: False,
    )

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            page.action_edit_paths("logs_dir")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "PathsEditor"
            assert getattr(app.focused, "id", "") == "field-logs_dir"
            app.screen.query_one("#field-logs_dir").value = "relative-logs"
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert type(app.screen).__name__ == "PathsEditor", "a refused path must keep the form"
            assert "full path" in str(app.screen.query_one("#paths-error").render())
            assert getattr(app.focused, "id", "") == "field-logs_dir"
            await pilot.press("escape")
            await pilot.pause()
            assert page.store.values.logs_dir == str(lab.logs_dir)

    run(check())


def test_a_toggle_row_paints_a_checkbox_and_one_marker_function_owns_it(
    tmp_path: Path, lab: catalog.LabPaths
) -> None:
    write_settings(lab, run_logs=True, boot_anim=False)
    store = store_module.SettingsStore(lab)
    panel = __import__(
        "hyperlab.pages.settings.panels.lab.panel", fromlist=["LabPanel"]
    ).LabPanel(store, path_value="", bin_dir=str(tmp_path / "bin"))

    async def check() -> None:
        async with PanelHarness(panel).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            panel.reload()
            markers = {
                row_id: str(
                    panel.query_one(f"#{row_id}", Static).parent.query_one(".marker").render()
                )
                for row_id in ("settings-lab-logs", "settings-lab-boot", "settings-lab-keep")
            }
            assert markers == {
                "settings-lab-logs": "[x]",
                "settings-lab-boot": "[ ]",
                "settings-lab-keep": "[ ]",
            }
            # The label sits beside the marker, never on top of it.
            for row_id in markers:
                parent = panel.query_one(f"#{row_id}", Static).parent
                marker = parent.query_one(".marker").region
                label = parent.query_one(".label").region
                value = panel.query_one(f"#{row_id}", Static).region
                assert marker.right <= label.x, (row_id, marker, label)
                assert label.right <= value.x, (row_id, label, value)

    run(check())

    from hyperlab.pages.settings.report import marker_text

    assert marker_text("toggle", True) == "[x]"
    assert marker_text("toggle", False) == "[ ]"
    assert marker_text("danger") == "!"
    assert marker_text("action") == ">"
    assert marker_text("choice") == "~"


@pytest.mark.slow
def test_space_follows_the_cursor_and_never_touches_a_different_setting(
    lab: catalog.LabPaths,
) -> None:
    write_settings(lab, run_logs=True, boot_anim=False)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            target = row(page, "settings-lab-boot")
            target.select()
            await pilot.pause()
            await pilot.press("space")
            await pilot.pause()
            assert page.store.values.boot_anim is True
            assert page.store.values.run_logs is True, "space must not touch run logs"
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["boot_anim"] is True and saved["run_logs"] is True

    run(check())


@pytest.mark.slow
def test_maintenance_rows_are_danger_rows_and_ask_first(lab: catalog.LabPaths) -> None:
    panel = MaintenancePanel()
    texts = panel.row_texts()
    assert set(texts) == {"settings-lab-defaults", "settings-reset-data"}
    for _row_id, (_value, note) in texts.items():
        assert "asks first" in note

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            for row_id in ("settings-lab-defaults", "settings-reset-data"):
                target = row(page, row_id)
                assert target.kind == "danger"
                target.select()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(app.screen, Dialog), row_id
                await pilot.press("escape")
                await pilot.pause()

    run(check())


@pytest.mark.slow
def test_a_group_and_a_find_write_nothing_to_disk(lab: catalog.LabPaths) -> None:
    write_settings(lab, tick=2)
    before = lab.settings_file.read_text(encoding="utf-8")

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.action_show_page("settings")
            await pilot.pause()
            page = app.query_one("#page-settings", SettingsPage)
            page.set_category("performance")
            page.set_query("theme")
            await pilot.pause()
            after = lab.settings_file.read_text(encoding="utf-8")
            assert after == before

    run(check())

def test_every_settings_key_has_one_action_and_never_shadows_wasd() -> None:
    rows = keymap.screen_keys("settings")
    keys = [row.key for row in rows]
    assert len(keys) == len(set(keys)), "a key is declared twice"
    assert not ({"w", "a", "s", "d"} & set(keys)), "WASD stays movement"
    for row in rows:
        assert row.action, row.key
        assert callable(getattr(SettingsPage, f"action_{row.action}", None)), row

    page_keys = set(keys)
    app_keys = {str(binding.key) for binding in HyperLab.BINDINGS}
    shadows = set(keymap.SOFT_SHADOWS["settings"])
    assert page_keys & app_keys <= shadows, page_keys & app_keys - shadows


def test_the_settings_footer_repeats_no_key_and_fits_every_width() -> None:
    from rich.cells import cell_len

    for width in (80, 100, 120, 160):
        pairs = keymap.hint_pairs("settings", width)
        labels = [key for key, _what in pairs]
        assert len(labels) == len(set(labels)), (width, labels)
        assert pairs[-1] == ("?", "keys")
        for line in keymap.wrap_pairs(pairs, width, max_rows=2):
            text = "   ".join(f"{key} {what}" for key, what in line)
            assert cell_len(text) <= width, (width, text)


def test_the_cpu_picker_keeps_wasd_for_movement_and_enter_toggles_once() -> None:
    bindings = {binding.key: str(binding.action) for binding in CpuPicker.BINDINGS}
    keys = list(bindings)
    assert len(keys) == len(set(keys)), keys
    assert bindings["w"] == "move(-1)"
    assert bindings["s"] == "move(1)"
    assert "a" not in bindings and "d" not in bindings
    assert bindings.get("enter") == "toggle"

    topology = four_core_topology()
    selection = topo.resolve_selection(topology, "cores", [2], [])
    picker = CpuPicker(topology, selection)

    async def check() -> None:
        async with PickerHarness(picker).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            # One Enter adds one core.  A double toggle would leave {2}.
            assert picker.cores == {0, 2}, picker.cores
            # s moves down and never saves.
            picker.query_one("#cpu-options").highlighted = 0
            await pilot.press("s")
            await pilot.pause()
            assert picker.query_one("#cpu-options").highlighted == 1
            assert isinstance(picker.app.screen, CpuPicker)

    run(check())
