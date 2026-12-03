"""Preset screens: list, apply, edit, reset and the user presets file."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.editor.presets import (  # noqa: E402
    PRESET_FIELDS,
    PresetEditorScreen,
    PresetScreen,
    shipped_values,
)
from hyperlab.pages.models.presets import PresetPickerScreen  # noqa: E402
from hyperlab.services import models, presets  # noqa: E402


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
        presets_file=catalog.paths().presets_file,
        user_presets_file=home / "presets.json",
    )


def seed_row(tmp: Path) -> tuple[catalog.LabPaths, dict]:
    lab = make_lab(tmp)
    write_gguf(tmp / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp / "models"))
    return lab, models.load_rows(lab).rows[0]


def test_preset_editor_has_the_fifteen_fields() -> None:
    assert len(PRESET_FIELDS) == 15
    assert [item[0] for item in PRESET_FIELDS][:2] == ["ctx", "kv"]
    assert PRESET_FIELDS[-1][0] == "preserve_thinking"


def test_preset_editor_steps_toggles_resets_and_saves(tmp_path: Path) -> None:
    lab, row = seed_row(tmp_path)
    shipped = catalog.paths().presets_file
    before = shipped.read_bytes()
    preset = presets.list_presets(lab, "qwen36")[0]

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            screen = PresetEditorScreen(preset, "qwen36", lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            assert screen.preset_name == preset["name"]
            assert screen.display("ctx") == "131072"
            assert screen.display("kv_whole") == "off"

            screen.step("ctx", 1)
            assert screen.fields["ctx"] == 135168
            screen.step("kv", 1)
            assert screen.fields["kv"] == "q8_0"
            screen.set_value("kv", "q4_0")
            screen.step("kv_whole", 1)
            assert screen.fields["kv_whole"] is True

            assert screen.reset() is True
            assert screen.fields["ctx"] == 131072
            assert screen.fields["kv_whole"] is False
            assert screen.fields["kv_rotate"] is True

            screen.fields["temp"] = 0.7
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert screen.saved
            assert lab.user_presets_file.is_file()
            saved = json.loads(lab.user_presets_file.read_text(encoding="utf-8"))
            entry = next(item for item in saved if item["name"] == preset["name"])
            assert entry["family"] == "qwen36"
            assert entry["fields"]["temp"] == 0.7
            assert entry["note"] == "saved from a launcher"

    asyncio.run(check())
    # The shipped file is read only.
    assert shipped.read_bytes() == before


def test_reset_reads_the_shipped_template_and_unlisted_family_fails(tmp_path: Path) -> None:
    lab, _row = seed_row(tmp_path)
    values = shipped_values(lab, "qwen36", "Qwen3.6 131k")
    assert values["ctx"] == 131072
    assert values["temp"] == 0.6
    # An unknown name falls back to the family's first shipped preset.
    fallback = shipped_values(lab, "qwen36", "no such preset")
    assert fallback["ctx"] == 131072

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            preset = presets.list_presets(lab, "qwen36")[0]
            screen = PresetEditorScreen(preset, "qwen36", lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            assert len(screen.shown()) == 15
            flint = PresetEditorScreen(
                {"name": "Flint 131k", "fields": {}}, "flint", lab
            )
            pilot.app.push_screen(flint)
            await pilot.pause()
            assert all(item[0] != "preserve_thinking" for item in flint.shown())

    asyncio.run(check())


def test_preset_screen_lists_values_applies_and_saves_current(tmp_path: Path) -> None:
    lab, row = seed_row(tmp_path)
    row["ctx"] = 32768
    models.store_row(lab, row)
    shipped = catalog.paths().presets_file
    before = shipped.read_bytes()

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            screen = PresetScreen(row, lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            assert len(screen.presets) == len(presets.list_presets(lab, "qwen36"))
            values = str(screen.query_one("#preset-values").render())
            assert "VALUES" in values and "context" in values

            assert screen.save_current("") is False
            assert screen.save_current("My tuning") is True
            names = [item["name"] for item in presets.list_presets(lab, "qwen36")]
            assert "My tuning" in names
            assert lab.user_presets_file.is_file()

            preset = screen.presets[0]
            screen.apply_answer(preset, True)
            await pilot.pause()
            assert screen.changed
            saved = models.find_row(lab, row["id"])
            assert str(saved["ctx"]) == "131072"
            assert saved["preset"] == preset["name"]
            assert saved["args"]["--max-context"] == "131072"

    asyncio.run(check())
    assert shipped.read_bytes() == before


def test_the_preset_values_fit_80x24(tmp_path: Path) -> None:
    """Every tuning value is reachable at the supported minimum.

    The list is 16 rows; one column under the table would run past the footer
    with no scroll and no status line, so it is packed into columns.
    """
    lab, row = seed_row(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            screen = PresetPickerScreen(row, lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            table = screen.query_one("#preset-table")
            assert table.virtual_size.width <= table.size.width
            values = screen.query_one("#preset-values")
            text = str(values.render())
            assert "VRAM reserve" in text and "extra" in text
            assert len(text.splitlines()) <= values.size.height

    asyncio.run(check())


def test_preset_screen_edit_opens_the_editor(tmp_path: Path) -> None:
    lab, row = seed_row(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            screen = PresetScreen(row, lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            screen.action_edit()
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "PresetEditorScreen"
            for widget in pilot.app.screen.walk_children():
                if not widget.display:
                    continue
                region = widget.region
                if region.width == 0 and region.height == 0:
                    continue
                assert region.right <= 80, f"{widget} leaves the right edge"
                assert region.bottom <= 24, f"{widget} leaves the bottom edge"

    asyncio.run(check())


# --------------------------------------------------------------------------
# Repair round 1: Enter applies, the preset context floor
# --------------------------------------------------------------------------
def test_preset_screen_applies_on_enter(tmp_path: Path) -> None:
    lab, row = seed_row(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            screen = PresetScreen(row, lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            table = screen.query_one("#preset-list")
            assert table.cursor_type == "row"
            await pilot.press("enter")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()
            assert pilot.app.screen is screen

    asyncio.run(check())


def test_the_preset_editor_refuses_a_context_below_the_floor(tmp_path: Path) -> None:
    lab, row = seed_row(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            screen = PresetEditorScreen({"name": "Mine", "fields": {}}, "qwen36", lab)
            pilot.app.push_screen(screen)
            await pilot.pause()
            screen.set_value("ctx", 4096)
            assert screen.fields.get("ctx") in (None, "")
            screen.set_value("ctx", 196608)
            assert int(screen.fields["ctx"]) == 196608
            assert screen.query_one("#p-edit-table").cursor_type == "row"

    asyncio.run(check())
