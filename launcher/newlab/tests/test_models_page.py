"""Models page: the table fills the width and the detail stays under it.

Also: a reload after a write keeps the model the user was on, so the detail
block never silently changes subject.
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.models.panels.model_detail.panel import DetailPanel  # noqa: E402
from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel  # noqa: E402
from hyperlab.services import models  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    home = tmp / "lab"
    dev = tmp / "dev"
    home.mkdir(parents=True, exist_ok=True)
    return replace(
        catalog.paths(),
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
        packs_dir=home / "packs",
    )


def seed(tmp: Path) -> catalog.LabPaths:
    lab = make_lab(tmp)
    folder = tmp / "models"
    write_gguf(folder / "Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_M.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "mmproj-Q8_0.gguf", "clip")
    models.scan_folder(lab, str(folder))
    return lab


def run(coro):
    return asyncio.run(coro)


def test_detail_sits_under_the_table_and_the_table_takes_the_slack(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            detail = page.query_one(DetailPanel)
            assert detail.region.y > table.region.bottom
            assert detail.region.bottom <= 36
            assert table.region.right <= page.region.right
            assert table.virtual_size.width <= table.size.width
            assert page.region.right <= 120
            labels = [column.label.plain for column in table.columns.values()]
            assert labels == ["MODEL", "FAMILY", "SIZE", "STATE"]
            assert str(page.query_one("#models-ready").render()) == "2 of 2 ready"

    run(check())


def test_a_reload_after_a_write_keeps_the_selected_model(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            panel = page.query_one(ModelTablePanel)
            assert len(panel.rows) >= 2
            second = panel.rows[1]
            page.select(str(second["id"]))
            await pilot.pause()

            page.action_pictures()
            await pilot.pause()

            current = panel.current_row()
            assert current is not None
            assert str(current["id"]) == str(second["id"])
            assert page.query_one("#models-table").cursor_row == 1
            shown = str(page.query_one("#models-path").render())
            assert str(second["name"]) in shown
            assert "pictures" in str(page.query_one("#models-summary").render())

    run(check())


# --------------------------------------------------------------------------
# Repair round 1: Enter acts, the context floor, failed writes, the pickers
# --------------------------------------------------------------------------
def test_enter_on_the_focused_table_opens_the_editor(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            table = pilot.app.query_one("#models-table")
            assert table.cursor_type == "row"
            table.focus()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
            assert pilot.app.query_one("#page-host").current == "page-editor"

    run(check())


def test_the_context_floor_is_enforced_by_the_page(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            before = models.load_rows(lab).rows[0]
            result = page.set_context(4096)
            assert result.ok is False
            assert "131072" in result.message
            after = models.load_rows(lab).rows[0]
            assert str(after.get("ctx")) == str(before.get("ctx"))
            assert page.set_context(131072).ok

    run(check())


def test_a_failed_catalog_write_is_a_failure_not_a_success(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    from hyperlab.services.catalog_store import WriteFailure

    def refused(_lab, _rows):
        return WriteFailure(
            Path(_lab.runtime_models_file),
            "the model list could not be saved in the lab folder: access denied.",
        )

    monkeypatch.setattr(models, "save_rows", refused)
    result = models.scan_folder(lab, str(folder))
    assert result.ok is False
    assert result.added == []
    assert "could not be saved" in result.text
    assert models.load_rows(lab).rows == []


def test_the_picker_enters_and_closes_with_backspace(tmp_path: Path) -> None:
    from hyperlab.pages.models.picker import GgufPickerScreen

    lab = seed(tmp_path)
    files = models.discovered_files(lab)
    assert files

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            picker = GgufPickerScreen(files)
            pilot.app.push_screen(picker)
            await pilot.pause()
            table = picker.query_one("#gguf-table")
            assert table.cursor_type == "row"
            await pilot.press("end")
            await pilot.pause()
            assert table.cursor_row == table.row_count - 1
            await pilot.press("home")
            await pilot.pause()
            assert table.cursor_row == 0
            await pilot.press("backspace")
            await pilot.pause()
            assert pilot.app.screen is not picker

    run(check())


def test_the_preset_and_context_pickers_apply_on_enter(tmp_path: Path) -> None:
    from hyperlab.pages.models.presets import ContextScreen, PresetPickerScreen

    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            row = models.load_rows(lab).rows[0]
            presets = PresetPickerScreen(row, lab)
            pilot.app.push_screen(presets)
            await pilot.pause()
            assert presets.query_one("#preset-table").cursor_type == "row"
            await pilot.press("enter")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("escape")
            await pilot.pause()

            context = ContextScreen(row)
            pilot.app.push_screen(context)
            await pilot.pause()
            assert context.query_one("#context-table").cursor_type == "row"
            await pilot.press("enter")
            await pilot.pause()
            assert pilot.app.screen is not context

    run(check())


def test_the_list_keeps_the_cursor_on_screen_to_the_last_row(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    for index in range(40):
        write_gguf(folder / f"Qwen3.6-{index:02d}-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(folder))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            table = pilot.app.query_one("#models-table")
            await pilot.press("down")
            await pilot.pause(0.2)
            for _ in range(4):
                await pilot.press("pagedown")
                await pilot.pause(0.1)
            await pilot.press("end")
            await pilot.pause(0.3)
            assert table.cursor_row == table.row_count - 1
            # The detail under the table re-wraps as rows change; the table
            # must not spring back to the top and leave the cursor off screen.
            assert table.scroll_y > 0
            assert table.scroll_y <= table.max_scroll_y

    run(check())


def test_an_empty_scan_keeps_its_reason_and_the_next_key_on_screen(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "llama-3-8b.gguf", "llama")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            result = page.scan(str(folder))
            await pilot.pause(0.3)
            assert result.ok is False
            note = str(page.query_one("#models-empty-note").render())
            assert "llama" in note
            assert "N adds a launcher" in note
            assert "O scans" in note

    run(check())


def test_a_scan_counts_every_file_and_says_why_one_was_refused(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-A-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Qwen-B-Q5.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Flint-40B-Q4.gguf", "flint")
    write_gguf(folder / "Inkling-2-Mini-Loop.gguf", "inkling2_loop")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")

            first = page.scan(str(folder))
            await pilot.pause(0.3)
            assert first.ok
            # Three rows landed; the loop file is refused and is still counted,
            # with its reason, in the one summary line under the list.
            assert "added 3" in first.message
            assert "1 refused" in first.message
            assert "loop" in first.message
            note = str(page.query_one("#models-note").render())
            assert "added 3" in note
            assert "1 refused" in note
            rows = models.load_rows(lab).rows
            assert len(rows) == 3

            second = page.scan(str(folder))
            await pilot.pause(0.3)
            assert "added 0" in second.message
            assert "3 already listed" in second.message
            assert "1 refused" in second.message
            assert len(models.load_rows(lab).rows) == 3

            qwen = next(row for row in rows if "Qwen-A" in str(row.get("name")))
            page.select(str(qwen["id"]))
            await pilot.pause()
            summary = str(page.query_one("#models-summary").render())
            detail = str(page.query_one("#models-detail").render())
            assert "Qwen" in summary
            assert "ctx" in summary
            assert "131072" in summary
            assert "ready" in detail

    run(check())


def test_a_scan_while_one_runs_says_the_list_is_usable(tmp_path: Path) -> None:
    lab = seed(tmp_path)
    folder = str(tmp_path / "models")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")

            note = page.begin_scan(folder)
            await pilot.pause()
            assert "scanning" in note
            assert "usable" in note
            assert "usable" in str(page.query_one("#models-ready").render())
            assert "SCANNING" in page.status

            again = page.scan(folder)
            await pilot.pause()
            assert again.ok is False
            assert "already running" in again.message
            assert "usable" in again.message
            assert len(models.load_rows(lab).rows) == 2

            page.end_scan()
            await pilot.pause()
            assert page.status.startswith("MODELS ")

    run(check())


def test_the_same_folder_by_relative_and_full_path_is_not_added_twice(
    tmp_path: Path, monkeypatch
) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    monkeypatch.chdir(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            page.scan("models")
            await pilot.pause(0.2)
            page.scan(str(folder))
            await pilot.pause(0.2)
            rows = models.load_rows(lab).rows
            assert len(rows) == 1

    run(check())


def test_the_editor_declares_its_own_key_rows() -> None:
    from hyperlab import keymap
    from hyperlab.pages.editor.page import EditorPage

    rows = keymap.screen_keys("editor")
    assert rows
    actions = {row.action for row in rows}
    assert {"edit", "save", "save_back", "toggle_focus", "standard", "presets"} <= actions
    assert keymap.screen_hints("editor")
    assert {str(binding.key) for binding in EditorPage.BINDINGS} == {row.key for row in rows}
