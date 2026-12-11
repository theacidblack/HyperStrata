"""Models page: the table fills the width and the detail stays under it.

Also: a reload after a write keeps the model the user was on, so the detail
block never silently changes subject.
"""

from __future__ import annotations

import asyncio
import json
import re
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
from hyperlab.actions import ActionResult  # noqa: E402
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


def write_catalog(lab: catalog.LabPaths, rows: list[dict]) -> None:
    """A catalog built by hand, with no scan and no service write."""
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")


class FakeServer:
    """Only the one call the Models page makes to start a model."""

    def __init__(self, result: ActionResult | None = None) -> None:
        self.calls: list[dict] = []
        self.result = result or ActionResult(True, "starting the model")

    def start(self, model: dict, **_kwargs) -> ActionResult:
        self.calls.append(dict(model))
        return self.result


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
            assert labels == ["MODEL", "QUANT", "SIZE", "CTX", "STATE"]
            assert str(page.query_one("#models-ready").render()) == "2 models"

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
def test_n_with_no_discovered_file_opens_setup_and_makes_no_blank_row(
    tmp_path: Path,
) -> None:
    """A blank row asked for a typed path; Setup can add the folder instead."""
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab, splash=False, onboarding=False)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("3")
            await pilot.pause(0.2)
            await pilot.press("enter")  # engage Launchers
            await pilot.pause()
            await pilot.press("n")
            await pilot.pause(0.3)
            assert app.active_screen_key() == "setup"
            assert models.load_rows(lab).rows == []

    run(check())


def test_enter_on_the_focused_table_opens_the_editor(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            await pilot.press("enter")
            await pilot.pause(0.2)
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


def test_one_catalog_object_serves_every_step_of_an_action(
    tmp_path: Path, monkeypatch
) -> None:
    """V-MOD-05: a caller passes the catalog down instead of re-reading it."""
    from hyperlab.services import model_rows

    lab = seed(tmp_path)
    loaded = models.load_rows(lab)
    row = dict(loaded.rows[0])
    calls: list[int] = []

    def counted(*_args, **_kwargs):
        calls.append(1)
        return loaded

    monkeypatch.setattr(model_rows, "load_rows", counted)
    assert model_rows.catalog_paths(lab, loaded)
    assert models.find_row(lab, row["id"], loaded=loaded) is not None
    models.store_row(lab, row, loaded=loaded)
    models.add_row(lab, {**row, "id": f"{row['id']}-copy"}, loaded=loaded)
    picked, reason = models.launcher_from_file(lab, row["gguf"], loaded=loaded)
    assert picked is not None and reason == ""
    assert calls == []


def test_the_picker_enters_and_closes_with_backspace(tmp_path: Path) -> None:
    from hyperlab.pages.models.picker import GgufPickerScreen

    lab = seed(tmp_path)
    files = models.discovered_files(lab)
    assert files

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            picker = GgufPickerScreen(files)
            pilot.app.push_screen(picker)
            await pilot.pause()
            table = picker.query_one("#gguf-table")
            assert table.cursor_type == "row"
            assert table.virtual_size.width <= table.size.width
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
            # A digit opens the tab and engages it (design.md 2.3); movement
            # keys already act on the page, so Enter would open the row.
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
            assert "O opens Setup" in note

    run(check())


def test_a_scan_counts_every_file_and_says_why_one_was_refused(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-A-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Qwen-B-Q5.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "Flint-40B-Q4.gguf", "flint")
    write_gguf(folder / "Llama-3-8B-Q4.gguf", "llama")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")

            first = page.scan(str(folder))
            await pilot.pause(0.3)
            assert first.ok
            # Three rows landed; the llama file is refused and is still counted,
            # with its reason, in the one summary line under the list.
            assert "added 3" in first.message
            assert "1 refused" in first.message
            assert "llama" in first.message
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
            # The context is a table column, so the facts line under the table
            # never repeats it (the same rule the 40-row test asserts).
            assert "ctx" not in summary
            table = page.query_one("#models-table")
            assert "128K" in str(table.get_row_at(table.cursor_row)[3])
            # A ready file says nothing in the detail: the row is the fact.
            assert detail == ""
            assert page.query_one("#models-detail").display is False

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
            assert page.status == "MODELS"
            # The scan word must come off the list at once, or the page keeps
            # saying a scan is running after it has ended.
            assert str(page.query_one("#models-ready").render()) == "2 models"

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


# --------------------------------------------------------------------------
# Repair round 2: file-state words, one-key run, next steps, long values
# --------------------------------------------------------------------------
def test_a_ready_file_reads_file_ok_and_the_detail_stays_quiet(
    tmp_path: Path,
) -> None:
    """The state is one word in its column; the detail adds nothing for ready."""
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            labels = [column.label.plain for column in table.columns.values()]
            assert labels == ["MODEL", "QUANT", "SIZE", "CTX", "STATE"]
            for index in range(table.row_count):
                assert str(table.get_row_at(index)[4]).strip() == "file ok"
            ready_line = str(page.query_one("#models-ready").render())
            assert ready_line == "2 models"
            assert "ok" not in ready_line.lower()
            assert page.status == "MODELS"
            assert str(page.query_one("#models-detail").render()) == ""
            assert page.query_one("#models-detail").display is False

    run(check())


def test_a_state_word_appears_only_when_the_file_needs_attention(
    tmp_path: Path,
) -> None:
    """A missing file carries a glyph and one sentence, never a colour alone."""
    lab = make_lab(tmp_path)
    alien = write_gguf(tmp_path / "alien.gguf", "llama")
    write_catalog(
        lab,
        [
            {
                "id": "gone",
                "name": "Gone",
                "title": "Gone",
                "family": "qwen36",
                "gguf": str(tmp_path / "not-there.gguf"),
                "ctx": models.CTX_MIN,
            },
            {
                "id": "alien",
                "name": "Alien",
                "title": "Alien",
                "family": "llama",
                "arch": "llama",
                "gguf": str(alien),
                "ctx": models.CTX_MIN,
            },
        ],
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            # Rows sort by engine group (qwen36 before llama): gone, alien.
            first = table.get_row_at(0)
            second = table.get_row_at(1)
            assert str(first[4]).strip() == "missing"
            assert str(second[4]).strip() == "refused"
            assert "missing" not in first[0].plain and "refused" not in second[0].plain
            page.select("gone")
            await pilot.pause()
            assert str(page.query_one("#models-detail").render()).startswith("missing:")
            page.select("alien")
            await pilot.pause()
            detail = str(page.query_one("#models-detail").render())
            assert detail.startswith("refused:")
            assert "del to remove" in detail

    run(check())


def test_r_runs_the_selected_model_in_one_key(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            table.focus()
            fake = FakeServer()
            page._service = fake
            selected = page.query_one(ModelTablePanel).current_row()
            assert selected is not None

            await pilot.press("r")
            for _ in range(100):
                await pilot.pause(0.02)
                if fake.calls:
                    break
            assert len(fake.calls) == 1
            assert str(fake.calls[0].get("id")) == str(selected.get("id"))

    run(check())


def test_a_missing_file_says_what_to_do_and_r_will_not_start_it(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    write_catalog(
        lab,
        [
            {
                "id": "gone",
                "name": "Gone",
                "title": "Gone",
                "family": "qwen36",
                "gguf": str(tmp_path / "not-there.gguf"),
                "ctx": models.CTX_MIN,
            }
        ],
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            assert str(table.get_row_at(0)[4]).strip() == "missing"
            detail = str(page.query_one("#models-detail").render())
            assert detail.startswith("missing:")
            assert "press p" in detail
            assert "pictures" not in str(page.query_one("#models-summary").render())
            fake = FakeServer()
            page._service = fake
            table.focus()
            await pilot.press("r")
            await pilot.pause(0.2)
            assert fake.calls == []

    run(check())


def test_a_refused_arch_says_why_and_the_next_key(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    alien = write_gguf(tmp_path / "Llama-3-8B-Q4.gguf", "llama")
    write_catalog(
        lab,
        [
            {
                "id": "alien",
                "name": "Llama 3 8B",
                "title": "Llama 3 8B",
                "family": "llama",
                "arch": "llama",
                "gguf": str(alien),
                "ctx": models.CTX_MIN,
            }
        ],
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            assert str(table.get_row_at(0)[4]).strip() == "refused"
            detail = str(page.query_one("#models-detail").render())
            assert detail.startswith("refused:")
            assert "press p" in detail and "del to remove" in detail

    run(check())


def test_a_broken_catalog_is_not_rendered_as_an_empty_one(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text('{"models": [', encoding="utf-8")

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            title = str(page.query_one("#models-empty").render())
            note = str(page.query_one("#models-empty-note").render())
            assert "No models yet" not in title
            assert "models.json" in title
            assert "damaged" in title or "could not be read" in title
            assert "O" in note and "scan" in note

    run(check())


def test_an_empty_catalog_hides_the_detail_and_its_orphan_label(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            detail = page.query_one(DetailPanel)
            assert detail.display is False
            assert str(page.query_one("#models-path").render()) == ""
            assert "ready" not in str(page.query_one("#models-empty").render())

    run(check())


def test_the_file_picker_names_the_target_and_says_it_replaces(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            row = models.load_rows(lab).rows[0]
            page.select(str(row["id"]))
            await pilot.pause()
            page.action_pick_file()
            await pilot.pause()
            screen = pilot.app.screen
            assert screen.__class__.__name__ == "GgufPickerScreen"
            assert screen.title_text.startswith("Point ")
            assert str(row.get("name")) in screen.title_text
            assert screen.verb == "replaces"
            foot = str(screen.query_one("#gguf-foot").render())
            assert foot.startswith("enter replaces")
            count = str(screen.query_one("#gguf-count").render())
            assert "Enter replaces the file" in count

    run(check())


def test_a_150_character_path_is_reachable_at_80x24(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    deep = tmp_path / "models" / ("n" * 40) / ("d" * 40) / ("e" * 40)
    name = "Qwen3.6-35B-A3B-UD-Q4_K_M-" + "x" * 40 + ".gguf"
    path = write_gguf(deep / name, "qwen35moe", nextn=1)
    assert len(str(path)) >= 150
    models.scan_folder(lab, str(tmp_path / "models"))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            cell = table.get_row_at(0)[0].plain
            assert "\u2026" in cell
            shown = str(page.query_one("#models-path").render())
            assert shown == str(path)
            path_widget = page.query_one("#models-path")
            assert path_widget.size.height >= 2
            assert path_widget.region.right <= 80
            summary = str(page.query_one("#models-summary").render())
            assert "kv" in summary

    run(check())


def test_40_rows_at_80x24_says_how_many_rows_exist(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    for index in range(40):
        write_gguf(folder / f"Qwen3.6-{index:02d}-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(folder))

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(80, 24)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            assert table.row_count == 40
            line = str(page.query_one("#models-ready").render())
            match = re.search(r"showing (\d+) of 40 rows", line)
            assert match, line
            assert int(match.group(1)) < 40

    run(check())


def test_k_asks_before_it_writes_the_next_context(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            table.focus()
            before = lab.runtime_models_file.read_text(encoding="utf-8")
            row = models.load_rows(lab).rows[0]
            wanted = models.next_context(row.get("ctx"))

            await pilot.press("k")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            assert lab.runtime_models_file.read_text(encoding="utf-8") == before

            await pilot.press("escape")
            await pilot.pause()
            assert lab.runtime_models_file.read_text(encoding="utf-8") == before

            table.focus()
            await pilot.press("k")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause(0.3)
            assert pilot.app.screen.__class__.__name__ != "Dialog"
            saved = next(
                item for item in models.load_rows(lab).rows if item.get("id") == row.get("id")
            )
            assert int(saved.get("ctx")) == wanted

    run(check())


def test_v_asks_before_it_writes_the_pictures_switch(tmp_path: Path) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            rows = models.load_rows(lab).rows
            index = next(
                i for i, row in enumerate(rows) if models.is_on(row, "vision")
            )
            page.select(str(rows[index]["id"]))
            await pilot.pause()
            before = lab.runtime_models_file.read_text(encoding="utf-8")

            table.focus()
            await pilot.press("v")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            assert lab.runtime_models_file.read_text(encoding="utf-8") == before
            await pilot.press("escape")
            await pilot.pause()
            assert lab.runtime_models_file.read_text(encoding="utf-8") == before

    run(check())


def test_a_scan_that_found_nothing_keeps_its_reason_under_the_list(
    tmp_path: Path,
) -> None:
    lab = seed(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            result = page.scan(str(empty))
            await pilot.pause(0.2)
            assert result.ok is False
            note = page.query_one("#models-note")
            assert note.display is True
            text = str(note.render())
            assert "no model files" in text
            assert "press o" in text

    run(check())


def test_the_table_shows_a_state_word_for_every_row(tmp_path: Path) -> None:
    """Colour never carries the state; the STATE column always has a word."""
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            table = pilot.app.query_one("#models-table")
            words = [str(table.get_row_at(index)[4]).strip() for index in range(table.row_count)]
            assert words == ["file ok", "file ok"]

    run(check())


def test_the_models_state_view_keeps_no_second_vocabulary() -> None:
    from hyperlab.pages.models import state as state_view
    from hyperlab.services import run_feed

    assert not hasattr(state_view, "STATE_WORDS")
    for word in ("ready", "reading", "missing", "no file", "not ready"):
        assert word in run_feed.STATE_BASE, word
    assert state_view.state_word(models.ModelState("ready")) == "file ok"
    assert state_view.state_word(models.ModelState("not ready")) == "refused"
    # A word the page itself does not name still resolves through run_feed.
    assert (
        state_view.state_role(models.ModelState("running"))
        == run_feed.STATE_COLOUR["warn"]
    )


def test_a_reload_updates_the_rows_in_place(tmp_path: Path) -> None:
    """The table is not cleared and rebuilt when the same rows come back."""
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            keys = list(page.query_one(ModelTablePanel).order)
            cursor = table.cursor_row

            def no_clear(*_args, **_kwargs):
                raise AssertionError("the table was cleared on a same-row reload")

            table.clear = no_clear
            page.reload()
            await pilot.pause()
            assert list(page.query_one(ModelTablePanel).order) == keys
            assert table.cursor_row == cursor
            assert table.row_count == len(keys)

    run(check())


def test_the_detail_carries_run_facts_not_a_second_copy_of_the_row(
    tmp_path: Path,
) -> None:
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            summary = str(page.query_one("#models-summary").render())
            assert "kv" in summary
            # The context is a table column now, so the detail does not repeat it.
            assert "ctx" not in summary
            assert "file ok" not in summary
            # The row's own name is not repeated one line under the row.
            selected = page.query_one(ModelTablePanel).current_row()
            assert selected is not None
            assert str(selected.get("name")) not in summary

    run(check())


def test_a_file_with_no_tokenizer_shows_refused_and_why(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    model = write_gguf(tmp_path / "No-Tokens.gguf", "qwen35moe", vocab=0)
    write_catalog(
        lab,
        [
            {
                "id": "no-tokens",
                "name": "No tokens",
                "title": "No tokens",
                "family": "qwen36",
                "arch": "qwen35moe",
                "gguf": str(model),
                "ctx": models.CTX_MIN,
            }
        ],
    )

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            assert str(table.get_row_at(0)[4]).strip() == "refused"
            detail = str(page.query_one("#models-detail").render())
            assert "tokenizer" in detail
            assert "press p" in detail

    run(check())


def test_the_empty_picker_names_the_key_that_types_a_path(tmp_path: Path) -> None:
    from hyperlab.pages.models.picker import GgufPickerScreen

    lab = make_lab(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            picker = GgufPickerScreen([])
            pilot.app.push_screen(picker)
            await pilot.pause()
            foot = str(picker.query_one("#gguf-foot").render())
            assert "press m" in foot
            assert "path" in foot
            await pilot.press("escape")
            await pilot.pause()

    run(check())


def test_the_picker_names_the_file_not_its_whole_path(tmp_path: Path) -> None:
    from hyperlab.pages.models.picker import GgufPickerScreen

    lab = seed(tmp_path)
    files = models.discovered_files(lab)
    file = next(item for item in files if item.ok)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            picker = GgufPickerScreen(files)
            pilot.app.push_screen(picker)
            await pilot.pause()
            foot = str(picker.query_one("#gguf-foot").render())
            assert file.name in foot
            assert str(Path(file.path).parent) not in foot
            await pilot.press("escape")
            await pilot.pause()

    run(check())


def test_no_badge_and_no_legend_on_the_list(tmp_path: Path) -> None:
    """Pictures and the drafter are facts in the detail, not name suffixes."""
    lab = seed(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.4)
            page = pilot.app.query_one("#page-models")
            table = page.query_one("#models-table")
            names = [table.get_row_at(index)[0].plain for index in range(table.row_count)]
            assert all("+pictures" not in name for name in names)
            assert not page.query("#models-legend")
            summary = str(page.query_one("#models-summary").render())
            assert "pictures" in summary
            assert "draft MTP" in summary

    run(check())


def test_the_catalog_orders_models_by_their_own_engine() -> None:
    """Every list reads one order: engine group first, then model name."""
    from hyperlab.services import catalog_store

    rows = [
        {"id": "q4", "name": "Qwen4 Coder", "family": "qwen4", "arch": "qwen4exp"},
        {"id": "fl", "name": "Flint Large", "family": "flint", "arch": "flint"},
        {"id": "q36", "name": "Qwen3.6 A", "family": "qwen36", "arch": "qwen35moe"},
        {"id": "q36b", "name": "Cyber-Tiel", "arch": "qwen35moe"},
        {"id": "in2", "name": "Inkling Two", "family": "inkling2", "arch": "inkling2"},
    ]
    ordered = catalog_store.sort_rows(rows)
    assert [row["id"] for row in ordered] == ["q36b", "q36", "fl", "in2", "q4"]

