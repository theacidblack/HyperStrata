"""X03: setup folder list, recursive scan, family gate and Save."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from textual.app import App, ComposeResult

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.components.dialog.text_dialog import TextDialog  # noqa: E402
from hyperlab.pages.setup import scan as scan_service  # noqa: E402
from hyperlab.pages.setup.page import SetupPage  # noqa: E402
from hyperlab.services import models, presets  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev, home, home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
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
        packs_dir=home / "packs",
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def seed_folder(tmp: Path) -> Path:
    folder = tmp / "models"
    write_gguf(folder / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", chat_template=True)
    write_gguf(folder / "nested" / "deeper" / "Flint-40B-A2.5B.gguf", "flint")
    write_gguf(folder / "unsupported.gguf", "llama")
    write_gguf(folder / "Inkling-2-Mini-loop.gguf", "inkling2_loop")
    write_gguf(folder / "mmproj-qwen.gguf", "clip")
    (folder / "junk.gguf").write_bytes(b"not a gguf at all")
    return folder


def test_scan_lists_supported_files_with_family_and_raw_arch(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = seed_folder(tmp_path)
    page = SetupPage(lab)
    assert page.add_folder(str(folder))
    findings = page.scan_folder(str(folder))
    by_name = {item.name: item for item in findings}
    assert by_name["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"].ok
    assert by_name["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"].arch == "qwen35moe"
    assert by_name["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"].family_text == "Qwen3.6"
    assert by_name["Flint-40B-A2.5B.gguf"].ok
    assert by_name["Flint-40B-A2.5B.gguf"].family == "flint"
    assert not by_name["unsupported.gguf"].ok
    assert "not one of the four families" in by_name["unsupported.gguf"].reason
    # The 24-layer loop layout is the same family and now loads.
    assert by_name["Inkling-2-Mini-loop.gguf"].ok
    assert by_name["Inkling-2-Mini-loop.gguf"].arch == "inkling2_loop"
    # An mmproj is an auxiliary, not a refusal: it pairs with its model.
    assert by_name["mmproj-qwen.gguf"].ok
    assert by_name["mmproj-qwen.gguf"].kind == "projector"
    assert not by_name["junk.gguf"].ok
    assert "GGUF" in by_name["junk.gguf"].reason


def test_folder_list_add_remove_and_browse(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = seed_folder(tmp_path)
    page = SetupPage(lab)
    assert page.add_folder(str(folder))
    assert str(folder) in scan_service.list_folders(lab)
    assert page.remove_folder(str(folder))
    assert str(folder) not in scan_service.list_folders(lab)
    page.start_browse(str(folder))
    assert page.mode == "browse"
    assert any(row.label == "nested" for row in page.folders_panel.rows)
    assert page.back() is True
    assert page.mode == "folders"


def test_save_adds_only_supported_files_and_never_overwrites(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = seed_folder(tmp_path)
    qwen = folder / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    existing = {
        "id": "keep-me",
        "name": "Keep me",
        "title": "Keep me",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(qwen),
        "ctx": 131072,
        "kv": "q4_0",
    }
    lab.runtime_models_file.write_text(
        json.dumps({"models": [existing]}), encoding="utf-8"
    )
    page = SetupPage(lab)
    page.add_folder(str(folder))
    page.scan_folder(str(folder))
    outcome = page.save()
    assert outcome.ok
    archs = {str(row.get("arch")) for row in outcome.added}
    assert archs == {"flint", "inkling2_loop"}
    rows = models.load_rows(lab).rows
    kept = [row for row in rows if str(row.get("id")) == "keep-me"]
    assert len(kept) == 1
    assert kept[0]["title"] == "Keep me"
    assert not any("unsupported" in str(row.get("gguf")) for row in rows)
    assert any("Inkling-2-Mini-loop" in str(row.get("gguf")) for row in rows)
    # The mmproj never becomes a launcher; it is an auxiliary.
    assert not any("mmproj-qwen" in str(row.get("gguf")) for row in rows)
    # A second save changes nothing.
    again = page.save()
    assert again.ok and again.added == ()
    assert len(models.load_rows(lab).rows) == 3


class SetupApp(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    .page-head { height: 1; }
    .rows-one { height: auto; }
    """
    BINDINGS: list = []

    def __init__(self, page: SetupPage) -> None:
        super().__init__()
        self.page = page
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.page


def render_lines(app) -> list[str]:  # noqa: ANN001 - Textual app
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def check_geometry(app, columns: int, rows: int) -> None:  # noqa: ANN001
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.x >= 0 and region.y >= 0, widget
        assert region.right <= columns, widget
        assert region.bottom <= rows, widget
    for line in render_lines(app):
        assert len(line) <= columns, line


def test_setup_page_renders_at_both_sizes(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = seed_folder(tmp_path)

    async def check(size: tuple[int, int]) -> None:
        page = SetupPage(lab, id="page-setup", classes="page")
        page.add_folder(str(folder))
        page.scan_folder(str(folder))
        async with SetupApp(page).run_test(size=size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause()
            check_geometry(pilot.app, *size)
            table = page.query_one("#setup-findings")
            assert table.row_count >= 1
            assert "Findings" in render_lines(pilot.app) or any(
                "supported" in line for line in render_lines(pilot.app)
            )

    asyncio.run(check((120, 36)))
    asyncio.run(check((80, 24)))


def test_i_and_m_on_the_folder_screen_open_the_add_box(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    async def check() -> None:
        page = SetupPage(lab, id="page-setup", classes="page")
        async with SetupApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            page.focus()
            for key in ("i", "m"):
                await pilot.press(key)
                await pilot.pause()
                assert isinstance(pilot.app.screen, TextDialog), key
                pilot.app.screen.dismiss(None)
                await pilot.pause()

    asyncio.run(check())


def test_enter_in_browse_mode_chooses_the_highlighted_folder(tmp_path: Path) -> None:
    """The browse key must be able to keep a folder, not only look at it."""
    lab = make_lab(tmp_path)
    root = tmp_path / "root"
    child = root / "models"
    write_gguf(child / "Qwen-Q4.gguf", "qwen35moe")

    async def check() -> None:
        page = SetupPage(lab, id="page-setup", classes="page")
        async with SetupApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            page.start_browse(str(root))
            await pilot.pause()
            index = next(
                index
                for index, row in enumerate(page.folders_panel.rows)
                if row.label == "models"
            )
            page.folders_panel.cursor = index
            page.focus()
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert str(child) in scan_service.list_folders(lab)
            assert page.mode == "folders"
            assert [item.name for item in page.findings] == ["Qwen-Q4.gguf"]
            assert page.findings[0].ok

    asyncio.run(check())


def test_enter_on_the_dotdot_row_walks_up_one_folder(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    root = tmp_path / "root"
    child = root / "models"
    child.mkdir(parents=True)

    async def check() -> None:
        page = SetupPage(lab, id="page-setup", classes="page")
        async with SetupApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            page.start_browse(str(child))
            await pilot.pause()
            page.folders_panel.cursor = 0
            page.focus()
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert page.mode == "browse"
            assert page.browse_path == str(root)

    asyncio.run(check())


def test_a_model_whose_name_says_mtp_is_not_mistaken_for_a_draft_head(
    tmp_path: Path,
) -> None:
    """A real MTP model was classified as a draft head and never saved."""
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(
        folder / "Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf", "qwen35moe", nextn=1
    )

    page = SetupPage(lab)
    page.add_folder(str(folder))
    findings = page.scan_folder(str(folder))
    assert findings and findings[0].kind == "model"
    assert findings[0].ok
    outcome = page.save()
    assert outcome.ok and len(outcome.added) == 1
    assert "MTP" in str(outcome.added[0]["gguf"])


def test_a_small_dspark_head_is_still_a_draft_head(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "inkling2-dspark.gguf", "inkling2")

    page = SetupPage(lab)
    page.add_folder(str(folder))
    findings = page.scan_folder(str(folder))
    assert findings and findings[0].kind == "draft"
    outcome = page.save()
    assert outcome.added == ()


def test_only_later_gguf_shards_are_skipped_as_partial(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "sharded"
    write_gguf(folder / "Qwen-00001-of-00002.gguf", "qwen35moe")
    write_gguf(folder / "Qwen-00002-of-00002.gguf", "qwen35moe")

    page = SetupPage(lab)
    page.add_folder(str(folder))
    findings = page.scan_folder(str(folder))
    by_name = {item.name: item for item in findings}
    assert by_name["Qwen-00001-of-00002.gguf"].ok
    assert not by_name["Qwen-00002-of-00002.gguf"].ok
    assert "partial" in by_name["Qwen-00002-of-00002.gguf"].reason


def test_an_iq_quant_is_refused_with_one_sentence(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-IQ2_XS.gguf", "qwen35moe", quant=22)

    page = SetupPage(lab)
    page.add_folder(str(folder))
    findings = page.scan_folder(str(folder))
    assert findings and not findings[0].ok
    assert "no IQ quants" in findings[0].reason


# --------------------------------------------------------------------------
# First run: a saved scan is a launcher that is ready to start
# --------------------------------------------------------------------------
def write_preset(lab: catalog.LabPaths) -> None:
    """The shipped Qwen preset, in the test's own lab folder."""
    lab.presets_file.write_text(
        json.dumps(
            [
                {
                    "family": "qwen36",
                    "name": "Qwen3.6 131k",
                    "note": "the shipped default",
                    "fields": {
                        "ctx": 131072,
                        "kv": "q4_0",
                        "kv_rotate": True,
                        "batch": 1024,
                        "window": 8,
                    },
                }
            ]
        ),
        encoding="utf-8",
    )


def test_save_makes_a_launcher_with_the_preset_the_context_and_the_args(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    write_preset(lab)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Long.gguf", "qwen35moe", context=196608, nextn=1)

    page = SetupPage(lab)
    page.add_folder(str(folder))
    page.scan_folder(str(folder))
    outcome = page.save()
    assert outcome.ok and len(outcome.added) == 1

    row = models.load_rows(lab).rows[0]
    preset = presets.default_preset(lab, "qwen36")
    assert preset is not None
    expected_ctx = int(preset["fields"]["ctx"])
    assert row["preset"] == preset["name"]
    # The preset's context wins over the file's 196608; read it from the preset
    # so a preset edit cannot leave this test asserting a stale literal.
    assert int(row["ctx"]) == expected_ctx
    assert row["kv"] == "q4_0"
    assert row["args"]["--max-context"] == str(expected_ctx)
    assert row["args"]["--kv"] == "q4_0"
    assert row["args"]["--prompt-batch"] == "1024"
    assert row["args"]["--kv-rotate"] == "on"


def test_the_setup_panels_teach_no_keys_in_their_subtitles(tmp_path: Path) -> None:
    """The hint bar is the one place keys are taught."""
    page = SetupPage(make_lab(tmp_path))
    assert page.folders_panel.subtitle == ""
    assert page.findings_panel.subtitle == ""
    # The capability stays, even though the subtitle no longer recites it.
    assert callable(page.action_save)


def test_a_finished_scan_fills_findings_and_save_is_the_only_write(
    tmp_path: Path,
) -> None:
    """The visible fourth step is real: a scan never writes, Save does.

    The old flow saved inside the scan worker, so the Save step the page
    showed was bypassed and the user never consented to the write (V-MOD-16).
    """
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-One.gguf", "qwen35moe", nextn=1)
    page = SetupPage(lab)
    page.add_folder(str(folder))
    findings = scan_service.scan(lab, str(folder))
    page.apply_scan(str(folder), findings)
    assert models.load_rows(lab).rows == []
    assert "press s to add them" in page.last_message
    outcome = page.save()
    assert outcome.ok and len(outcome.added) == 1
    names = {Path(str(row.get("gguf"))).name for row in models.load_rows(lab).rows}
    assert names == {"Qwen-One.gguf"}
    assert "added 1 launcher" in page.last_message


def test_the_folder_table_has_no_mode_column(tmp_path: Path) -> None:
    page = SetupPage(make_lab(tmp_path), id="page-setup", classes="page")

    async def check() -> None:
        async with SetupApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            table = page.query_one("#setup-folders")
            assert len(table.columns) == 1
            assert "MODE" not in "\n".join(render_lines(pilot.app))

    asyncio.run(check())


def test_scan_and_save_say_the_key_that_finishes_the_job(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)

    page = SetupPage(lab)
    page.add_folder(str(folder))
    page.scan_folder(str(folder))
    assert "press s to add them" in page.last_message

    first = page.save()
    assert first.ok and len(first.added) == 1
    assert "press esc" in page.last_message
    assert "Launchers" in page.last_message

    again = page.save()
    assert again.added == ()
    assert "nothing new" in page.last_message


def test_a_folder_with_no_gguf_says_what_to_do_next(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    page = SetupPage(lab)
    page.scan_folder(str(empty))
    assert "no .gguf file" in page.last_message
    assert "press a" in page.last_message


def test_a_file_the_lab_could_not_serve_is_refused_at_scan_time(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "No-Tokens.gguf", "qwen35moe", vocab=0)
    write_gguf(folder / "Flint-No-Template.gguf", "flint", chat_template=False)
    write_gguf(folder / "Qwen-No-Template.gguf", "qwen35moe", chat_template=False)
    write_gguf(folder / "Qwen-Ok.gguf", "qwen35moe")

    page = SetupPage(lab)
    page.add_folder(str(folder))
    findings = page.scan_folder(str(folder))
    by_name = {item.name: item for item in findings}

    assert not by_name["No-Tokens.gguf"].ok
    assert "tokenizer" in by_name["No-Tokens.gguf"].reason
    assert not by_name["Flint-No-Template.gguf"].ok
    assert "chat template" in by_name["Flint-No-Template.gguf"].reason
    # Qwen has the bundled fallback template, so its own is not required.
    assert by_name["Qwen-No-Template.gguf"].ok
    assert by_name["Qwen-Ok.gguf"].ok

    outcome = page.save()
    assert outcome.ok
    saved = {str(row.get("gguf")) for row in models.load_rows(lab).rows}
    names = {Path(path).name for path in saved}
    assert names == {"Qwen-No-Template.gguf", "Qwen-Ok.gguf"}

def test_the_four_steps_follow_the_scan_and_save(tmp_path: Path) -> None:
    """Folders, scan, findings, save: the page knows which step it is on."""
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe")

    page = SetupPage(lab)
    assert page.active_step() == 1
    assert page.add_folder(str(folder))
    assert page.active_step() == 2
    page.scan_folder(str(folder))
    assert page.active_step() == 3
    outcome = page.save()
    assert outcome.ok and outcome.added
    assert page.active_step() == 4


def test_moving_the_findings_cursor_moves_the_table_row(tmp_path: Path) -> None:
    """The page cursor moved but the DataTable highlight stayed on row 0."""
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    write_gguf(folder / "A-Qwen.gguf", "qwen35moe")
    write_gguf(folder / "B-Flint.gguf", "flint")

    async def check() -> None:
        page = SetupPage(lab, id="page-setup", classes="page")
        page.add_folder(str(folder))
        page.scan_folder(str(folder))
        async with SetupApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.2)
            assert len(page.findings) >= 2
            assert page.findings_panel.move(1) is True
            await pilot.pause()
            table = page.query_one("#setup-findings")
            assert page.findings_panel.cursor == 1
            assert table.cursor_row == 1

    asyncio.run(check())
