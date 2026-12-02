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
from hyperlab.services import models  # noqa: E402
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
    assert "not one of the three families" in by_name["unsupported.gguf"].reason
    assert not by_name["Inkling-2-Mini-loop.gguf"].ok
    assert "24-layer" in by_name["Inkling-2-Mini-loop.gguf"].reason
    assert not by_name["mmproj-qwen.gguf"].ok
    assert "projector" in by_name["mmproj-qwen.gguf"].reason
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
    assert len(outcome.added) == 1 and outcome.added[0]["arch"] == "flint"
    rows = models.load_rows(lab).rows
    kept = [row for row in rows if str(row.get("id")) == "keep-me"]
    assert len(kept) == 1
    assert kept[0]["title"] == "Keep me"
    assert not any("unsupported" in str(row.get("gguf")) for row in rows)
    assert not any("Inkling-2-Mini-loop" in str(row.get("gguf")) for row in rows)
    # A second save changes nothing.
    again = page.save()
    assert again.ok and again.added == ()
    assert len(models.load_rows(lab).rows) == 2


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
