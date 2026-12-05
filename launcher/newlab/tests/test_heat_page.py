"""The Expert Heat Map page: the grid, its source, its empty states and keys."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

from textual.app import App, ComposeResult
from textual.widgets import Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog  # noqa: E402
from hyperlab.pages.heat.model import GLYPHS  # noqa: E402
from hyperlab.pages.heat.page import HeatPage  # noqa: E402
from hyperlab.pages.heat.panels.grid.panel import HeatGridPanel  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def make_lab(tmp: Path) -> catalog.LabPaths:
    dev = tmp / "dev"
    home = tmp / "lab"
    for path in (dev / "build", home / "logs", home / "run", home / "packs"):
        path.mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.write_bytes(b"engine")
    (home / "build.json").write_text(json.dumps({"lane": "86"}), encoding="utf-8")
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=tmp / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=tmp / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def seed_model(lab: catalog.LabPaths, tmp: Path, key: str = "heat-model") -> Path:
    gguf = write_gguf(tmp / "models" / "Heat.gguf", "qwen35moe", name="Heat")
    row = {
        "id": key,
        "name": "Heat",
        "title": "Heat",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(gguf),
        "ctx": 131072,
        "kv": "q4_0",
    }
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text(json.dumps({"models": [row]}), encoding="utf-8")
    return gguf


def write_profile(
    lab: catalog.LabPaths,
    key: str = "heat-model",
    layers: int = 4,
    experts: int = 8,
    dense: bool = False,
    hot: int = 100,
) -> Path:
    folder = lab.packs_dir / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "expert-profile.txt"
    lines = []
    if dense:
        lines.append(f"# dense layers = {layers} experts = 0")
    else:
        lines.append("strata-expert-profile 2")
        lines.append("model-bytes 1234")
        lines.append("model-arch qwen35moe")
        lines.append(f"model-layer {layers}")
        lines.append(f"model-expert {experts}")
        lines.append("model-routed 2")
        lines.append("saved 0")
        lines.append("layer expert used hot")
        for layer in range(layers):
            for expert in range(experts):
                value = hot if (layer, expert) == (layers - 1, 1) else 1
                lines.append(f"{layer} {expert} {value * 3} {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_live(
    lab: catalog.LabPaths,
    key: str = "heat-model",
    layers: int = 4,
    experts: int = 8,
    resident: tuple[int, int] = (3, 1),
) -> Path:
    folder = lab.packs_dir / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("expert-profile.txt.live")
    lines = [
        "strata-expert-live 1",
        "model-arch qwen35moe",
        f"model-layer {layers}",
        f"model-expert {experts}",
        "live-cached 4",
        f"live-total {layers * experts}",
        "live-hit 92",
        "live-swaps 7",
        "live-vram-free 612",
        "live-reserve 128",
        "saved 0",
        "layer expert used hot vram age",
    ]
    for layer in range(layers):
        for expert in range(experts):
            hot = 100 if (layer, expert) == resident else 1
            on_card = 1 if (layer, expert) == resident else 0
            lines.append(f"{layer} {expert} {hot * 3} {hot} {on_card} 5")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def touch(path: Path, stamp: float) -> None:
    os.utime(path, (stamp, stamp))


def rendered(page: HeatPage, width: int = 120, height: int = 40) -> str:
    return page.panel.build_text(width, height).plain


def test_saved_profile_is_drawn_with_all_layers(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    write_profile(lab, layers=4, experts=8)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "4 layers x 8 experts" in text
    assert "saved profile" in text
    assert "cold to hot" in text
    assert GLYPHS == ".:-=+*#@"
    assert "@" in text
    assert "L0" in text and "L3" in text


def test_uses_are_not_thousands_separated(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    write_profile(lab, layers=2, experts=4, hot=1000)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "1007 uses" in text
    assert "1,007" not in text


def test_a_live_feed_is_named_and_marks_the_card(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    profile = write_profile(lab, layers=4, experts=8)
    live = write_live(lab, layers=4, experts=8)
    now = time.time()
    touch(profile, now - 1.0)
    touch(live, now)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "live" in text.lower()
    # The busiest live cell is on the card, so the detail says so.
    assert "in VRAM" in text
    assert "hit 92%" in text


def test_a_stale_live_feed_is_named_and_the_saved_profile_shown(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    profile = write_profile(lab, layers=4, experts=8)
    live = write_live(lab, layers=4, experts=8)
    now = time.time()
    touch(profile, now)
    touch(live, now - 7200.0)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "stale" in text.lower()
    assert "saved profile" in text


def test_a_dense_model_says_there_is_no_grid(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    write_profile(lab, layers=4, experts=0, dense=True)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "no expert routing (dense)" in text
    assert "h/l picks another model" in text


def test_no_profile_is_a_sentence_and_one_action(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "No expert profile yet." in text
    assert "Run a model from Launchers" in text
    assert "r rechecks" in text


def test_no_model_pack_says_so(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    lab.runtime_models_file.write_text(json.dumps({"models": []}), encoding="utf-8")
    page = HeatPage(lab)
    page.reload()
    text = rendered(page)
    assert "No expert profile yet." in text
    assert "no model pack found" in text


def test_cursor_and_model_keys_move_and_clamp(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    write_profile(lab, layers=4, experts=8)
    page = HeatPage(lab)
    page.reload()
    assert page.layer == 3  # the busiest layer, not empty L0
    assert page.expert == 1
    assert page.move_cursor(-1) is True
    assert page.layer == 2
    assert page.action_previous_expert is not None
    page.action_next_expert()
    assert page.expert == 2
    page.action_previous_expert()
    assert page.expert == 1
    assert page.cursor_home() is True
    assert (page.layer, page.expert) == (0, 0)
    assert page.cursor_end() is True
    assert page.layer == 3
    assert page.step_model(1) is False
    # Cursors never leave the grid.
    assert page.move_cursor(-100) is True
    assert page.layer == 0
    assert page.move_cursor(-1) is False


def test_multiple_models_switch_with_h_l(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    rows = []
    for index in range(2):
        gguf = write_gguf(tmp_path / "models" / f"M{index}.gguf", "flint", name=f"M{index}")
        rows.append(
            {
                "id": f"m{index}",
                "name": f"M{index}",
                "title": f"M{index}",
                "family": "flint",
                "arch": "flint",
                "gguf": str(gguf),
            }
        )
        write_profile(lab, key=f"m{index}", layers=2, experts=4)
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")
    page = HeatPage(lab)
    page.reload()
    first = page.selected_key()
    assert page.step_model(1) is True
    assert page.selected_key() != first
    assert page.step_model(1) is False


def test_the_page_contract_and_its_one_widget(tmp_path: Path) -> None:
    from hyperlab import keymap

    assert HeatPage.PAGE_NAME == "Expert Heat Map"
    assert HeatPage.SCREEN_KEY == "heat"
    bindings = {str(row.key): row.action for row in HeatPage.BINDINGS}
    assert bindings == {
        "a": "previous_expert",
        "d": "next_expert",
        "h": "previous_model",
        "l": "next_model",
        "r": "refresh",
    }
    for action in bindings.values():
        assert callable(getattr(HeatPage, f"action_{action}", None)), action
    # New keys stay off the shell's own reserved set; the shell keeps w/s.
    assert {"w", "s", "pageup", "pagedown", "home", "end"}.issubset(
        keymap.RESERVED_APP_KEYS
    )
    lab = make_lab(tmp_path)
    page = HeatPage(lab)
    assert isinstance(page.panel, HeatGridPanel)
    assert isinstance(page.panel, Static)
    assert page.panel.build_text(80, 24).plain


def test_the_last_layer_is_on_screen_at_a_normal_height(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    write_profile(lab, layers=49, experts=256, hot=90)
    page = HeatPage(lab)
    page.reload()
    text = rendered(page, width=120, height=40)
    assert "L48" in text
    assert "@" in text


class Host(App):
    CSS = """
    .page { width: 1fr; height: 1fr; }
    """
    BINDINGS: list = []

    def __init__(self, widget) -> None:
        super().__init__()
        self.widget = widget
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.widget


def render_lines(app) -> list[str]:  # noqa: ANN001
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def test_the_page_renders_within_the_width_at_both_sizes(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    seed_model(lab, tmp_path)
    write_profile(lab, layers=49, experts=256)

    async def check(size: tuple[int, int]) -> None:
        page = HeatPage(lab, id="page-heat", classes="page")
        async with Host(page).run_test(size=size) as pilot:
            await pilot.pause(0.3)
            page.reload()
            await pilot.pause(0.2)
            for line in render_lines(pilot.app):
                assert len(line) <= size[0], line
            text = "\n".join(render_lines(pilot.app))
            assert "layers x" in text
            assert "cold to hot" in text

    asyncio.run(check((120, 40)))
    asyncio.run(check((80, 24)))
