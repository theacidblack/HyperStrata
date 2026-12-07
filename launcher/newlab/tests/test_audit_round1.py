"""Round-1 audit fixes: remove pair, pictures key, browse rows, editor keys."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

_newlab = Path(__file__).resolve().parents[1]
for entry in (_newlab, Path(__file__).resolve().parent):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog, plan  # noqa: E402
from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.engine.screens.ask import AskScreen  # noqa: E402
from hyperlab.services import models, runconfig  # noqa: E402

from test_engine_wiring import fake_host  # noqa: E402


def run(coro):
    return asyncio.run(coro)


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


def write_models(lab: catalog.LabPaths, rows: list[dict]) -> None:
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text(json.dumps({"models": rows}), encoding="utf-8")


def row_for(lab, path: Path, **overrides) -> dict:
    header = models.read_header(path)
    row = models.row_from_header(header)
    row.update(overrides)
    return row


def model_detail_text(app) -> str:
    summary = str(app.query_one("#models-summary").render())
    lines = str(app.query_one("#models-detail").render())
    return f"{summary}\n{lines}"


def render_lines(app) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


def assert_fits(app, columns: int, rows: int) -> None:
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.right <= columns, f"{widget} leaves the right edge"
        if _inside_scroll(widget):
            continue
        assert region.bottom <= rows, f"{widget} leaves the bottom edge"
    for line in render_lines(app):
        assert len(line) <= columns, line


def _inside_scroll(widget) -> bool:
    """A long page scrolls; its sections may sit below the viewport."""
    node = widget.parent
    while node is not None:
        try:
            if node.styles.overflow_y == "auto":
                return True
        except Exception:  # noqa: BLE001 - a screen has no such style
            pass
        node = node.parent
    return False


# --------------------------------------------------------------------------
# M12: remove asks, refuses while running, takes the pictures pair and configs
# --------------------------------------------------------------------------
def test_remove_refuses_running_and_takes_the_pictures_pair(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    model = write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    projector = write_gguf(folder / "mmproj-Q8_0.gguf", "clip")
    base = row_for(lab, model, name="Qwen", mmproj=str(projector), vision=True)
    vision = dict(base)
    vision.update(
        id=f"{base['id']}-vision",
        name=f"{base['name']} pictures",
        title=f"{base['title']} pictures",
        variant="vision",
    )
    other = models.new_row(lab, "flint")
    other["name"] = "Keep me"
    other["id"] = "keep-me"
    write_models(lab, [base, vision, other])
    lab.run_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = lab.run_dir / f"{base['id']}.json"
    vision_cfg = lab.run_dir / f"{vision['id']}.json"
    other_cfg = lab.run_dir / "keep-me.json"
    for path in (base_cfg, vision_cfg, other_cfg):
        path.write_text("{}", encoding="utf-8")

    from hyperlab.pages.models import page as models_page

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.select(base["id"])
            await pilot.pause()
            monkeypatch.setattr(models_page, "running_model_id", lambda _lab: base["id"])
            monkeypatch.setattr(models_page, "running_model_pid", lambda _lab: 4321)
            page.action_remove()
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ != "Dialog"
            assert len(models.load_rows(lab).rows) == 3

            monkeypatch.setattr(models_page, "running_model_id", lambda _lab: "")
            monkeypatch.setattr(models_page, "running_model_pid", lambda _lab: 0)
            page.action_remove()
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            ids = {row["id"] for row in models.load_rows(lab).rows}
            assert ids == {"keep-me"}
            assert not base_cfg.exists() and not vision_cfg.exists()
            assert other_cfg.exists()
            assert model.is_file()

    run(check())


# --------------------------------------------------------------------------
# M10: V on the Models page, gated by family and projector, state on the row
# --------------------------------------------------------------------------
def test_models_page_pictures_key_state_and_refusal(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    qwen = write_gguf(folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(folder / "mmproj-Q8_0.gguf", "clip")
    flint = write_gguf(folder / "Flint-Q4.gguf", "flint")
    models.scan_folder(lab, str(folder))
    rows = {row["family"]: row for row in models.load_rows(lab).rows}

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.select(rows["qwen36"]["id"])
            await pilot.pause()
            detail = model_detail_text(pilot.app)
            assert "pictures on" in detail

            page.query_one("#models-table").focus()
            await pilot.press("v")
            await pilot.pause()
            # Pictures now ask first; the safe answer is focused.
            await pilot.press("y")
            await pilot.pause()
            saved = models.find_row(lab, rows["qwen36"]["id"])
            assert saved["vision"] is False
            page.select(rows["qwen36"]["id"])
            await pilot.pause()
            assert "pictures off" in model_detail_text(pilot.app)

            page.select(rows["qwen36"]["id"])
            page.action_pictures()
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
            saved = models.find_row(lab, rows["qwen36"]["id"])
            assert saved["vision"] is True and saved["mmproj"].endswith("mmproj-Q8_0.gguf")

            page.select(rows["flint"]["id"])
            page.action_pictures()
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
            saved = models.find_row(lab, rows["flint"]["id"])
            assert saved["vision"] is False
            detail = model_detail_text(pilot.app)
            assert "pictures n/a" in detail and "text only" in detail
            assert flint.is_file()

    run(check())


# --------------------------------------------------------------------------
# D01 / P01: each picker carries a Browse row; the path goes through the gate
# --------------------------------------------------------------------------
def test_draft_and_projector_browse_rows_use_the_same_gate(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "tree" / "inkling"
    ink = write_gguf(folder / "Inkling-2-Mini-UD-Q4_K_M.gguf", "inkling2", vocab=64, pad=8192)
    nearby = write_gguf(folder / "Inkling-2-Mini-dflash-Q4_0.gguf", "inkling2-dflash", vocab=64)
    outside = tmp_path / "elsewhere"
    browsed = write_gguf(outside / "Inkling-2-Mini-dflash-Q8_0.gguf", "inkling2-dflash", vocab=64)
    bad = write_gguf(outside / "Inkling-2-Mini-dflash-BAD.gguf", "inkling2-dflash", vocab=99)
    qwen_folder = tmp_path / "qwen"
    qwen = write_gguf(qwen_folder / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    write_gguf(qwen_folder / "mmproj-Q8_0.gguf", "clip")
    far_mmproj = write_gguf(outside / "mmproj-F16.gguf", "clip")

    ink_row = row_for(lab, ink, name="Inkling")
    qwen_row = row_for(lab, qwen, name="Qwen")
    models.save_rows(lab, [ink_row, qwen_row])

    async def pick(editor, kind: str, path: Path) -> None:
        editor._open_picker(kind)
        await pilot.pause()
        screen = pilot.app.screen
        assert screen.__class__.__name__ == "CandidateScreen"
        table = screen.query_one("#picker-table")
        assert table.row_count == len(screen.candidates) + 1
        screen.action_browse()
        await pilot.pause()
        prompt = pilot.app.screen
        assert prompt.__class__.__name__ == "PromptScreen"
        prompt.query_one("#prompt-input").value = str(path)
        prompt.action_accept()
        await pilot.pause()

    async def check() -> None:
        nonlocal pilot
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.open_editor(ink_row["id"])
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")

            # Browse row exists and a nearby candidate keeps the picker open.
            assert nearby.is_file()
            await pick(editor, "draft", bad)
            await pilot.pause()
            assert editor.model_row["draft_model"] == ""

            await pick(editor, "draft", browsed)
            await pilot.pause()
            assert editor.model_row["draft_model"] == str(browsed)

            page.open_editor(qwen_row["id"])
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            await pick(editor, "mmproj", far_mmproj)
            await pilot.pause()
            assert editor.model_row["mmproj"] == str(far_mmproj)
            assert editor.model_row["vision"] is True

    pilot = None
    run(check())


# --------------------------------------------------------------------------
# ED06 / ED07 / ED08 / ED12: page keys and the MTP line
# --------------------------------------------------------------------------
def _seed_editor(tmp: Path):
    lab = make_lab(tmp)
    path = write_gguf(tmp / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    models.scan_folder(lab, str(tmp / "models"))
    row = models.load_rows(lab).rows[0]
    assert path.is_file()
    return lab, row


def test_editor_ctrl_s_and_escape_save_and_go_back(tmp_path: Path) -> None:
    lab, row = _seed_editor(tmp_path)

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.open_editor(row["id"])
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")
            assert row["name"] in str(editor.query_one("#editor-state").render())

            models.set_field(editor.model_row, "ctx", "262144")
            await pilot.press("ctrl+s")
            await pilot.pause()
            saved = models.find_row(lab, row["id"])
            assert str(saved["ctx"]) == "262144" and saved["saved"]
            assert (lab.run_dir / f"{row['id']}.json").is_file()

            models.set_field(editor.model_row, "temp", "0.9")
            await pilot.press("escape")
            await pilot.pause()
            assert pilot.app.current_page == "models"
            assert float(models.find_row(lab, row["id"])["temp"]) == 0.9

    run(check())


def test_editor_g_reset_r_copy_and_delete_ask_first(tmp_path: Path, monkeypatch) -> None:
    lab, row = _seed_editor(tmp_path)

    class FakeServer:
        def __init__(self) -> None:
            self.started: list[dict] = []

        def is_alive(self) -> bool:
            return False

        def start(self, model=None, on_line=None):
            self.started.append(dict(model or {}))
            return ActionResult(True, "started fake")

    fake = FakeServer()

    async def check() -> None:
        async with HyperLab(lab_paths=lab).run_test(size=(120, 36)) as pilot:
            from hyperlab.services import server as server_service

            server_service.install_service(fake)
            await pilot.press("2")
            await pilot.pause()
            page = pilot.app.query_one("#page-models")
            page.open_editor(row["id"])
            await pilot.pause()
            await pilot.pause()
            editor = pilot.app.query_one("#page-editor")

            models.set_field(editor.model_row, "ctx", "65536")
            editor._store()
            await pilot.press("g")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            reset = models.find_row(lab, row["id"])
            assert str(reset["ctx"]) == "131072" and reset["gguf"] == row["gguf"]

            await pilot.press("r")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            assert fake.started and fake.started[0]["id"] == row["id"]

            await pilot.press("c")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "PromptScreen"
            pilot.app.screen.query_one("#prompt-input").value = "Qwen alt"
            pilot.app.screen.action_accept()
            await pilot.pause()
            assert len(models.load_rows(lab).rows) == 2
            assert str(editor.model_id).startswith("copy")

            await pilot.press("delete")
            await pilot.pause()
            assert pilot.app.screen.__class__.__name__ == "Dialog"
            await pilot.press("y")
            await pilot.pause()
            assert [item["id"] for item in models.load_rows(lab).rows] == [row["id"]]
            assert pilot.app.current_page == "models"

    run(check())


# --------------------------------------------------------------------------
# C13 / C14: gate notes before a config, and the previous run log
# --------------------------------------------------------------------------
def test_gate_note_is_applied_before_a_run_config_is_written(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    model = write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    row = row_for(lab, model)
    row["args"] = {
        "--model": str(model),
        "--max-context": "131072",
        "--kv": "q4_0",
        "--threads": "6",
        "--prompt-batch": "1024",
        "--no-graphs": "on",
    }
    models.save_rows(lab, [row])
    lab.run_dir.mkdir(parents=True, exist_ok=True)
    note = lab.run_dir / f"{row['id']}.json.gate.json"
    note.write_text(
        json.dumps({"launcher_id": row["id"], "removed": ["--no-graphs"]}),
        encoding="utf-8",
    )

    path = runconfig.write_run_config(lab, row)

    assert not note.exists()
    saved = models.find_row(lab, row["id"])
    assert saved["args"]["--no-graphs"] in ("", "off")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    assert "--no-graphs" not in cfg["args"]


def test_server_start_rotates_the_previous_log(tmp_path: Path) -> None:
    from hyperlab.services.server import ServerService, PortHolder  # noqa: F401

    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    lab = make_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"engine")
    model = write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    row = row_for(lab, model)
    write_models(lab, [row])
    lab.logs_dir.mkdir(parents=True, exist_ok=True)
    lab.settings_file.write_text(
        json.dumps({"server_log": True, "engine_log": True}), encoding="utf-8"
    )
    log = lab.logs_dir / f"{row['id']}.log"
    log.write_text("old run\n", encoding="utf-8")

    calls: list[Path] = []
    original = runconfig.rotate_run_log

    def spy(path):
        calls.append(Path(path))
        return original(path)

    runconfig.rotate_run_log = spy
    try:
        class FakeProcess:
            pid = 111

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        svc = ServerService(
            lab,
            process_factory=lambda argv, cwd, log_path: FakeProcess(),
            http=lambda url, timeout: (200, '{"loaded": true}'),
            probe=lambda port: False,
            holder=lambda port: None,
            stage_runner=lambda argv, on_line, cwd: 0,
          )
        started = svc.start()
    finally:
        runconfig.rotate_run_log = original

    assert started.ok, started.message
    previous = lab.logs_dir / f"{row['id']}.previous.log"
    assert previous.read_text(encoding="utf-8") == "old run\n"
    assert log.read_text(encoding="utf-8") == ""
    assert calls and calls[0] == log


# --------------------------------------------------------------------------
# E02: a visible lane banner, and none when the lane matches
# --------------------------------------------------------------------------
def _pathyper_with_engine(tmp: Path):
    from test_engine_wiring import make_paths

    paths = make_paths(tmp)
    paths.engine_file.parent.mkdir(parents=True, exist_ok=True)
    paths.engine_file.write_bytes(b"engine")
    return paths


def test_engine_page_shows_and_hides_the_lane_banner(tmp_path: Path) -> None:
    from textual.widgets import Static

    async def check(width: int, height: int) -> None:
        paths = _pathyper_with_engine(tmp_path / f"{width}x{height}")
        paths.build_file.parent.mkdir(parents=True, exist_ok=True)
        paths.build_file.write_text(
            json.dumps({"arch": "120", "lane": "120"}), encoding="utf-8"
        )
        app = HyperLab(lab_paths=paths)
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            page.host = fake_host()
            page.settings = page.settings or None
            page.reload()
            await pilot.pause(0.1)
            banner = app.query_one("#engine-lane-banner", Static)
            assert banner.display is True
            text = str(banner.render())
            assert "sm_120" in text and "sm_86" in text
            assert "RTX 3090" in text
            assert_fits(app, width, height)

            paths.build_file.write_text(
                json.dumps({"arch": "86", "lane": "86"}), encoding="utf-8"
            )
            page.reload()
            await pilot.pause(0.1)
            assert banner.display is False
            assert str(banner.render()) == ""

    run(check(120, 36))
    run(check(80, 24))


# --------------------------------------------------------------------------
# H05: lane advice reaches the run feed as well as the editor
# --------------------------------------------------------------------------
def test_run_feed_carries_lane_advice(tmp_path: Path) -> None:
    from hyperlab.services.server import ServerService

    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    lab = make_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True, exist_ok=True)
    lab.engine_file.write_bytes(b"engine")
    model = write_gguf(tmp_path / "models" / "Qwen-Q4.gguf", "qwen35moe", nextn=1)
    row = row_for(lab, model, kv="q8_0", ctx=131072)
    write_models(lab, [row])
    lab.build_file.parent.mkdir(parents=True, exist_ok=True)
    lab.build_file.write_text(json.dumps({"arch": "60", "lane": "60"}), encoding="utf-8")

    class FakeProcess:
        pid = 222

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    svc = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: FakeProcess(),
        http=lambda url, timeout: (200, '{"loaded": true}'),
        probe=lambda port: False,
        holder=lambda port: None,
        stage_runner=lambda argv, on_line, cwd: 0,
    )
    started = svc.start()
    assert started.ok, started.message
    assert any(line.startswith("warn") and "q8_0" in line for line in svc.task_lines)
