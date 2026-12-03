"""End-to-end product flow, headless, in a temporary LAB_HOME.

One test per stage plus one test that walks the stages in order as a single
user session.  No engine, server, cmake, nvidia-smi or browser is started:
every process, probe and host read is a fake.  Temp paths only.
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.widgets import ContentSwitcher, DataTable, Input, Static

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_stub import write_gguf  # noqa: E402
from hyperlab import catalog, plan  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.components import Dialog, StatusChip  # noqa: E402
from hyperlab.pages.engine.page import EnginePage  # noqa: E402
from hyperlab.pages.engine.panels.binary.panel import BinaryPanel  # noqa: E402
from hyperlab.pages.engine.panels.build_settings.panel import (  # noqa: E402
    BuildSettingsPanel,
)
from hyperlab.pages.engine.screens.versions import VersionsScreen  # noqa: E402
from hyperlab.pages.logs.page import LogsPage  # noqa: E402
from hyperlab.pages.logs.tail import LogFollower  # noqa: E402
from hyperlab.pages.models.page import ModelsPage  # noqa: E402
from hyperlab.pages.models.panels.model_table.panel import ModelTablePanel  # noqa: E402
from hyperlab.pages.server.page import ServerPage  # noqa: E402
from hyperlab.pages.settings.page import SettingsPage  # noqa: E402
from hyperlab.pages.settings.store import SettingsStore  # noqa: E402
from hyperlab.services import build_config, cpu_topology, engines, models, server  # noqa: E402
from hyperlab.services.process import FakeRunner  # noqa: E402
from hyperlab.tokens import palette  # noqa: E402
from hyperlab.tokens.theme import build_themes  # noqa: E402


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------
# Fakes: host, engine probe, CPU topology, processes
# --------------------------------------------------------------------------
TK133 = plan.Toolkit(
    "13.3", "/cuda/13.3", "/cuda/13.3/bin/nvcc", (75, 80, 86, 89, 90, 100, 103, 120)
)
TK129 = plan.Toolkit("12.9", "/cuda/12.9", "/cuda/12.9/bin/nvcc", plan.LANES)


def fake_host() -> plan.Host:
    return plan.Host(
        os="windows",
        arch="AMD64",
        cpu_isa="avx2",
        cpu_name="Fake CPU 8c/16t",
        gpu_cc="8.6",
        gpu_name="NVIDIA GeForce RTX 3090",
        driver_cuda="13.3",
        toolkits=(TK133, TK129),
        vs_cuda_targets=("13.3", "12.9"),
        has_ninja=True,
        has_vcvars=True,
        has_cmake=True,
        cores=8,
        threads=16,
        ram_gib=31.9,
    )


PROBE_BY_BYTES = {
    b"first-engine": ("1.0.0", ("86",)),
    b"second-engine": ("2.0.0", ("120",)),
    b"new-engine": ("3.0.0", ("89",)),
    b"engine": ("0.5.0", ("86",)),
    b"old-engine": ("0.4.0", ("86",)),
}


def fake_probe(path, timeout: float = engines.PROBE_TIMEOUT, runner=None) -> engines.VersionInfo:
    """A version probe that reads the file's bytes; it never runs the file."""
    target = Path(str(path or ""))
    try:
        data = target.read_bytes()
    except OSError:
        return engines.VersionInfo(error="the file does not exist")
    version, arch = PROBE_BY_BYTES.get(data, ("9.9.9", ("86",)))
    return engines.VersionInfo(version, arch)


class SteppingDateTime(datetime):
    """A clock that moves one minute per call, so backups never collide."""

    _steps = 0

    @classmethod
    def now(cls, tz=None):
        cls._steps += 1
        return datetime(2026, 12, 1, 3, cls._steps % 60, 0, tzinfo=tz)


def fake_topology() -> cpu_topology.Topology:
    return cpu_topology.Topology(
        cores=tuple(
            cpu_topology.CoreInfo(index, 0, (index * 2, index * 2 + 1), "P")
            for index in range(4)
        ),
        logical=8,
        groups=1,
        source="test",
        pinning_available=True,
        pinning_reason=cpu_topology.PINNED_WORD,
    )


class FakeProcess:
    def __init__(self, events: list, pid: int = 4242) -> None:
        self.events = events
        self.pid = pid
        self.code: int | None = None

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.events.append("terminate")
        self.code = 0

    def wait(self, timeout: float | None = None) -> int | None:
        self.events.append("wait")
        return self.code

    def kill(self) -> None:
        self.events.append("kill")
        self.code = 1


@dataclass
class FakeServerKit:
    service: server.ServerService
    events: list
    calls: list
    stages: list


def fake_service(
    lab: catalog.LabPaths,
    *,
    http_loaded: bool = True,
    probe: bool = False,
) -> FakeServerKit:
    events: list = []
    calls: list = []
    stages: list = []

    def stage(argv, on_line, cwd):
        stages.append(list(argv))
        pack = Path(argv[argv.index("--out") + 1]) / "tokenizer"
        pack.mkdir(parents=True, exist_ok=True)
        for name in ("vocab.json", "token_type.json", "tokenizer.json", "merges.txt"):
            (pack / name).write_text("{}", encoding="utf-8")
        if on_line:
            on_line("tokenizer: wrote the pack")
        return 0

    def factory(argv, cwd, log):
        calls.append((list(argv), cwd, log))
        return FakeProcess(events)

    service = server.ServerService(
        lab,
        process_factory=factory,
        http=lambda url, timeout: (
            200,
            json.dumps({"loaded": http_loaded, "max_context": 131072, "model": "fake"}),
        ),
        probe=lambda port: probe,
        holder=lambda port: None,
        stage_runner=stage,
        clock=lambda: 1000.0,
        python="python",
    )
    return FakeServerKit(service, events, calls, stages)


def sandbox_lab(tmp_path: Path) -> catalog.LabPaths:
    root = tmp_path / "sandbox"
    dev = root / "dev"
    dev.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    home.mkdir(parents=True, exist_ok=True)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=home / "models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=home / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


@pytest.fixture(autouse=True)
def no_outside_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """No host probe, engine launch, CPU read or real LAB_HOME in any test."""
    empty = sandbox_lab(tmp_path)
    monkeypatch.setattr(catalog, "paths", lambda: empty)
    monkeypatch.setattr(plan, "detect_host", lambda: fake_host())
    monkeypatch.setattr(engines, "probe_version", fake_probe)
    monkeypatch.setattr(cpu_topology, "read_topology", lambda: fake_topology())
    yield


# --------------------------------------------------------------------------
# Temp lab and small helpers
# --------------------------------------------------------------------------
def make_lab(tmp_path: Path, *, engine_bytes: bytes = b"first-engine") -> catalog.LabPaths:
    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True, exist_ok=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    (dev / "tools").mkdir(parents=True, exist_ok=True)
    home = tmp_path / "lab"
    for name in ("logs", "run", "backup"):
        (home / name).mkdir(parents=True, exist_ok=True)
    engine = dev / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_bytes(engine_bytes)
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=home / "repo-models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "docs" / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        presets_file=home / "presets.json",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def write_model_row(lab: catalog.LabPaths, gguf: Path, *, port: int = 8099) -> dict:
    row = {
        "id": "qwen-test",
        "name": "Qwen test",
        "title": "Qwen test",
        "family": "qwen36",
        "arch": "qwen35moe",
        "gguf": str(gguf),
        "port": port,
        "ctx": "131072",
        "kv": "q4_0",
        "threads": "6",
        "batch": "1024",
        "draft": False,
    }
    lab.runtime_models_file.write_text(json.dumps({"models": [row]}), encoding="utf-8")
    return row


def chip_text(app: HyperLab) -> str:
    return str(app.query_one("#build-chip", StatusChip).render())


def expected_plan(settings: build_config.BuildSettings) -> plan.Plan:
    return plan.plan(build_config.to_request(settings), fake_host())


def _inside_scroll(widget) -> bool:
    parent = widget.parent
    while parent is not None:
        styles = getattr(parent, "styles", None)
        if styles is not None and str(styles.overflow_y) in ("auto", "scroll"):
            return True
        parent = parent.parent
    return False


def assert_fits(app: HyperLab, width: int, height: int) -> None:
    """No widget leaves the screen; a scroll container's content may scroll."""
    for widget in app.screen.walk_children():
        if not widget.display:
            continue
        region = widget.region
        if region.width == 0 and region.height == 0:
            continue
        assert region.right <= width, (type(widget).__name__, region)
        if not _inside_scroll(widget):
            assert region.bottom <= height, (type(widget).__name__, region)


class PageApp(App):
    """Mount one page with the lab paths, without the six-page shell."""

    CSS = ".page { width: 1fr; height: 1fr; }"
    BINDINGS: list = []

    def __init__(self, page, lab: catalog.LabPaths | None = None) -> None:
        super().__init__()
        self.page = page
        self.lab_paths = lab
        self.current_page = ""
        self.animation_level = "none"
        for theme in build_themes():
            self.register_theme(theme)
        self.theme = palette.DEFAULT_THEME

    def compose(self) -> ComposeResult:
        yield self.page

    def action_show_page(self, page: str) -> None:
        self.current_page = page


def catalog_chip(lab: catalog.LabPaths) -> str:
    return catalog.build_chip(catalog.load_build(lab))


# --------------------------------------------------------------------------
# Stage 1: boot
# --------------------------------------------------------------------------
def test_stage_boot_all_pages_and_layout(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)

    async def check(width: int, height: int, resize: bool = False) -> None:
        app = HyperLab(lab_paths=lab)
        app.animation_level = "none"
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            # Heat and Logs read the lab's own folders only, never a real one.
            logs_page = app.query_one("#page-logs")
            logs_page.follower.logs_dir = lab.logs_dir
            logs_page.follower.files(refresh=True)
            assert app.is_running
            for page in app.visible_pages():
                # Settings is pinned and unnumbered; page_number returns 0.
                await pilot.press(str(app.page_number(page)))
                await pilot.pause()
                assert app.current_page == page
                assert app.query_one(f"#page-{page}") is not None
                assert chip_text(app), f"empty chip on {page}"
                assert_fits(app, width, height)
            if resize:
                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                # The densest pages are the layout check at the minimum size.
                for page in ("engine", "settings", "server"):
                    app.action_show_page(page)
                    await pilot.pause()
                    assert app.current_page == page
                    assert chip_text(app), f"empty chip on {page} at 80x24"
                    assert_fits(app, 80, 24)

    run(check(120, 36, resize=True))


# --------------------------------------------------------------------------
# Stage 2: models, editor, save and run config
# --------------------------------------------------------------------------
def test_stage_models_scan_edit_save_and_run_config(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    folder = tmp_path / "models"
    gguf = write_gguf(
        folder / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", nextn=1
    )

    async def check() -> None:
        page = ModelsPage(id="page-models", classes="page")
        host = ContentSwitcher(page, id="page-host", initial="page-models")
        app = PageApp(host, lab)
        app.current_page = "models"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            result = page.scan(str(folder))
            await pilot.pause()
            assert result.ok, result.message

            panel = page.query_one(ModelTablePanel)
            table = app.query_one("#models-table", DataTable)
            assert table.row_count == 1
            row = panel.rows[0]
            assert row["family"] == "qwen36"
            assert row["quant"] == "Q4_K_M"
            assert models.size_text(row) != "--"
            assert models.model_state(row).word == "ready"
            cells = " ".join(str(cell) for cell in table.get_row_at(0))
            assert "Qwen3.6" in cells and "Q4_K_M" in cells
            assert "file ok" in cells and "GB" in cells

            page.open_editor(str(row["id"]))
            await pilot.pause(0.2)
            editor = app.query_one("#page-editor")
            assert editor.model_row is not None
            editor._apply("threads", "6")
            await pilot.pause()
            saved = editor.action_save()
            assert saved.ok, saved.message

            run_path = models.run_config_path(lab, row)
            assert run_path.parent == lab.run_dir and run_path.is_file()
            stored = json.loads(lab.runtime_models_file.read_text(encoding="utf-8"))
            assert stored["models"][0]["threads"] == "6"

            editor.load(str(row["id"]))
            await pilot.pause()
            assert str(editor.model_row["threads"]) == "6"
            page.reload()
            await pilot.pause()
            assert str(panel.rows[0]["threads"]) == "6"

    run(check())


# --------------------------------------------------------------------------
# Stage 3: server start, health, ready, stop, foreign port
# --------------------------------------------------------------------------
def test_stage_server_start_health_ready_stop_and_foreign_port(
    tmp_path: Path, monkeypatch
) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "model.gguf", "qwen35moe", nextn=1)
    row = write_model_row(lab, gguf)
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    service = kit.service

    async def check() -> None:
        page = ServerPage(service, id="page-server", classes="page")
        app = PageApp(page, lab)
        app.current_page = "server"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()

            assert page.start().ok
            for _ in range(60):
                if not page.busy_note:
                    break
                await pilot.pause(0.05)
            assert kit.stages and kit.stages[0][2].endswith("strata_tokenizer.py")
            assert service.task_stage == "server"
            argv, _cwd, _log = kit.calls[0]
            assert Path(argv[1]).as_posix().endswith("serve/server.py")
            assert argv[argv.index("--engine") + 1] == "strata"
            run_file = Path(argv[argv.index("--config") + 1])
            assert run_file.parent == lab.run_dir and run_file.is_file()

            health = page.check_health()
            assert health.ok, health.message
            await pilot.pause()
            assert page.status == "SERVER READY"
            state = str(app.query_one("#server-state", Static).render()).lower()
            assert "ready" in state

            assert page.stop().ok
            for _ in range(60):
                if not page.busy_note:
                    break
                await pilot.pause(0.05)
            assert "terminate" in kit.events
            assert service.snapshot().pid is None

            # A foreign listener is refused with its name and pid, never stopped.
            service._probe = lambda port: True
            service._holder = lambda port: server.PortHolder(
                port, "chrome.exe", 777, "chrome.exe"
            )
            refused = service.start()
            assert refused.ok is False
            assert "chrome.exe" in refused.message and "777" in refused.message
            assert row["id"] == service.select_model()["id"]

    run(check())


# --------------------------------------------------------------------------
# Stage 4: logs tail, filter, search, export and clear
# --------------------------------------------------------------------------
SERVER_LINES = "\n".join(
    [
        "2026-11-30 12:00:00 INFO  loading the model",
        "2026-11-30 12:00:01 ERROR engine stopped",
        " ready  http://127.0.0.1:8099/v1",
        " read      8,192 /   8,192     12.4 s     661 tok/s",
    ]
)


def test_stage_logs_tail_filter_search_export_clear(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    run_log = lab.logs_dir / "qwen-test.log"
    run_log.write_text(SERVER_LINES, encoding="utf-8")
    engine_log = lab.logs_dir / "qwen-test.engine.log"
    engine_log.write_text("hyper: loaded in 8.4 s\n", encoding="utf-8")

    async def check() -> None:
        follower = LogFollower(lab.logs_dir)
        page = LogsPage(follower, id="page-logs", classes="page")
        app = PageApp(page, lab)
        app.current_page = "logs"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.open_file(run_log)
            await pilot.pause()
            view = page.follower.load()
            assert any("ready" in line for line in view.window)
            assert any("ERROR" in line for line in view.window)

            assert page.set_level("warn+err").ok
            await pilot.pause()
            filtered = page.follower.load()
            assert filtered.lines and all("ERROR" in line for line in filtered.lines)

            assert page.set_level("all").ok
            assert page.search("engine").ok
            assert page.follower.search == "engine"
            assert page.follower.load().match_count >= 1
            assert page.step_match(1).ok

            out = tmp_path / "export"
            out.mkdir()
            exported = page.export_selected(str(out))
            assert exported.ok, exported.message
            assert (out / "qwen-test.log").read_text(encoding="utf-8") == SERVER_LINES

            page.action_clear()
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            await pilot.press("n")
            await pilot.pause()
            assert len(list(lab.logs_dir.glob("*.log"))) == 2

            page.action_clear()
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()
            assert list(lab.logs_dir.glob("*.log")) == []

    run(check())


# --------------------------------------------------------------------------
# Stage 5: build settings, commands, success and failure
# --------------------------------------------------------------------------
def test_stage_build_settings_commands_and_build_result(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path, engine_bytes=b"engine")
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)

    async def check() -> None:
        page = EnginePage(server=kit.service, id="page-engine", classes="page")
        app = PageApp(page, lab)
        app.current_page = "engine"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.host = fake_host()
            page.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", floor="auto", dir="build-hyper", jobs="6"
            )
            page.reload()
            page.open_build()
            await pilot.pause()
            screen = app.screen
            assert screen.__class__.__name__ == "BuildScreen"

            # The build screen repeats settings read-only; jobs are edited on the Engine page.
            page.apply_settings(build_config.BuildSettings(lanes=(86,), toolkit="13.3", dir="build-hyper", jobs="4"))
            await pilot.pause()
            assert build_config.load(lab, cores=8).jobs == "4"
            page.settings = None
            page.reload()
            assert page.settings is not None and page.settings.jobs == "4"

            current = expected_plan(page.settings)
            assert page.current_plan is not None
            assert page.current_plan.command == current.command
            assert screen.commands_panel.current is not None
            assert screen.commands_panel.current.command == current.command
            configure = str(screen.query_one("#engine-configure", Static).render())
            build = str(screen.query_one("#engine-build-cmd", Static).render())
            configure_lines = configure.splitlines()
            assert configure_lines[0] == "cmake"
            assert any("-DCMAKE_CUDA_ARCHITECTURES=86-real" in line for line in configure_lines)
            assert "--target" in build

            page.runner = FakeRunner(
                {
                    tuple(current.command): (["-- Configuring done"], 0),
                    tuple(current.build): (["[1/2] building hyper"], 0),
                }
            )
            built = page.build(confirm=True)
            assert built.ok, built.message
            assert any("building hyper" in line for line in page.build_lines)
            saved = json.loads(lab.build_file.read_text(encoding="utf-8"))
            assert saved["lane"] == "86"
            assert "sm_86" in catalog_chip(lab)

            page.settings = build_config.BuildSettings(
                lanes=(120,), toolkit="13.3", dir="build-hyper", jobs="4"
            )
            page.reload()
            failed_plan = expected_plan(page.settings)
            page.runner = FakeRunner(
                {tuple(failed_plan.command): (["CMake Error: no CUDA"], 2)}
            )
            failed = page.build(confirm=True)
            assert failed.ok is False and "exit code 2" in failed.message
            assert "sm_86" in catalog_chip(lab)
            assert json.loads(lab.build_file.read_text(encoding="utf-8"))["lane"] == "86"

    run(check())


# --------------------------------------------------------------------------
# Stage 6: engine versions, activate, restore, update
# --------------------------------------------------------------------------
def test_stage_engine_versions_activate_restore_update(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path, engine_bytes=b"first-engine")
    second = lab.backup_dir / "hyper-2026-11-01-1000.exe"
    second.write_bytes(b"second-engine")
    lab.build_file.write_text(
        json.dumps({"arch": "86", "lane": "86", "dir": "build-hyper"}), encoding="utf-8"
    )
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    monkeypatch.setattr(engines, "datetime", SteppingDateTime)

    async def check() -> None:
        page = EnginePage(server=kit.service, id="page-engine", classes="page")
        app = PageApp(page, lab)
        app.current_page = "engine"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page.reload()
            assert "sm_86" in catalog_chip(lab)

            screen = page.open_versions()
            await pilot.pause()
            assert isinstance(screen, VersionsScreen)
            assert len(screen.rows) == 2
            index = next(
                number
                for number, row in enumerate(screen.rows)
                if not row["active"]
            )
            screen.selected = index
            ok, message = screen.activate()
            assert ok is False and "confirm" in message
            assert isinstance(app.screen, Dialog)
            app.screen.dismiss(True)
            await pilot.pause(0.1)
            assert lab.engine_file.read_bytes() == b"second-engine"

            screen.reload_rows()
            page.reload()
            assert "sm_120" in catalog_chip(lab)
            binary = app.query_one(BinaryPanel)
            assert binary.rendered_values["engine-version"] == "2.0.0"

            backups = engines.backup_rows(lab)
            first_index = next(
                number
                for number, row in enumerate(backups, start=1)
                if Path(row["path"]).read_bytes() == b"first-engine"
            )
            restored = page.restore(first_index, confirm=True)
            assert restored.ok, restored.message
            page.reload()
            assert lab.engine_file.read_bytes() == b"first-engine"
            assert "sm_86" in catalog_chip(lab)

            screen.action_close()
            await pilot.pause()
            assert app.screen is not screen

            folder = tmp_path / "download"
            folder.mkdir()
            (folder / "hyper.exe").write_bytes(b"new-engine")
            before = len(list(lab.backup_dir.glob("*.exe")))
            pending = page.update_from(folder)
            assert pending.ok, pending.message
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            app.screen.dismiss(True)
            await pilot.pause(0.1)
            assert lab.engine_file.read_bytes() == b"new-engine"
            note = lab.lab_home / "engine-install.txt"
            assert note.is_file() and "installed" in note.read_text(encoding="utf-8")
            after = list(lab.backup_dir.glob("*.exe"))
            assert len(after) > before
            assert any(path.read_bytes() == b"first-engine" for path in after)

    run(check())


# --------------------------------------------------------------------------
# Stage 7: settings persistence
# --------------------------------------------------------------------------
def test_stage_settings_tick_mode_logs_and_unknown_keys(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    lab.settings_file.write_text(
        json.dumps({"keep_me": 42, "tick": 1, "run_logs": True}), encoding="utf-8"
    )
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    # SettingsStore.save writes LAB_HOME itself; restore the real one after.
    monkeypatch.setenv("LAB_HOME", str(lab.lab_home))

    async def check() -> None:
        store = SettingsStore(lab)
        page = SettingsPage(
            store=store,
            topology=fake_topology(),
            is_running=lambda: False,
            id="page-settings",
            classes="page",
        )
        async with PageApp(page).run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            tick = page.cycle_tick()
            assert tick.ok, tick.message
            mode = page.cpu_mode()
            assert mode.ok, mode.message
            logs = page.toggle_run_logs()
            assert logs.ok, logs.message

            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["tick"] == 2
            assert saved["mode"] == "all"
            assert saved["run_logs"] is False
            assert saved["keep_me"] == 42
            assert page.status.startswith("settings from settings.json")
            assert "folders" in page.status

            again = SettingsStore(lab)
            assert again.values.tick == 2
            assert again.values.mode == "all"
            assert again.values.run_logs is False

    run(check())


# --------------------------------------------------------------------------
# Stage 8: quit confirm
# --------------------------------------------------------------------------
def test_stage_quit_confirm_cancel_and_exit(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path)
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        app.animation_level = "none"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            await pilot.press("q")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)

            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, Dialog)
            assert app.is_running

            await pilot.press("q")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            await pilot.press("y")
            await pilot.pause()
            assert not app.is_running

    run(check())


# --------------------------------------------------------------------------
# The whole session, in order
# --------------------------------------------------------------------------
def test_full_user_session_in_order(tmp_path: Path, monkeypatch) -> None:
    lab = make_lab(tmp_path, engine_bytes=b"first-engine")
    (lab.backup_dir / "hyper-2026-11-01-1000.exe").write_bytes(b"second-engine")
    lab.build_file.write_text(
        json.dumps({"arch": "86", "lane": "86", "dir": "build-hyper"}), encoding="utf-8"
    )
    folder = tmp_path / "models"
    gguf = write_gguf(
        folder / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", nextn=1
    )
    (lab.logs_dir / "qwen-test.log").write_text(SERVER_LINES, encoding="utf-8")
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    monkeypatch.setattr(catalog, "paths", lambda: lab)
    monkeypatch.setattr(engines, "datetime", SteppingDateTime)
    # SettingsStore.save writes LAB_HOME itself; restore the real one after.
    monkeypatch.setenv("LAB_HOME", str(lab.lab_home))

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        app.animation_level = "none"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            page_engine = app.query_one("#page-engine")
            if app._refresh_timer is not None:
                app._refresh_timer.stop()

            # 1. boot: the shell mounts with a chip; page keys are stage 1.
            assert app.is_running and chip_text(app)
            assert app.current_page == "engine"

            # 2. models: scan, edit, save.
            await pilot.press(str(app.page_number("models")))
            await pilot.pause()
            models_page = app.query_one("#page-models")
            assert models_page.scan(str(folder)).ok
            await pilot.pause()
            row = models_page.query_one(ModelTablePanel).rows[0]
            models_page.open_editor(str(row["id"]))
            await pilot.pause(0.1)
            editor = app.query_one("#page-editor")
            editor._apply("threads", "6")
            await pilot.pause()
            assert editor.action_save().ok
            assert models.run_config_path(lab, row).is_file()

            # 3. server: tokenizer, config, health, ready, stop.
            await pilot.press(str(app.page_number("server")))
            await pilot.pause()
            server_page = app.query_one("#page-server")
            assert server_page.start().ok
            for _ in range(60):
                if not server_page.busy_note:
                    break
                await pilot.pause(0.05)
            assert kit.stages and "strata_tokenizer.py" in kit.stages[0][2]
            argv = kit.calls[0][0]
            assert argv[argv.index("--engine") + 1] == "strata"
            assert Path(argv[argv.index("--config") + 1]).is_file()
            assert server_page.check_health().ok
            await pilot.pause()
            assert server_page.status == "SERVER READY"
            assert server_page.stop().ok

            # 4. logs: open, filter, export.
            await pilot.press(str(app.page_number("logs")))
            await pilot.pause()
            logs_page = app.query_one("#page-logs")
            logs_page.open_file(lab.logs_dir / "qwen-test.log")
            await pilot.pause()
            assert logs_page.set_level("warn+err").ok
            assert logs_page.search("engine").ok
            out = tmp_path / "export"
            out.mkdir()
            assert logs_page.export_selected(str(out)).ok

            # 5. build: settings, commands, a fake build.
            await pilot.press("1")
            await pilot.pause()
            page_engine.host = fake_host()
            page_engine.settings = build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", dir="build-hyper", jobs="6"
            )
            page_engine.reload()
            page_engine.open_build()
            await pilot.pause()
            build_screen = app.screen
            page_engine.apply_settings(build_config.BuildSettings(
                lanes=(86,), toolkit="13.3", dir="build-hyper", jobs="4"
            ))
            await pilot.pause()
            plan_now = expected_plan(page_engine.settings)
            page_engine.runner = FakeRunner(
                {
                    tuple(plan_now.command): (["-- Configuring done"], 0),
                    tuple(plan_now.build): (["[1/2] building hyper"], 0),
                }
            )
            assert page_engine.build(confirm=True).ok
            assert "sm_86" in chip_text(app)
            build_screen.action_close()
            await pilot.pause()

            # 6. engine: activate the second, restore the first.
            versions = page_engine.open_versions()
            await pilot.pause()
            assert len(versions.rows) == 2
            versions.selected = next(
                number for number, item in enumerate(versions.rows) if not item["active"]
            )
            assert versions.activate()[0] is False
            app.screen.dismiss(True)
            await pilot.pause(0.1)
            assert lab.engine_file.read_bytes() == b"second-engine"
            versions.reload_rows()
            page_engine.reload()
            assert "sm_120" in chip_text(app)
            backups = engines.backup_rows(lab)
            first_index = next(
                number
                for number, item in enumerate(backups, start=1)
                if Path(item["path"]).read_bytes() == b"first-engine"
            )
            assert page_engine.restore(first_index, confirm=True).ok
            page_engine.reload()
            assert lab.engine_file.read_bytes() == b"first-engine"
            versions.action_close()
            await pilot.pause()

            # 7. settings: tick, CPU mode, run logs persist together.
            settings_page = app.query_one("#page-settings")
            assert settings_page.cycle_tick().ok
            assert settings_page.cpu_mode().ok
            assert settings_page.toggle_run_logs().ok
            saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
            assert saved["tick"] == 2 and saved["run_logs"] is False

            # 8. quit: confirm.
            await pilot.press("q")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            await pilot.press("y")
            await pilot.pause()
            assert not app.is_running

    run(check())


# --------------------------------------------------------------------------
# The launch -> unload -> back journey, on the real shell
# --------------------------------------------------------------------------
def test_launch_unload_on_server_and_b_back_to_the_task(
    tmp_path: Path, monkeypatch
) -> None:
    """Enter on Launchers starts the model, Server says it stopped, B returns.

    This is the one walk the stage tests leave out: a launch through the real
    shell, the unload question answered from the Server page with its safe
    default first, the stopped state after it, and B back to the task view.
    """
    lab = make_lab(tmp_path, engine_bytes=b"engine")
    lab.build_file.write_text(
        json.dumps({"arch": "86", "lane": "86", "dir": "build-hyper"}),
        encoding="utf-8",
    )
    folder = tmp_path / "models"
    write_gguf(folder / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen35moe", nextn=1)
    kit = fake_service(lab)
    monkeypatch.setattr(server, "_SERVICE", kit.service)
    monkeypatch.setattr(catalog, "paths", lambda: lab)
    monkeypatch.setenv("LAB_HOME", str(lab.lab_home))
    title = "Qwen3.6-35B-A3B-UD-Q4_K_M"

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        app.animation_level = "none"
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()

            # 1. Build: the chip names the code this build carries.
            assert app.current_page == "engine"
            assert "sm_86" in chip_text(app)

            # 2. Models: a scan turns the file into a launcher row.
            await pilot.press(str(app.page_number("models")))
            await pilot.pause()
            assert app.query_one("#page-models").scan(str(folder)).ok
            await pilot.pause()

            # 3. Launchers: one ready row; Enter engages, Enter runs it.
            await pilot.press(str(app.page_number("launchers")))
            await pilot.pause()
            launchers = app.query_one("#page-launchers")
            assert [(row.title, row.state) for row in launchers.rows] == [
                (title, "ready")
            ]
            await pilot.press("enter")
            await pilot.pause()
            assert app.focus_level == "page"
            await pilot.press("enter")
            for _ in range(60):
                await pilot.pause(0.05)
                if kit.service.is_alive():
                    break
            assert kit.service.is_alive()
            assert len(kit.calls) == 1
            assert kit.calls[0][0][kit.calls[0][0].index("--engine") + 1] == "strata"

            # 4. It lands on Server with the load view, then the run's own log.
            assert app.current_page == "server"
            # A fake that is already ready dismisses the load view; the run
            # still lands on Server with the run's own log.
            if app.active_screen_key() == "load":
                await pilot.press("escape")
                await pilot.pause()
            assert app.query_one("#page-server") is not None
            assert len(app.screen_stack) == 1 and app.current_page == "server"
            log = kit.service.log_path()
            assert log is not None
            log.write_text(
                "2026-12-01 03:00:00 INFO  loading the model\n"
                "ready  http://127.0.0.1:8080/v1\n",
                encoding="utf-8",
            )
            server_page = app.query_one("#page-server")
            app.action_show_page("server")
            await pilot.pause()
            app._sync_selection_hint()
            hint = app.selection_hint.lower()
            footer = app.hint_text().lower()
            assert title.lower() in hint and "ready" in hint
            assert "follow" in footer and "health" in footer
            state = str(server_page.query_one("#server-state", Static).render())
            assert "ready" in state.lower()
            assert app.task_origin == "server"

            # 5. X asks first; the safe answer is focused, so Enter keeps it.
            await pilot.press("x")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            assert "stop" in app.screen._title.lower()
            assert getattr(app.focused, "id", "") == "dialog-cancel"
            await pilot.press("enter")
            await pilot.pause()
            assert kit.service.is_alive()
            assert "terminate" not in kit.events

            # 6. X again, Y confirms: the run stops and Server says so.
            await pilot.press("x")
            await pilot.pause()
            await pilot.press("y")
            for _ in range(80):
                await pilot.pause(0.05)
                stopped = str(
                    server_page.query_one("#server-state", Static).render()
                ).lower()
                if "stopped" in stopped:
                    break
            assert "terminate" in kit.events
            assert kit.service.is_alive() is False
            assert "stopped" in stopped
            empty = str(server_page.query_one("#server-empty", Static).render())
            assert "not running" in empty

            # 7. B returns to the task view the run belongs to from any tab.
            await pilot.press("1")
            await pilot.pause()
            assert app.current_page == "engine"
            await pilot.press("b")
            await pilot.pause()
            assert app.current_page == "server"

            # 8. With keep-running off, quit offers only stop-and-quit.
            app.action_show_page("server")
            await pilot.pause()
            await pilot.press("S")
            for _ in range(60):
                await pilot.pause(0.05)
                if kit.service.is_alive():
                    break
            assert kit.service.is_alive()
            assert app.keep_running is False
            await pilot.press("q")
            await pilot.pause()
            assert isinstance(app.screen, Dialog)
            assert app.screen._choices == [
                ("Stop and quit", "stop_quit"),
                ("Cancel", "cancel"),
            ]
            await pilot.press("y")
            await pilot.pause()
            assert not app.is_running
            assert kit.service.is_alive() is False

    run(check())
