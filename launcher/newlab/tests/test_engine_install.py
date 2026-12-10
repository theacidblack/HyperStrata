"""Engine install, restore, probe, restart, open folder and migrate.

Every install lands in a temporary LAB_HOME.  No engine and no server is
started: the server service gets fake processes and a fake stage runner.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, plan  # noqa: E402
from gguf_stub import write_gguf  # noqa: E402
from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.app import HyperLab  # noqa: E402
from hyperlab.pages.engine.page import EnginePage  # noqa: E402
from hyperlab.pages.engine.screens.migrate import (  # noqa: E402
    apply_migration,
    find_old_lab,
    plan_migration,
)
from hyperlab.services import build_config, engines  # noqa: E402
from hyperlab.services.server import ServerService  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def make_lab(tmp_path: Path) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    (dev / "serve").mkdir(parents=True)
    (dev / "serve" / "server.py").write_text("print('fake')", encoding="utf-8")
    (dev / "tools").mkdir(parents=True)
    home = tmp_path / "lab"
    (home / "logs").mkdir(parents=True)
    (home / "run").mkdir(parents=True)
    (home / "backup").mkdir(parents=True)
    engine = dev / "build" / "hyper.exe"
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"old-engine")
    return replace(
        catalog.paths(),
        dev_root=dev,
        lab_home=home,
        models_file=home / "models.repo.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=engine,
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        user_presets_file=home / "presets.json",
        backup_dir=home / "backup",
    )


def fake_host() -> plan.Host:
    return plan.Host(
        os="windows",
        arch="AMD64",
        cpu_isa="avx2",
        cpu_name="Fake CPU",
        gpu_cc="8.6",
        gpu_name="Fake GPU",
        toolkits=(),
        has_ninja=True,
        has_vcvars=True,
        has_cmake=True,
        cores=8,
        threads=16,
        ram_gib=31.9,
    )


def make_page(lab: catalog.LabPaths, server=None) -> EnginePage:
    page = EnginePage(server=server or FakeServer())
    page._lab_paths = lambda: lab  # type: ignore[method-assign]
    page.host = fake_host()
    return page


class FakeServer:
    def __init__(self, port: int = 8080, alive: bool = False) -> None:
        self.port = port
        self.alive = alive
        self.model_name = "fake model"
        self.events: list[str] = []
        self.started_with = None

    def update_paths(self, lab) -> bool:
        return True

    def is_alive(self) -> bool:
        return self.alive

    def start(self, model=None, on_line=None):
        self.events.append("start")
        self.started_with = model
        self.alive = True
        return ActionResult(True, "started")

    def stop(self):
        self.events.append("stop")
        self.alive = False
        return ActionResult(True, "stopped")

    def running_model_id(self) -> str:
        return "m" if self.alive else ""

    def select_model(self, model_id=None):
        return {"id": "m", "title": "m"}


# --------------------------------------------------------------------------
# Target finding: file, folder, zip
# --------------------------------------------------------------------------
def test_find_target_reads_a_file_and_a_folder(tmp_path: Path) -> None:
    exe = tmp_path / "somewhere" / "hyper.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"engine")
    kind, target, _note = engines.find_target(exe)
    assert (kind, target) == ("file", exe)

    folder = tmp_path / "drop" / "hyper"
    folder.mkdir(parents=True)
    (folder / "hyper.exe").write_bytes(b"engine")
    kind, target, _note = engines.find_target(tmp_path / "drop")
    assert kind == "file" and target == folder / "hyper.exe"

    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "CMakeLists.txt").write_text("project(hyper)", encoding="utf-8")
    kind, target, note = engines.find_target(source)
    assert kind == "source" and target == source and note == ""

    missing = engines.find_target(tmp_path / "nope")
    assert missing[0] == "none" and "does not exist" in missing[2]


def test_zip_extracts_under_the_lab_and_finds_the_engine(tmp_path: Path) -> None:
    import zipfile

    lab = make_lab(tmp_path)
    page = make_page(lab)
    pack = tmp_path / "engine.zip"
    with zipfile.ZipFile(pack, "w") as handle:
        handle.writestr("bundle/hyper.exe", b"zip-engine")
    kind, target, label, _note = page.resolve_update(pack)
    assert kind == "file" and target is not None and label == "engine.zip"
    assert target.read_bytes() == b"zip-engine"
    assert Path(target).is_relative_to(lab.lab_home)
    assert str(lab.dev_root) not in str(target)


def test_update_from_a_bad_path_refuses_in_one_sentence(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    result = page.update_from(tmp_path / "nothing-here")
    assert result.ok is False
    assert "does not exist" in result.message
    empty = tmp_path / "empty"
    empty.mkdir()
    refused = page.update_from(empty)
    assert refused.ok is False and "no CMakeLists.txt" in refused.message


# --------------------------------------------------------------------------
# Install, backup, restore
# --------------------------------------------------------------------------
def test_install_needs_a_confirm_and_backs_up_first(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")

    page = make_page(lab)
    assert page.install(source).ok is False
    assert lab.engine_file.read_bytes() == b"old-engine"

    result = page.install(source, confirm=True)
    assert result.ok, result.message
    assert lab.engine_file.read_bytes() == b"new-engine"
    backup = result.data
    assert isinstance(backup, Path) and backup.is_file()
    assert backup.read_bytes() == b"old-engine"
    assert backup.parent == lab.backup_dir
    assert backup.name in result.message
    note = lab.lab_home / "engine-install.txt"
    assert note.is_file() and "new-engine" not in note.read_text(encoding="utf-8")
    assert "sha-256" in note.read_text(encoding="utf-8").lower()


def test_install_surfaces_the_bundle_refusal_for_a_jetson_card(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")

    page = make_page(lab)
    page.host = replace(fake_host(), gpu_cc="7.2")
    result = page.install(source, confirm=True)
    assert result.ok, result.message
    assert "Jetson Xavier" in result.message, "the refusal is said at install time"


def test_install_surfaces_a_bundle_named_for_the_wrong_toolkit(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    source = tmp_path / "download" / "hyper-cu12-0.2.0.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")

    page = make_page(lab)  # the fake host is sm_86, so cuda13 is its bundle
    result = page.install(source, confirm=True)
    assert result.ok, result.message
    assert "cu12" in result.message and "cuda13" in result.message


def test_install_leaves_a_matching_bundle_message_alone(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    source = tmp_path / "download" / "hyper-cu13-0.2.0.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")

    page = make_page(lab)
    result = page.install(source, confirm=True)
    assert result.ok, result.message
    assert "cuda13" not in result.message
    assert "cuda12" not in result.message


def test_install_refuses_the_installed_file_and_a_running_server(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    refused = page.install(lab.engine_file, confirm=True)
    assert refused.ok is False and "installed engine already" in refused.message

    page = make_page(lab, FakeServer(alive=True))
    source = tmp_path / "other" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"x")
    running = page.install(source, confirm=True)
    assert running.ok is False and "running" in running.message


def test_restore_numbers_backups_and_asks_first(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    engine = lab.engine_file
    older = lab.backup_dir / "hyper-2026-11-01-1000.exe"
    newer = lab.backup_dir / "hyper-2026-11-02-1000.exe"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    os_times = (1_700_000_000, 1_700_100_000)
    for path, stamp in zip((older, newer), os_times):
        import os

        os.utime(path, (stamp, stamp))

    rows = engines.backup_rows(lab)
    assert [row["number"] for row in rows[:2]] == [1, 2]
    assert rows[0]["name"] == "hyper-2026-11-02-1000.exe"
    assert rows[1]["name"] == "hyper-2026-11-01-1000.exe"

    page = make_page(lab)
    unconfirmed = page.restore(1)
    assert unconfirmed.ok is False and "confirm" in unconfirmed.message
    assert engine.read_bytes() == b"old-engine"

    restored = page.restore(1, confirm=True)
    assert restored.ok, restored.message
    assert engine.read_bytes() == b"newer"
    missing = page.restore(99)
    assert missing.ok is False and "does not exist" in missing.message


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------
def test_probe_is_cached_and_a_failure_is_one_sentence(tmp_path: Path) -> None:
    engine = tmp_path / "hyper.exe"
    engine.write_bytes(b"engine")
    calls: list[list[str]] = []

    def runner(argv, timeout):
        calls.append(list(argv))
        return 0, b"hyper 1.2.3\ncuda arch 86;89\n", b""

    first = engines.probe_version(engine, runner=runner)
    second = engines.probe_version(engine, runner=runner)
    assert first.version == "1.2.3" and first.arch == ("86", "89")
    assert second.cached is True
    assert len(calls) == 1

    def broken(argv, timeout):
        raise OSError("cannot execute")

    dead = engines.probe_version(engine, runner=broken)
    # The same bytes were already answered; a new file pays for the failure.
    assert dead.cached is True


def test_probe_reads_the_build_stamp_line(tmp_path: Path) -> None:
    # The binary prints "build <UTC>+<commit>" under its version line; the probe must surface it so
    # the lab can show which commit and when a binary was built. Without the line, build stays empty.
    engine = tmp_path / "hyper-stamped.exe"
    engine.write_bytes(b"engine")

    def runner(argv, timeout):
        return 0, b"hyper 0.2.0\nbuild 2026-12-10T21:47:00Z+abc1234def\ncuda arch 86\n", b""

    info = engines.probe_version(engine, runner=runner)
    assert info.version == "0.2.0"
    assert info.build == "2026-12-10T21:47:00Z+abc1234def"


def test_probe_failure_names_a_reason_not_a_traceback(tmp_path: Path) -> None:
    engine = tmp_path / "hyper-dead.exe"
    engine.write_bytes(b"not an executable on purpose")

    def broken(argv, timeout):
        raise OSError("cannot execute")

    info = engines.probe_version(engine, runner=broken)
    assert info.version == ""
    assert info.error.startswith("the engine could not be asked")
    assert "Traceback" not in info.error and "\n" not in info.error


# --------------------------------------------------------------------------
# Open folder, restart
# --------------------------------------------------------------------------
def test_open_lab_folder_calls_the_os_opener(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)
    opened: list[Path] = []
    page.folder_opener = lambda folder: opened.append(Path(folder)) or True
    result = page.open_lab_folder()
    assert result.ok and opened == [lab.lab_home]
    assert str(lab.lab_home) in result.message

    page.folder_opener = lambda folder: False
    failed = page.open_lab_folder()
    assert failed.ok is False and "did not open" in failed.message


def test_restart_stops_waits_for_the_port_then_starts(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)

    class Recording:
        def __init__(self, server: FakeServer) -> None:
            self.server = server

        def update_paths(self, lab) -> bool:
            return True

        def is_alive(self) -> bool:
            return self.server.is_alive()

        def start(self, model=None, on_line=None):
            self.server.events.append("start")
            self.server.started_with = model
            self.server.alive = True
            return ActionResult(True, "started")

        def stop(self):
            self.server.events.append("stop")
            self.server.alive = False
            return ActionResult(True, "stopped")

        def running_model_id(self) -> str:
            return "m"

        def select_model(self, model_id=None):
            return {"id": "m", "title": "m"}

        def model_name(self) -> str:
            return "m"

        @property
        def port(self) -> int:
            return self.server.port

    service = FakeServer(port=8099, alive=True)
    page = make_page(lab, Recording(service))
    waits: list[int] = []
    page.port_waiter = lambda port: waits.append(port) or True

    assert page.restart().ok is False
    result = page.restart(confirm=True)
    assert result.ok, result.message
    assert service.events == ["stop", "start"]
    assert waits == [8099]
    assert service.started_with == {"id": "m", "title": "m"}

    idle = make_page(lab, FakeServer(alive=False))
    assert idle.restart(confirm=True).ok is False
    assert "No model is running" in idle.restart(confirm=True).message


def test_start_goes_through_the_tokenizer_then_the_server(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    gguf = write_gguf(tmp_path / "model.gguf", "qwen35moe", nextn=1)
    lab.runtime_models_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "qwen-test",
                        "title": "Qwen test",
                        "gguf": str(gguf),
                        "port": 8099,
                        "ctx": "131072",
                        "kv": "q4_0",
                        "threads": "6",
                        "batch": "1024",
                        "draft": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    stages: list[list[str]] = []
    factory_calls: list[list[str]] = []

    class FakeProcess:
        pid = 4242

        def poll(self):
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self) -> None:
            pass

    service = ServerService(
        lab,
        process_factory=lambda argv, cwd, log: factory_calls.append(list(argv)) or FakeProcess(),
        probe=lambda port: False,
        holder=lambda port: None,
        stage_runner=lambda argv, on_line, cwd: stages.append(list(argv)) or 0,
        clock=lambda: 1000.0,
        python="python",
    )
    page = make_page(lab, service)
    result = page.start(confirm=True)
    assert result.ok, result.message
    assert stages and any(str(part).endswith("hyper_tokenizer.py") for part in stages[0])
    argv = factory_calls[0]
    assert Path(argv[1]).as_posix().endswith("serve/server.py")
    assert "--engine" in argv and "hyper" in argv and "--config" in argv


# --------------------------------------------------------------------------
# Migrate
# --------------------------------------------------------------------------
def test_migrate_copies_skips_and_never_deletes(tmp_path: Path) -> None:
    old = tmp_path / "old-lab"
    (old / "packs").mkdir(parents=True)
    (old / "models.json").write_text("{\"models\": []}", encoding="utf-8")
    (old / "settings.json").write_text("{\"tick\": 2}", encoding="utf-8")
    (old / "packs" / "qwen" / "tokenizer").mkdir(parents=True)
    (old / "packs" / "qwen" / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

    lab = make_lab(tmp_path)
    lab.runtime_models_file.parent.mkdir(parents=True, exist_ok=True)
    lab.runtime_models_file.write_text("{\"models\": [\"newer\"]}", encoding="utf-8")
    import os

    os.utime(lab.runtime_models_file, (2_000_000_000, 2_000_000_000))

    assert find_old_lab(old) == old
    current = plan_migration(old, lab)
    copied = {Path(item["src"]).name for item in current["copy"]}
    skipped = {Path(item["src"]).name for item in current["skip"]}
    assert "settings.json" in copied
    assert "vocab.json" in copied
    assert "models.json" in skipped

    refused = apply_migration(current)
    assert refused[0] is False and "confirm" in refused[1]
    assert not (lab.lab_home / "presets.json").exists()

    ok, message = apply_migration(current, confirm=True)
    assert ok and "imported" in message
    assert (lab.lab_home / "settings.json").is_file()
    assert (lab.lab_home / "packs" / "qwen" / "tokenizer" / "vocab.json").is_file()
    assert lab.runtime_models_file.read_text(encoding="utf-8") == "{\"models\": [\"newer\"]}"
    assert (old / "models.json").is_file() and (old / "packs").is_dir()


def test_migrate_copies_build_json_and_keeps_the_old_saved_lane(
    tmp_path: Path,
) -> None:
    old = tmp_path / "old-lab"
    old.mkdir()
    (old / "models.json").write_text("{\"models\": []}", encoding="utf-8")
    # The previous format: a saved arch and no gpu key.
    (old / "build.json").write_text(
        json.dumps(
            {
                "arch": "89",
                "jobs": "6",
                "dir": "build-hyper",
                "cuda": "auto",
                "isa": "auto",
            }
        ),
        encoding="utf-8",
    )
    lab = make_lab(tmp_path)

    current = plan_migration(old, lab)
    copied = {Path(item["src"]).name for item in current["copy"]}
    assert "build.json" in copied

    ok, message = apply_migration(current, confirm=True)
    assert ok, message
    assert lab.build_file.is_file()
    loaded = build_config.load(lab, cores=8)
    assert loaded.lanes == (89,)
    assert loaded.gpu == "manual"


def test_migrate_page_shows_the_plan(tmp_path: Path) -> None:
    old = tmp_path / "old-lab"
    old.mkdir()
    (old / "models.json").write_text("{\"models\": []}", encoding="utf-8")
    lab = make_lab(tmp_path)

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            page = app.query_one("#page-engine")
            result = page.migrate_from(old)
            await pilot.pause()
            assert result.ok, result.message
            from hyperlab.pages.engine.screens.migrate import MigrateScreen

            screen = app.screen
            assert isinstance(screen, MigrateScreen)
            assert any("models.json" in line for line in screen.lines())
            screen.dismiss(None)
            await pilot.pause()

            missing = page.migrate_from(tmp_path / "absent")
            assert missing.ok is False and "no models.json" in missing.message

    run(check())


def test_source_folder_is_checked_and_applied_to_the_plan(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page = make_page(lab)

    missing = page.prepare_source_build(tmp_path / "absent")
    assert missing.ok is False and "does not exist" in missing.message

    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "CMakeLists.txt").write_text("project(hyper)", encoding="utf-8")
    no_src = page.prepare_source_build(bare)
    assert no_src.ok is False and "no src" in no_src.message

    source = tmp_path / "engine-src"
    (source / "src").mkdir(parents=True)
    (source / "CMakeLists.txt").write_text("project(hyper)", encoding="utf-8")
    applied = page.prepare_source_build(source)
    assert applied.ok, applied.message
    assert page.source_root == source.resolve()
    assert page.current_plan is not None
    assert str(source.resolve()) in page.current_plan.command


# --------------------------------------------------------------------------
# Render
# --------------------------------------------------------------------------
def _inside_scroll(widget) -> bool:
    node = widget.parent
    while node is not None:
        try:
            if node.styles.overflow_y == "auto":
                return True
        except Exception:  # noqa: BLE001 - a screen has no column/row style
            pass
        node = node.parent
    return False


@pytest.mark.parametrize(("width", "height"), ((120, 36), (80, 24)))
def test_engine_page_with_the_new_panels_fits(width: int, height: int, tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")
    engines.install_engine(lab, source)

    def rendered(app) -> list[str]:
        update = app.screen._compositor.render_full_update()
        lines: list[str] = []
        for item in update.strips:
            if hasattr(item, "values"):
                candidates = list(item.values())
                item = candidates[0] if candidates else None
            elif isinstance(item, dict):
                candidates = list(item.values())
                item = candidates[0] if candidates else None
            lines.append(
                "".join(segment.text for segment in item) if item is not None else ""
            )
        return lines

    async def check() -> None:
        app = HyperLab(lab_paths=lab)
        async with app.run_test(size=(width, height)) as pilot:
            await pilot.pause(0.35)
            if app._refresh_timer is not None:
                app._refresh_timer.stop()
            app.query_one("#page-engine").host = fake_host()
            app.query_one("#page-engine").reload()
            await pilot.pause(0.1)
            for text in rendered(app):
                assert len(text) <= width, (len(text), text[: width + 10])
            for widget in app.screen.walk_children():
                if not widget.display:
                    continue
                assert widget.region.right <= width, (type(widget).__name__, widget.region)
                if not _inside_scroll(widget):
                    assert widget.region.bottom <= height, (type(widget).__name__, widget.region)
            page = app.query_one("#page-engine")
            assert page.styles.overflow_y == "auto"
            assert page.virtual_size.width <= page.size.width

    run(check())
