"""Settings round-trip and engine update/restore, all on temporary files."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab import platform  # noqa: E402
from hyperlab.pages.settings.install import EngineUpdater  # noqa: E402
from hyperlab.pages.settings.store import SettingsStore  # noqa: E402


def base_lab(tmp_path: Path) -> catalog.LabPaths:
    home = tmp_path / "lab"
    home.mkdir()
    return replace(
        catalog.paths(),
        lab_home=home,
        settings_file=home / "settings.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        engine_file=tmp_path / "dev" / "build" / "hyper.exe",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def test_settings_round_trip_keeps_other_keys(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LAB_HOME", str(tmp_path / "old-home"))
    lab = base_lab(tmp_path)
    lab.settings_file.write_text(
        json.dumps({"mode": "cores", "cores": [2, 3, 4], "tick": 2, "run_logs": True}),
        encoding="utf-8",
    )
    store = SettingsStore(lab)
    assert store.values.lab_home == str(lab.lab_home)
    assert store.dirty is False

    new_home = tmp_path / "moved-lab"
    assert store.set("lab_home", str(new_home)) == ""
    assert store.set("logs_dir", str(new_home / "logs")) == ""
    assert store.dirty is True
    assert store.save() == ""
    assert store.dirty is False
    assert store.save() == "no change to save"

    saved = json.loads(lab.settings_file.read_text(encoding="utf-8"))
    assert saved["pin"] == {"kind": "auto", "logical": []}
    assert saved["tick"] == 2 and saved["run_logs"] is True
    assert saved["lab_home"] == str(new_home)
    assert saved["paths"]["logs_dir"] == str(new_home / "logs")
    assert Path(lab.settings_file.parent / "settings.json.bak").is_file()

    again = SettingsStore(lab)
    assert again.values.lab_home == str(new_home)
    assert again.values.logs_dir == str(new_home / "logs")
    assert again.paths().logs_dir == new_home / "logs"


def test_settings_refuse_empty_and_unknown(tmp_path: Path) -> None:
    store = SettingsStore(base_lab(tmp_path))
    assert "cannot be empty" in store.set("lab_home", "  ")
    assert "not a lab path" in store.set("nonsense", "x")
    assert store.set_many({"lab_home": str(tmp_path / "a"), "logs_dir": ""}) == "logs_dir cannot be empty"


def test_update_backs_up_probes_and_restores(tmp_path: Path) -> None:
    lab = base_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"old-engine")
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")
    calls: list = []

    def runner(argv, timeout):
        calls.append(list(argv))
        return 0, "hyper 0.2.0\n", ""

    updater = EngineUpdater(lab, runner=runner, clock=lambda: 1_700_000_000)
    result = updater.update(source)
    assert result.ok, result.message
    assert result.version == "0.2.0"
    assert lab.engine_file.read_bytes() == b"new-engine"
    assert result.backup is not None and result.backup.read_bytes() == b"old-engine"
    assert calls[0] == [str(lab.engine_file), "--version"]
    assert updater.backups()[0].path == result.backup
    notes = list((lab.lab_home / "backup").glob("install-*.json"))
    assert notes and json.loads(notes[0].read_text(encoding="utf-8"))["sha256"]

    restored = updater.restore(1)
    assert restored.ok, restored.message
    assert lab.engine_file.read_bytes() == b"old-engine"
    assert calls[-1] == [str(lab.engine_file), "--version"]
    # V-SET-05: a restore is verified like an update, so the parsed version is
    # part of the reported success, not just the fact that a copy happened.
    assert restored.version == "0.2.0"
    assert "0.2.0" in restored.message


def test_restore_refuses_a_backup_that_does_not_run(tmp_path: Path) -> None:
    """V-SET-05: a failed probe keeps the present engine, byte for byte."""
    lab = base_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"good-engine")
    backup_dir = lab.lab_home / "backup"
    backup_dir.mkdir(parents=True)
    (backup_dir / "hyper-2026-11-01-1000.exe").write_bytes(b"broken-backup")

    def runner(argv, timeout):
        return 1, "", "not a valid engine\n"

    updater = EngineUpdater(lab, runner=runner)
    result = updater.restore(1)
    assert result.ok is False
    assert "not a valid engine" in result.message
    assert "the present engine was kept" in result.message
    assert lab.engine_file.read_bytes() == b"good-engine"


def test_update_refuses_a_running_engine_and_a_source_tree(tmp_path: Path) -> None:
    lab = base_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"old")
    source = tmp_path / "source"
    source.mkdir()
    (source / "CMakeLists.txt").write_text("project(hyper)", encoding="utf-8")
    updater = EngineUpdater(lab, runner=lambda argv, t: (0, "hyper 1\n", ""), is_running=lambda: True)
    running = updater.update(source)
    assert running.ok is False and "running" in running.message

    idle = EngineUpdater(lab, runner=lambda argv, t: (0, "hyper 1\n", ""), is_running=lambda: False)
    refused = idle.update(source)
    assert refused.ok is False and "no built engine" in refused.message

    (source / "build").mkdir()
    (source / "build" / "hyper.exe").write_bytes(b"built")
    ok = idle.update(source)
    assert ok.ok, ok.message
    assert "built" in ok.message
    assert lab.engine_file.read_bytes() == b"built"


def test_update_refuses_a_zip_and_an_unknown_file(tmp_path: Path) -> None:
    lab = base_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"old-engine")
    updater = EngineUpdater(lab, runner=lambda argv, t: (0, "hyper 1\n", ""))

    pack = tmp_path / "build.zip"
    pack.write_bytes(b"PK\x03\x04not really a zip")
    refused = updater.update(pack)
    assert refused.ok is False
    assert "a .zip is not an engine" in refused.message
    assert f"unpack it and pick the {platform.engine_name()} inside" in refused.message
    assert lab.engine_file.read_bytes() == b"old-engine"

    notes = tmp_path / "notes.txt"
    notes.write_text("not an engine", encoding="utf-8")
    unknown = updater.update(notes)
    assert unknown.ok is False
    assert "notes.txt is not an engine" in unknown.message
    assert lab.engine_file.read_bytes() == b"old-engine"


def test_a_failed_probe_restores_the_old_engine_byte_for_byte(tmp_path: Path) -> None:
    lab = base_lab(tmp_path)
    lab.engine_file.parent.mkdir(parents=True)
    lab.engine_file.write_bytes(b"old-engine")
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"not-an-engine")

    def runner(argv, timeout):
        return 1, "", "boom: this file is not an engine\n"

    updater = EngineUpdater(lab, runner=runner, clock=lambda: 1_700_000_000)
    result = updater.update(source)
    assert result.ok is False
    assert "not an engine" in result.message
    assert "the previous engine was restored" in result.message
    assert lab.engine_file.read_bytes() == b"old-engine"
    assert result.backup is not None
    assert result.backup.read_bytes() == b"old-engine"
    assert not list((lab.lab_home / "backup").glob("install-*.json"))
