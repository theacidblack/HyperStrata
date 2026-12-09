"""A build installs into the kept-engine store, and the launch path reads it.

Every engine here is a few bytes under a temporary root: nothing is built and
no process is started.  The store is the real :class:`EngineStore`; one test
patches its install to raise, to prove the flat path still ends launchable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import plan, platform  # noqa: E402
from hyperlab.services import args, build, engines, runconfig, update  # noqa: E402

FAMILIES = {"qwen4exp": "qwen4"}


def make_lab(tmp_path: Path) -> SimpleNamespace:
    home = tmp_path / "lab"
    dev = tmp_path / "dev"
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "CMakeLists.txt").write_text(
        "project(hyper VERSION 0.2.0 LANGUAGES CXX)\n", encoding="utf-8"
    )
    return SimpleNamespace(
        dev_root=dev,
        lab_home=home,
        engine_file=dev / "build" / platform.engine_name(),
        engines_file=home / "engines.json",
        backup_dir=home / "backup",
        logs_dir=home / "logs",
        run_dir=home / "run",
        packs_dir=home / "packs",
        settings_file=home / "settings.json",
    )


def make_built(lab: SimpleNamespace) -> Path:
    built = Path(lab.dev_root) / "build-hyper" / "Release" / platform.engine_name()
    built.parent.mkdir(parents=True)
    built.write_bytes(b"engine")
    return built


def make_plan(built: Path, arch: str = "86") -> plan.Plan:
    return plan.Plan(
        command=[],
        blockers=[],
        notes=[],
        build_dir="build-hyper",
        exe_path=str(built),
        needs_vcvars=False,
        arch=arch,
    )


def make_row() -> dict:
    row = {
        "id": "row-qwen4exp",
        "name": "Row Qwen4",
        "family": "qwen4",
        "arch": "qwen4exp",
        "gguf": "qwen4exp.gguf",
    }
    args.initialize(row)
    return row


def plant_entry(store: update.EngineStore, folder: Path, version: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / platform.engine_name()).write_bytes(b"stored")
    store.install(folder, version, "86")


def test_a_built_engine_lands_in_the_store_and_becomes_current(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    built = make_built(lab)
    (built.parent / platform.vision_name()).write_bytes(b"vision")

    result = build.install_built_engine(lab, make_plan(built), lambda _line: None)

    assert result.ok and result.found
    store = update.EngineStore(lab.lab_home)
    current = store.current()
    assert current is not None
    assert current.version == update.EngineVersion.parse("0.2.0")
    assert current.lane == "86"
    assert (current.path / platform.engine_name()).is_file()
    assert (current.path / platform.vision_name()).is_file()


def test_an_install_reports_the_oldest_engine_it_removed(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    store = update.EngineStore(lab.lab_home)
    for version in ("0.1.0", "0.1.1", "0.1.2"):
        plant_entry(store, tmp_path / f"plant-{version}", version)
    built = make_built(lab)
    lines: list[str] = []

    result = build.install_built_engine(lab, make_plan(built), lines.append)

    assert result.ok and result.found
    kept = [str(entry.version) for entry in store.entries()]
    assert kept == ["0.2.0", "0.1.2", "0.1.1"]
    assert any("removed" in line and "0.1.0" in line for line in lines)


def test_a_store_failure_falls_back_to_the_flat_engine(
    tmp_path: Path, monkeypatch
) -> None:
    lab = make_lab(tmp_path)
    built = make_built(lab)

    def refused(self, source_dir, version, lane):
        raise update.UpdateError("the store root is not writable")

    monkeypatch.setattr(update.EngineStore, "install", refused)
    lines: list[str] = []

    result = build.install_built_engine(lab, make_plan(built), lines.append)

    assert result.ok and result.found
    assert Path(lab.engine_file).is_file()
    assert any("store" in line and "not used" in line for line in lines)


def test_run_config_launches_the_store_current_engine(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    flat = Path(lab.engine_file)
    flat.parent.mkdir(parents=True, exist_ok=True)
    flat.write_bytes(b"flat")

    cfg = runconfig.build_run_config(make_row(), lab, probe=False)
    assert cfg["exe"] == str(flat)

    store = update.EngineStore(lab.lab_home)
    plant_entry(store, tmp_path / "stored", "0.2.0")
    current = store.current()
    assert current is not None
    stored = current.path / platform.engine_name()

    cfg = runconfig.build_run_config(make_row(), lab, probe=False)
    assert cfg["exe"] == str(stored)


def test_the_engine_list_shows_store_entries_beside_flat_ones(
    tmp_path: Path,
) -> None:
    lab = make_lab(tmp_path)
    flat = Path(lab.engine_file)
    flat.parent.mkdir(parents=True, exist_ok=True)
    flat.write_bytes(b"flat")
    store = update.EngineStore(lab.lab_home)
    plant_entry(store, tmp_path / "stored", "0.2.0")
    current = store.current()
    assert current is not None
    stored = current.path / platform.engine_name()

    rows = engines.list_engines(lab)
    files = [str(row.get("file") or "") for row in rows]
    assert str(flat) in files
    assert str(stored) in files
    assert len(files) == len(set(files))


def test_the_list_does_not_repeat_the_store_binary(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    store = update.EngineStore(lab.lab_home)
    plant_entry(store, tmp_path / "stored", "0.2.0")
    current = store.current()
    assert current is not None
    lab.engine_file = current.path / platform.engine_name()

    rows = engines.list_engines(lab)
    files = [str(row.get("file") or "").lower() for row in rows]
    assert files.count(str(lab.engine_file).lower()) == 1
