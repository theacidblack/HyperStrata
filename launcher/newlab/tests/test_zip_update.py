"""Zip and folder update detection: engine, source, slip and non-repo refusal.

Every archive is built under pytest's ``tmp_path``; no network and no build.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.services import zip_update  # noqa: E402


def make_lab(tmp_path: Path) -> catalog.LabPaths:
    dev = tmp_path / "dev"
    dev.mkdir()
    home = tmp_path / "lab"
    home.mkdir()
    return catalog.LabPaths(
        dev_root=dev,
        lab_home=home,
        models_file=dev / "models.json",
        runtime_models_file=home / "models.json",
        build_file=home / "build.json",
        settings_file=home / "settings.json",
        engine_file=dev / "build" / "hyper.exe",
        engines_file=home / "engines.json",
        gpu_lanes_file=dev / "GPU_LANES.md",
        logs_dir=home / "logs",
        run_dir=home / "run",
    )


def write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as handle:
        for name, data in entries.items():
            handle.writestr(name, data)
    return path


def test_a_zip_with_a_ready_engine_is_installed_not_built(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "bundle.zip",
        {"repo/build/hyper.exe": b"engine", "repo/CMakeLists.txt": b"project"},
    )

    plan = zip_update.inspect(archive)

    assert plan.ok and plan.kind == "engine"
    assert plan.member == "repo/build/hyper.exe"

    lab = make_lab(tmp_path)
    target, reason = zip_update.extract_engine(lab, archive, plan)
    assert target is not None, reason
    assert target.read_bytes() == b"engine"


def test_a_source_zip_replaces_only_the_code_paths(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "source.zip",
        {
            "repo/CMakeLists.txt": b"project(hyper)",
            "repo/src/engine.cpp": b"new code",
            "repo/launcher/newlab/app.py": b"new lab",
            "repo/presets.json": b"shipped",
        },
    )
    plan = zip_update.inspect(archive)
    assert plan.ok and plan.kind == "source"

    lab = make_lab(tmp_path)
    (lab.dev_root / "src").mkdir()
    (lab.dev_root / "src" / "engine.cpp").write_text("old", encoding="utf-8")

    written, reason = zip_update.apply_source(lab, archive, plan)

    assert written == 3, reason
    assert (lab.dev_root / "src" / "engine.cpp").read_bytes() == b"new code"
    assert (lab.dev_root / "launcher" / "newlab" / "app.py").is_file()
    assert not (lab.dev_root / "presets.json").exists()


def test_a_slip_entry_is_refused_before_a_byte_is_written(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "slip.zip",
        {"CMakeLists.txt": b"project", "src/../../outside.cpp": b"bad"},
    )

    plan = zip_update.inspect(archive)

    assert not plan.ok
    assert "outside its folder" in plan.reason


def test_a_non_repo_zip_is_refused_by_name(tmp_path: Path) -> None:
    archive = write_zip(tmp_path / "photo.zip", {"holiday.jpg": b"image"})

    plan = zip_update.inspect(archive)

    assert not plan.ok
    assert "not a HyperStrata code update" in plan.reason


def test_a_folder_with_a_prebuilt_engine_is_an_engine(tmp_path: Path) -> None:
    folder = tmp_path / "ready"
    (folder / "build").mkdir(parents=True)
    (folder / "build" / "hyper.exe").write_bytes(b"engine")
    (folder / "CMakeLists.txt").write_text("project(hyper)", encoding="utf-8")

    plan = zip_update.inspect_folder(folder)

    assert plan.ok and plan.kind == "engine"
    engine, reason = zip_update.engine_in(folder, plan)
    assert engine is not None, reason
    assert engine.read_bytes() == b"engine"


def test_a_source_folder_updates_the_current_tree(tmp_path: Path) -> None:
    folder = tmp_path / "source"
    (folder / "src").mkdir(parents=True)
    (folder / "CMakeLists.txt").write_text("project(hyper)", encoding="utf-8")
    (folder / "src" / "engine.cpp").write_text("new", encoding="utf-8")
    (folder / "build").mkdir()
    (folder / "build" / "hyper.exe").write_bytes(b"stale")

    lab = make_lab(tmp_path)
    written, reason = zip_update.apply_source_folder(lab, folder)

    assert written == 2, reason
    assert (lab.dev_root / "src" / "engine.cpp").read_text(encoding="utf-8") == "new"
    assert not (lab.dev_root / "build" / "hyper.exe").exists()


def test_a_folder_without_code_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()

    plan = zip_update.inspect_folder(folder)

    assert not plan.ok
    assert "no CMakeLists.txt or launcher/" in plan.reason
