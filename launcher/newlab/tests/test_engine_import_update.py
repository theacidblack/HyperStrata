"""Build page intake: a zip or folder installs a ready engine, or updates source then builds.

The page methods are exercised through a small stand-in object, so no Textual
app, cmake or engine is started.  Extraction, detection and the build call are
the real code paths; only the build and the install entry are replaced.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab.actions import ActionResult  # noqa: E402
from hyperlab.pages.engine.page import EnginePage  # noqa: E402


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


def stand_in(lab: catalog.LabPaths):
    """One object carrying the page attributes these methods touch."""
    calls = {"install": [], "build": 0, "prepare": [], "notes": []}
    page = SimpleNamespace()
    page._engine_refusal = lambda: None
    page._server_alive = lambda: False
    page._set_note = lambda text: calls["notes"].append(text)
    page._lab_paths = lambda: lab
    page.reload = lambda: None

    def install(target, confirm: bool = False):
        calls["install"].append(Path(target))
        return ActionResult(True, "installed")

    def build(confirm: bool = False, background: bool = False):
        calls["build"] += 1
        return ActionResult(True, "build started")

    def prepare(path, confirm: bool = False):
        calls["prepare"].append(Path(path))
        return ActionResult(True, "source applied")

    page.install = install
    page.build = build
    page.prepare_source_build = prepare
    page._finish_source_update = lambda written, reason: EnginePage._finish_source_update(page, written, reason)
    return page, calls


def write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as handle:
        for name, data in entries.items():
            handle.writestr(name, data)
    return path


def test_a_zip_with_a_ready_engine_installs_and_never_builds(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page, calls = stand_in(lab)
    archive = write_zip(tmp_path / "b.zip", {"build/hyper.exe": b"engine"})

    result = EnginePage.import_update(page, archive)

    assert result.ok, result.message
    assert len(calls["install"]) == 1
    assert calls["install"][0].read_bytes() == b"engine"
    assert calls["build"] == 0


def test_a_source_zip_updates_the_tree_then_builds(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page, calls = stand_in(lab)
    archive = write_zip(
        tmp_path / "s.zip",
        {"CMakeLists.txt": b"project", "src/engine.cpp": b"new"},
    )

    result = EnginePage.import_update(page, archive)

    assert result.ok, result.message
    assert (lab.dev_root / "src" / "engine.cpp").read_bytes() == b"new"
    assert calls["build"] == 1
    assert not calls["install"]


def test_build_from_a_folder_with_a_ready_engine_does_not_build(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page, calls = stand_in(lab)
    folder = tmp_path / "ready"
    (folder / "build").mkdir(parents=True)
    (folder / "build" / "hyper.exe").write_bytes(b"engine")

    result = EnginePage.build_from_folder(page, folder)

    assert result.ok, result.message
    assert len(calls["install"]) == 1
    assert calls["build"] == 0


def test_build_from_a_source_folder_builds_from_that_root(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page, calls = stand_in(lab)
    folder = tmp_path / "source"
    (folder / "src").mkdir(parents=True)
    (folder / "CMakeLists.txt").write_text("project", encoding="utf-8")

    result = EnginePage.build_from_folder(page, folder)

    assert result.ok, result.message
    assert calls["prepare"] == [folder]
    assert calls["build"] == 1


def test_update_from_a_folder_replaces_code_then_builds(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page, calls = stand_in(lab)
    folder = tmp_path / "newcode"
    (folder / "launcher").mkdir(parents=True)
    (folder / "launcher" / "app.py").write_text("new", encoding="utf-8")
    (folder / "CMakeLists.txt").write_text("project", encoding="utf-8")

    result = EnginePage.update_from_folder(page, folder)

    assert result.ok, result.message
    assert (lab.dev_root / "launcher" / "app.py").read_text(encoding="utf-8") == "new"
    assert calls["build"] == 1


def test_a_wrong_folder_is_refused_by_name(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    page, calls = stand_in(lab)
    folder = tmp_path / "photo"
    folder.mkdir()

    result = EnginePage.update_from_folder(page, folder)

    assert not result.ok
    assert "no CMakeLists.txt or launcher/" in result.message
    assert calls["build"] == 0
