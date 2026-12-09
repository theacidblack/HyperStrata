"""Local update intake: zip and folder resolution, safety, plan labels."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services.update_source import (  # noqa: E402
    SourceError,
    extract,
    inspect,
    plan_update,
    read_source_version,
)

REAL_CMAKE = """\
cmake_minimum_required(VERSION 3.24)
project(hyper VERSION 0.2.1 LANGUAGES CXX)
add_compile_definitions(HYPER_VERSION="${PROJECT_VERSION}")
"""


def make_project(folder: Path, version: str = "0.2.1") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "CMakeLists.txt").write_text(
        f"project(hyper VERSION {version} LANGUAGES CXX)\n", encoding="utf-8"
    )
    source = folder / "src"
    source.mkdir(exist_ok=True)
    (source / "hyper.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
    return folder


def write_zip(path: Path, entries: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in entries.items():
            archive.writestr(name, text)
    return path


def test_zip_with_a_top_level_folder_resolves_to_it(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "source.zip",
        {
            "HyperStrata/CMakeLists.txt": REAL_CMAKE,
            "HyperStrata/src/hyper.cpp": "int main() { return 0; }\n",
        },
    )
    info = inspect(archive)
    assert info.kind == "zip"
    assert info.usable
    assert info.version == "0.2.1"
    assert info.root == "HyperStrata"
    assert info.files == 2

    root = extract(archive, tmp_path / "out")
    assert root == tmp_path / "out" / "HyperStrata"
    assert (root / "CMakeLists.txt").is_file()


def test_zip_with_bare_files_resolves_to_the_target_root(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "source.zip",
        {
            "CMakeLists.txt": REAL_CMAKE,
            "src/hyper.cpp": "int main() { return 0; }\n",
        },
    )
    info = inspect(archive)
    assert info.kind == "zip"
    assert info.root == ""
    assert info.version == "0.2.1"

    target = tmp_path / "out"
    root = extract(archive, target)
    assert root == target
    assert (root / "CMakeLists.txt").is_file()


def test_directory_that_is_the_project(tmp_path: Path) -> None:
    source = make_project(tmp_path / "hyper")
    info = inspect(source)
    assert info.kind == "directory"
    assert info.root == ""
    assert info.version == "0.2.1"

    target = tmp_path / "out"
    root = extract(source, target)
    assert root == target
    assert read_source_version(root) == "0.2.1"


def test_directory_with_exactly_one_project_folder(tmp_path: Path) -> None:
    outer = tmp_path / "download"
    make_project(outer / "HyperStrata")
    (outer / "readme.txt").write_text("notes\n", encoding="utf-8")

    info = inspect(outer)
    assert info.kind == "directory"
    assert info.root == "HyperStrata"
    assert info.version == "0.2.1"

    target = tmp_path / "out"
    root = extract(outer, target)
    assert root == target / "HyperStrata"
    assert (root / "CMakeLists.txt").is_file()


def test_version_read_from_a_real_cmake_file(tmp_path: Path) -> None:
    source = tmp_path / "tree"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(REAL_CMAKE, encoding="utf-8")

    assert read_source_version(source) == "0.2.1"
    assert inspect(source).version == "0.2.1"


@pytest.mark.parametrize("bad_name", ["../evil.txt", "/absolute.txt", "C:/evil.txt"])
def test_traversal_and_absolute_members_are_refused(
    tmp_path: Path, bad_name: str
) -> None:
    archive = write_zip(
        tmp_path / "evil.zip",
        {"CMakeLists.txt": REAL_CMAKE, bad_name: "escaped\n"},
    )
    target = tmp_path / "out"
    with pytest.raises(SourceError):
        extract(archive, target)
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "absolute.txt").exists()
    assert not target.exists()


def test_a_zip_that_is_not_the_source_is_refused(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "photos.zip",
        {"photos/a.txt": "not a source tree\n"},
    )
    info = inspect(archive)
    assert info.usable is False
    assert "CMakeLists.txt" in info.reason

    with pytest.raises(SourceError) as caught:
        extract(archive, tmp_path / "out")
    assert "CMakeLists.txt" in str(caught.value)
    assert not (tmp_path / "out").exists()


def test_plan_labels_newer_equal_and_older(tmp_path: Path) -> None:
    newer = make_project(tmp_path / "newer", "0.3.0")
    equal = make_project(tmp_path / "equal", "0.2.0")
    older = make_project(tmp_path / "older", "0.1.9")

    plan = plan_update("0.2.0", newer)
    assert plan.relation == "newer"
    assert plan.version == "0.3.0"
    assert plan.current_version == "0.2.0"
    assert plan.root == newer
    assert plan.bytes > 0
    assert "0.3.0" in plan.label and "newer" in plan.label

    assert plan_update("0.2.0", equal).relation == "equal"
    assert "equal" in plan_update("0.2.0", equal).label

    plan = plan_update("0.2.0", older)
    assert plan.relation == "older"
    assert "older" in plan.label


def test_a_non_empty_target_is_refused(tmp_path: Path) -> None:
    source = make_project(tmp_path / "hyper")
    target = tmp_path / "out"
    target.mkdir()
    kept = target / "keep.txt"
    kept.write_text("mine\n", encoding="utf-8")

    with pytest.raises(SourceError) as caught:
        extract(source, target)
    assert "not empty" in str(caught.value)
    assert kept.read_text(encoding="utf-8") == "mine\n"
