"""The update service: version identity, compare, and the kept-engines store."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import update  # noqa: E402
from hyperlab.services.update import (  # noqa: E402
    EngineStore,
    EngineVersion,
    UpdateError,
    read_source_version,
    release_is_newer,
)


def make_build(tmp_path: Path, name: str) -> Path:
    """A stand-in for one built engine folder: a binary and its data file."""
    folder = tmp_path / name
    folder.mkdir(parents=True)
    (folder / "hyper.exe").write_bytes(b"engine-" + name.encode())
    (folder / "hyper-defaults.txt").write_text(name, encoding="utf-8")
    return folder


def plant_entry(store: EngineStore, build: Path, version: str, lane: str) -> None:
    """Write one entry straight into the store, marker and all."""
    target = store.engines_dir / f"{version}-{lane}"
    store.engines_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(build, target)
    (target / update.MARKER_NAME).write_text(
        json.dumps({"schema": update.SCHEMA, "version": version, "lane": lane}),
        encoding="utf-8",
    )


def test_version_parses_compares_and_round_trips() -> None:
    low = EngineVersion.parse("0.9.0")
    high = EngineVersion.parse("0.10.0")
    assert high > low
    assert EngineVersion.parse("0.2.0") == EngineVersion.parse("0.2.0")
    assert str(EngineVersion.parse("0.2.0")) == "0.2.0"
    assert EngineVersion.parse("1.2.3").parts == (1, 2, 3)
    assert hash(EngineVersion.parse("0.2.0")) == hash(EngineVersion.parse("0.2.0"))
    table = {EngineVersion.parse("0.2.0"): "first"}
    assert table[EngineVersion.parse("0.2.0")] == "first"


@pytest.mark.parametrize(
    "text", ["", "0.2", "0.2.0.1", "x.y.z", "1..2", " 0.2.0 rc1"]
)
def test_version_rejects_a_malformed_string(text: str) -> None:
    with pytest.raises(UpdateError):
        EngineVersion.parse(text)


def test_release_is_newer_only_for_a_higher_version() -> None:
    assert release_is_newer("0.9.0", "0.10.0") is True
    assert release_is_newer("0.2.0", "0.2.0") is False
    assert release_is_newer("0.3.0", "0.2.9") is False
    with pytest.raises(UpdateError):
        release_is_newer("0.2.0", "newest")


def test_read_source_version_from_a_real_tree(tmp_path: Path) -> None:
    tree = tmp_path / "dev"
    tree.mkdir()
    (tree / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(hyper VERSION 0.2.0 LANGUAGES CXX)\n",
        encoding="utf-8",
    )
    assert read_source_version(tree) == EngineVersion.parse("0.2.0")
    assert read_source_version(tree / "CMakeLists.txt") == EngineVersion.parse(
        "0.2.0"
    )


def test_read_source_version_raises_a_named_error(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(UpdateError, match="CMakeLists"):
        read_source_version(empty)

    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "CMakeLists.txt").write_text(
        "project(hyper VERSION not-a-version LANGUAGES CXX)\n", encoding="utf-8"
    )
    with pytest.raises(UpdateError, match="malformed"):
        read_source_version(malformed)

    missing = tmp_path / "nowhere"
    with pytest.raises(UpdateError):
        read_source_version(missing)


def test_install_keeps_three_and_reports_the_removed(tmp_path: Path) -> None:
    store = EngineStore(tmp_path / "root")
    for index, version in enumerate(("0.1.0", "0.2.0", "0.3.0")):
        store.install(make_build(tmp_path, f"b{index}"), version, "cu13")
    assert len(store.entries()) == 3
    assert (store.engines_dir / "0.1.0-cu13").is_dir()

    result = store.install(make_build(tmp_path, "b3"), "0.4.0", "cu13")
    assert str(result.entry.version) == "0.4.0"
    assert len(result.removed) == 1
    assert str(result.removed[0].version) == "0.1.0"
    assert "removed the oldest" in result.message()

    entries = store.entries()
    assert [str(entry.version) for entry in entries] == [
        "0.4.0",
        "0.3.0",
        "0.2.0",
    ]
    assert entries[0].current is True
    assert store.current() is not None
    assert str(store.current().version) == "0.4.0"


def test_use_moves_the_pointer(tmp_path: Path) -> None:
    store = EngineStore(tmp_path / "root")
    store.install(make_build(tmp_path, "one"), "0.1.0", "cu13")
    store.install(make_build(tmp_path, "two"), "0.2.0", "cu13")
    assert str(store.current().version) == "0.2.0"

    chosen = store.use("0.1.0-cu13")
    assert chosen.current is True
    assert str(store.current().version) == "0.1.0"
    assert store.use(store.current().id).id == "0.1.0-cu13"

    with pytest.raises(UpdateError):
        store.use("9.9.9-cu13")


def test_the_current_engine_is_never_removed(tmp_path: Path) -> None:
    store = EngineStore(tmp_path / "root")
    for index, version in enumerate(("0.1.0", "0.2.0", "0.3.0", "0.4.0")):
        plant_entry(store, make_build(tmp_path, f"p{index}"), version, "cu13")
    store.use("0.1.0-cu13")

    removed = store.prune()
    assert [str(entry.version) for entry in removed] == ["0.2.0"]
    assert (store.engines_dir / "0.1.0-cu13").is_dir()
    assert str(store.current().version) == "0.1.0"
    assert len(store.entries()) == 3


def test_a_directory_without_the_marker_is_never_deleted(tmp_path: Path) -> None:
    store = EngineStore(tmp_path / "root")
    foreign = store.engines_dir / "not-ours"
    foreign.mkdir(parents=True)
    (foreign / "keep.txt").write_text("owner file", encoding="utf-8")

    for index, version in enumerate(("0.1.0", "0.2.0", "0.3.0", "0.4.0")):
        store.install(make_build(tmp_path, f"m{index}"), version, "cu13")

    assert foreign.is_dir()
    assert (foreign / "keep.txt").is_file()
    assert all(entry.path != foreign for entry in store.entries())
    assert len(store.entries()) == 3


def test_install_refuses_to_replace_a_foreign_folder(tmp_path: Path) -> None:
    store = EngineStore(tmp_path / "root")
    foreign = store.engines_dir / "0.2.0-cu13"
    foreign.mkdir(parents=True)
    (foreign / "keep.txt").write_text("owner file", encoding="utf-8")

    with pytest.raises(UpdateError, match="not made by this store"):
        store.install(make_build(tmp_path, "x"), "0.2.0", "cu13")
    assert (foreign / "keep.txt").is_file()


def test_the_module_imports_no_network_library() -> None:
    source = Path(update.__file__).read_text(encoding="utf-8")
    forbidden = re.compile(
        r"(?im)^\s*(?:import|from)\s+(urllib|requests|http|socket)\b"
    )
    assert forbidden.search(source) is None
