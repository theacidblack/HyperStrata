"""Per-engine UPDATES.md: parse, locate, slice, and the install notes.

Every lookup runs against a temporary tree. No engine file is executed as a
program that works: installs copy fake bytes, and the version probe's
failure is the lab's ordinary one-line answer.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.services import engines, update  # noqa: E402

UPDATES = """\
# Qwen4 engine changes

Newest first. The lab shows this file during install.
- a preamble bullet with no version is not a change

## 0.3.0
- flag added: `--new-flag`
- default changed: batch 512 to 1024
-

## 0.2.0
  - flag removed: `--old-flag`

## 0.1.0
- first release
"""

EXPECTED = [
    {
        "version": "0.3.0",
        "items": ["flag added: `--new-flag`", "default changed: batch 512 to 1024"],
    },
    {"version": "0.2.0", "items": ["flag removed: `--old-flag`"]},
    {"version": "0.1.0", "items": ["first release"]},
]


def write_updates(folder: Path, text: str = UPDATES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "UPDATES.md"
    path.write_text(text, encoding="utf-8")
    return path


def make_lab(tmp_path: Path, dev: Path) -> SimpleNamespace:
    home = tmp_path / "lab"
    (home / "backup").mkdir(parents=True)
    engine = tmp_path / "installed" / "hyper.exe"
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"old-engine")
    return SimpleNamespace(
        dev_root=dev,
        lab_home=home,
        engine_file=engine,
        engines_file=home / "engines.json",
        backup_dir=home / "backup",
    )


# --------------------------------------------------------------------------
# Parse and locate
# --------------------------------------------------------------------------
def test_parse_reads_headings_and_bullets_in_order() -> None:
    assert update.parse_updates_text(UPDATES) == EXPECTED
    assert engines.parse_updates_text(UPDATES) == EXPECTED


def test_engine_changes_reads_an_engine_folder(tmp_path: Path) -> None:
    folder = tmp_path / "qwen4"
    write_updates(folder)
    assert engines.engine_changes(folder) == EXPECTED


def test_engine_changes_finds_an_arch_under_the_dev_root(tmp_path: Path) -> None:
    dev = tmp_path / "dev"
    write_updates(dev / "src" / "hyper" / "arch" / "qwen4")
    assert engines.engine_changes("qwen4", dev_root=dev) == EXPECTED
    # The lab family name qwen36 ships in the qwen35 folder.
    write_updates(dev / "src" / "hyper" / "arch" / "qwen35")
    assert engines.engine_changes("qwen36", dev_root=dev) == EXPECTED


def test_engine_changes_finds_the_binary_folder_and_its_parent(
    tmp_path: Path,
) -> None:
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    exe = binary_dir / "hyper.exe"
    exe.write_bytes(b"engine")

    write_updates(binary_dir)
    assert engines.engine_changes(exe) == EXPECTED

    (binary_dir / "UPDATES.md").unlink()
    write_updates(tmp_path)
    assert engines.engine_changes(exe) == EXPECTED
    assert engines.engine_changes(binary_dir) == EXPECTED


def test_missing_or_unreadable_updates_is_empty_changes(tmp_path: Path) -> None:
    dev = tmp_path / "dev"
    (dev / "src" / "hyper" / "arch").mkdir(parents=True)
    assert engines.engine_changes("qwen4", dev_root=dev) == []
    assert engines.engine_changes(tmp_path / "nowhere") == []
    assert engines.engine_changes(None) == []

    folder = tmp_path / "odd"
    (folder / "UPDATES.md").mkdir(parents=True)  # a directory, not a file
    assert engines.engine_changes(folder) == []


# --------------------------------------------------------------------------
# changes_since
# --------------------------------------------------------------------------
def test_changes_since_returns_everything_above_the_seen_version(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "qwen4"
    write_updates(folder)

    assert engines.changes_since(folder, "0.2.0") == EXPECTED[:1]
    assert engines.changes_since(folder, "0.1.0") == EXPECTED[:2]
    assert engines.changes_since(folder, "0.3.0") == []
    assert engines.changes_since(folder, "") == EXPECTED
    assert engines.changes_since(folder, "not-shipped-yet") == EXPECTED


# --------------------------------------------------------------------------
# Install wiring
# --------------------------------------------------------------------------
def test_install_attaches_the_changes_to_its_message_and_note(
    tmp_path: Path,
) -> None:
    dev = tmp_path / "dev"
    write_updates(dev / "src" / "hyper" / "arch" / "qwen4")
    lab = make_lab(tmp_path, dev)
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")

    ok, message, backup = engines.install_engine(lab, source)
    assert ok, message
    assert backup is not None and backup.is_file()
    assert "changes:" in message
    assert "qwen4 0.3.0: flag added:" in message
    assert "qwen4 0.2.0: flag removed:" in message

    note = (lab.lab_home / "engine-install.txt").read_text(encoding="utf-8")
    assert "changes: qwen4 0.3.0: flag added:" in note


def test_install_without_updates_keeps_its_plain_message(tmp_path: Path) -> None:
    dev = tmp_path / "dev"
    dev.mkdir()
    lab = make_lab(tmp_path, dev)
    source = tmp_path / "download" / "hyper.exe"
    source.parent.mkdir()
    source.write_bytes(b"new-engine")

    ok, message, _backup = engines.install_engine(lab, source)
    assert ok, message
    assert "changes:" not in message


def test_store_install_carries_the_changes_on_its_result(tmp_path: Path) -> None:
    source = tmp_path / "built"
    write_updates(source)
    (source / "hyper.exe").write_bytes(b"engine")

    result = update.EngineStore(tmp_path / "lab").install(source, "0.3.0", "cu13")
    assert [dict(entry) for entry in result.changes] == EXPECTED
    assert "removed the oldest" not in result.message()
    assert "changes:" in result.message()
    assert "flag added:" in result.message()


def test_store_install_without_updates_carries_none(tmp_path: Path) -> None:
    source = tmp_path / "built"
    source.mkdir()
    (source / "hyper.exe").write_bytes(b"engine")

    result = update.EngineStore(tmp_path / "lab").install(source, "0.3.0", "cu13")
    assert result.changes == ()
    assert "changes:" not in result.message()
