"""One venv rule, in three places: the package, the entry scripts and the lab.

The venv must live inside the extracted folder, at ``<lab home>/venv`` beside
``dev``.  It is also outside the git worktree, so a package can be copied,
moved or deleted whole, and nothing important stays on the system drive.

These tests fail if any of the three answers drifts back to the profile folder
as the default, or if ``LAB_HOME`` stops winning.
"""

from __future__ import annotations

import sys
from pathlib import Path

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog, platform  # noqa: E402
from hyperlab.services import venv_task  # noqa: E402

LAUNCHER_DIR = NEWLAB_DIR.parent
WORKSPACE_ROOT = NEWLAB_DIR.parents[2]


def _launcher_text(name: str) -> str:
    return (LAUNCHER_DIR / name).read_text(encoding="utf-8")


def test_the_default_venv_is_inside_the_package() -> None:
    """<workspace>/hyper-lab/venv; the folder beside dev, never a profile path."""
    expected = WORKSPACE_ROOT / "hyper-lab" / "venv"
    assert platform.venv_dir(platform.WINDOWS, {}) == expected
    assert platform.venv_dir(platform.LINUX, {}) == expected
    assert platform.venv_dir(platform.MACOS, {}) == expected


def test_lab_home_moves_the_venv_too() -> None:
    """One override moves the data folder and the venv together."""
    moved = WORKSPACE_ROOT / "somewhere else"
    assert platform.venv_dir(platform.WINDOWS, {"LAB_HOME": str(moved)}) == moved / "venv"


def test_both_entry_scripts_name_the_package_folder() -> None:
    bat = _launcher_text("newlab.bat")
    sh = _launcher_text("newlab.sh")
    for text in (bat, sh):
        assert "hyper-lab" in text
        assert "LAB_HOME" in text
        # The profile folder survives only as the read-only fallback.
        assert "read-only" in text.lower()


def test_the_lab_service_and_the_seam_agree(monkeypatch) -> None:
    """venv_task and the seam must create and repair the same folder."""
    monkeypatch.delenv("LAB_HOME", raising=False)
    paths = venv_task.venv_paths(windows=True)
    assert paths.venv_dir == platform.venv_dir(platform.WINDOWS)
    assert paths.python == platform.venv_python(paths.venv_dir, platform.WINDOWS)

    monkeypatch.setenv("LAB_HOME", str(WORKSPACE_ROOT / "portable-home"))
    moved = venv_task.venv_paths(windows=True)
    assert moved.venv_dir == WORKSPACE_ROOT / "portable-home" / "venv"


def test_the_data_layer_keeps_the_venv_beside_its_home(monkeypatch) -> None:
    monkeypatch.delenv("LAB_HOME", raising=False)
    home = catalog.default_lab_home()
    assert home == WORKSPACE_ROOT / "hyper-lab"
    assert platform.venv_dir(platform.WINDOWS) == home / "venv"


def test_the_fallback_is_the_old_profile_folder() -> None:
    """Only a read-only package uses this, and the entry script says so."""
    assert platform.venv_fallback_dir(
        platform.WINDOWS, {"LOCALAPPDATA": r"C:\Users\me\AppData\Local"}
    ) == Path(r"C:\Users\me\AppData\Local") / "HyperStrata" / "venv"
    assert platform.venv_fallback_dir(
        platform.LINUX, {"XDG_DATA_HOME": "/data"}
    ) == Path("/data/hyperstrata/venv")
