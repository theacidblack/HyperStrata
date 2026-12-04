"""The desktop folder picker: one call, Windows and Linux, no window in tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab.pages.setup.page import SetupPage  # noqa: E402
from hyperlab.services import folder_picker  # noqa: E402
from test_setup_page import make_lab  # noqa: E402


def _done(stdout: str = "", code: int = 0):
    return SimpleNamespace(returncode=code, stdout=stdout, stderr="")


def test_windows_dialog_is_powershell_sta_and_hidden() -> None:
    argv = folder_picker.windows_argv(r"C:\Models")
    assert argv[0] == "powershell.exe"
    assert "-STA" in argv and "-NoProfile" in argv
    script = argv[-1]
    assert "FolderBrowserDialog" in script
    assert "System.Windows.Forms" in script
    # The starting folder is a single-quoted PowerShell literal.
    assert "'C:\\Models'" in script


def test_a_quote_in_the_start_folder_is_doubled() -> None:
    argv = folder_picker.windows_argv(r"C:\O'Brien")
    assert "'C:\\O''Brien'" in argv[-1]


def test_linux_prefers_zenity_then_yad_then_kdialog() -> None:
    def which(name: str):
        return f"/usr/bin/{name}" if name in ("zenity", "kdialog") else None

    argv = folder_picker.pick_folder  # keep the module import used
    assert argv is not None
    built = folder_picker._linux_argv_with(which, "/models")
    assert built and built[0] == "zenity"
    assert "--directory" in built
    assert any(item.startswith("--filename=/models") for item in built)

    def only_kdialog(name: str):
        return "/usr/bin/kdialog" if name == "kdialog" else None

    built = folder_picker._linux_argv_with(only_kdialog, "")
    assert built and built[0] == "kdialog"
    assert "--getexistingdirectory" in built


def test_no_linux_tool_means_no_dialog() -> None:
    assert folder_picker._linux_argv_with(lambda name: None, "") is None


def test_pick_folder_returns_the_chosen_existing_folder(tmp_path: Path) -> None:
    chosen = tmp_path / "models"
    chosen.mkdir()

    seen: list[list[str]] = []

    def run(argv):
        seen.append(list(argv))
        return _done(str(chosen) + "\n")

    def which(name: str):
        return "/usr/bin/zenity" if name == "zenity" else None

    found = folder_picker.pick_folder(
        str(tmp_path),
        which=which,
        run=run,
        platform_name="posix",
        sys_platform="linux",
    )
    assert found == str(chosen)
    assert seen and seen[0][0] == "zenity"


def test_pick_folder_cancel_and_missing_tool_return_none(tmp_path: Path) -> None:
    cancel = folder_picker.pick_folder(
        str(tmp_path),
        which=lambda name: "/usr/bin/zenity" if name == "zenity" else None,
        run=lambda argv: _done("", 1),
        platform_name="posix",
        sys_platform="linux",
    )
    assert cancel is None
    missing = folder_picker.pick_folder(
        str(tmp_path),
        which=lambda name: None,
        run=lambda argv: _done(""),
        platform_name="posix",
        sys_platform="linux",
    )
    assert missing is None


def test_pick_folder_ignores_a_path_that_does_not_exist(tmp_path: Path) -> None:
    result = folder_picker.pick_folder(
        str(tmp_path),
        which=lambda name: "/usr/bin/zenity" if name == "zenity" else None,
        run=lambda argv: _done(str(tmp_path / "gone") + "\n"),
        platform_name="posix",
        sys_platform="linux",
    )
    assert result is None


def test_default_run_never_raises_for_a_missing_tool() -> None:
    assert folder_picker.default_run(["definitely-not-a-real-dialog-xyz"]) is None


def test_the_setup_page_adds_the_folder_the_dialog_returns(tmp_path: Path) -> None:
    lab = make_lab(tmp_path)
    folder = tmp_path / "models"
    folder.mkdir()
    page = SetupPage(lab)
    page._picker = lambda start="": str(folder)
    page._worker_pick()
    from hyperlab.pages.setup import scan as scan_service

    assert str(folder) in scan_service.list_folders(lab)
