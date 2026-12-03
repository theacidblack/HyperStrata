"""Page-local paths and host choices go through the platform seam.

A page must not paint a Windows separator or read ``os.name`` itself.  These
tests are page-local: they import a page module, never mount the app and never
touch a drive, a file manager or a process.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import catalog  # noqa: E402
from hyperlab import platform  # noqa: E402
from hyperlab.pages.launchers.panels.live import panel as live_panel  # noqa: E402
from hyperlab.pages.server.line_view import clip  # noqa: E402
from hyperlab.pages.settings import page as settings_page  # noqa: E402
from hyperlab.pages.settings.panels.lab import ops as lab_ops  # noqa: E402
from hyperlab.pages.setup import scan  # noqa: E402


def test_the_profile_path_is_shown_with_neutral_separators() -> None:
    """The live panel must not turn a POSIX-looking path into a Windows one."""
    shown = live_panel.profile_rel_text({"id": "Qwen Test: v2"})
    assert shown == "packs/Qwen_Test_v2/expert-profile.txt"
    assert "\\" not in shown


def test_browse_roots_asks_the_seam_which_host_this_is(monkeypatch) -> None:
    """A POSIX host starts at home and /, even when the code runs on Windows."""
    monkeypatch.setattr(scan.platform, "is_windows", lambda: False)
    roots = scan.browse_roots()
    assert ("/", "/") in roots
    assert not any(label.endswith(":") for label, _path in roots)


def test_browse_roots_lists_drives_only_when_the_seam_says_windows(
    monkeypatch,
) -> None:
    monkeypatch.setattr(scan.platform, "is_windows", lambda: True)
    drive = str(scan.Path("C:/"))
    monkeypatch.setattr(scan.Path, "is_dir", lambda self: str(self) == drive)
    roots = scan.browse_roots()
    assert roots == [("C:", drive)]


def test_the_settings_launcher_follows_the_seam_not_the_host(monkeypatch) -> None:
    """A POSIX host gets newlab.sh, a Mac gets newlab.command, even on Windows."""
    page = object.__new__(settings_page.SettingsPage)
    page.store = SimpleNamespace(paths=lambda: SimpleNamespace(dev_root="D:/dev"))
    monkeypatch.setattr(settings_page.platform, "host_os", lambda: platform.LINUX)
    assert Path(page._default_launcher()).name == "newlab.sh"
    assert Path(page._default_launcher()).parent.name == "launcher"
    monkeypatch.setattr(settings_page.platform, "host_os", lambda: platform.WINDOWS)
    assert Path(page._default_launcher()).name == "newlab.bat"
    monkeypatch.setattr(settings_page.platform, "host_os", lambda: platform.MACOS)
    assert Path(page._default_launcher()).name == "newlab.command"


def test_the_shim_name_follows_the_seam_not_the_host(monkeypatch) -> None:
    monkeypatch.setattr(lab_ops.platform, "is_windows", lambda: False)
    assert lab_ops.shim_name() == "hyperlab"
    monkeypatch.setattr(lab_ops.platform, "is_windows", lambda: True)
    assert lab_ops.shim_name() == "hyperlab.bat"


def test_the_shim_bin_dir_follows_the_seam_not_the_host(monkeypatch) -> None:
    monkeypatch.setattr(lab_ops.platform, "host_os", lambda: platform.LINUX)
    monkeypatch.delenv("XDG_BIN_HOME", raising=False)
    assert lab_ops.default_bin_dir() == Path.home() / ".local" / "bin"
    monkeypatch.setenv("XDG_BIN_HOME", "/opt/tools/bin")
    assert lab_ops.default_bin_dir() == Path("/opt/tools/bin")


def test_the_page_truncation_helpers_do_not_cut_on_a_separator() -> None:
    """A POSIX path is shortened by width, not at a backslash."""
    path = "/home/user/models/qwen3.6-35b-a3b-q4_k_m.gguf"
    cut = clip(path, 24)
    assert len(cut) == 24
    assert cut.startswith("/home/user/")
    assert cut.endswith("\u2026")
    middle = catalog.shorten_middle(path, 24)
    assert middle == path[:11] + "\u2026" + path[-12:]
    assert len(middle) == 24
