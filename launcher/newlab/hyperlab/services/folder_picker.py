"""The desktop's own folder picker, one call for Windows and Linux.

The lab started with an in-terminal browser.  It works, but a user who knows
where the models are wants the system dialog: Explorer on Windows, the desktop
file chooser on Linux.  This module wraps the small command that opens that
dialog and returns the chosen folder, or ``None`` when the user cancels.

Nothing here raises.  A missing tool, a cancelled dialog and a broken desktop
all return ``None`` with one sentence from :func:`describe`, so the caller can
fall back to the in-terminal browser without a traceback.

The command builders are pure so the tests can assert them without opening a
window.  ``which`` and ``run`` are injectable for the same reason.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Callable, Sequence

WhichFn = Callable[[str], str | None]
RunFn = Callable[[Sequence[str]], "subprocess.CompletedProcess[str] | None"]

TITLE = "Choose the folder that holds your models"
# The PowerShell type namespace for the small Win32 helper.  It is a neutral
# name, not the product name: the brand module is the only place a product
# name may appear.
PS_NAMESPACE = "LabConsole"


def default_which(name: str) -> str | None:
    return shutil.which(name)


def default_run(argv: Sequence[str]):
    """Run one dialog command; a missing or hung tool is a cancelled dialog."""
    try:
        return subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _ps_quote(text: str) -> str:
    """A PowerShell single-quoted string; a quote inside is doubled."""
    return "'" + str(text).replace("'", "''") + "'"


def windows_argv(initial: str = "") -> list[str]:
    """PowerShell with the .NET folder dialog, owned by the lab's console.

    The dialog used to have no owner, so on a maximised console it opened
    behind it and the lab looked frozen while the invisible window held the
    keyboard.  The console window is the owner now and is brought to the
    front, so the dialog is always the window on top and Esc closes it.
    """
    shell = "powershell.exe"
    script = (
        "Add-Type -AssemblyName System.Windows.Forms | Out-Null; "
        f"Add-Type -Namespace {PS_NAMESPACE} -Name Native -MemberDefinition "
        "'[DllImport(\"kernel32.dll\")] public static extern IntPtr "
        "GetConsoleWindow(); [DllImport(\"user32.dll\")] public static extern "
        "bool SetForegroundWindow(IntPtr h);' | Out-Null; "
        "$owner = New-Object System.Windows.Forms.NativeWindow; "
        "$top = $false; "
        f"$hwnd = [{PS_NAMESPACE}.Native]::GetConsoleWindow(); "
        "if ($hwnd -ne [IntPtr]::Zero) { "
        "try { $owner.AssignHandle($hwnd); $top = $true; "
        f"[{PS_NAMESPACE}.Native]::SetForegroundWindow($hwnd) | Out-Null }} "
        "catch { $top = $false } }; "
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$d.Description = {_ps_quote(TITLE)}; "
        "$d.ShowNewFolderButton = $true; "
    )
    if initial:
        script += f"$d.SelectedPath = {_ps_quote(initial)}; "
    script += (
        "$answer = if ($top) { $d.ShowDialog($owner) } else { $d.ShowDialog() }; "
        "if ($answer -eq [System.Windows.Forms.DialogResult]::OK) "
        "{ Write-Output $d.SelectedPath }"
    )
    return [
        shell,
        "-NoProfile",
        "-STA",
        "-WindowStyle",
        "Hidden",
        "-Command",
        script,
    ]


def linux_argv(initial: str = "") -> list[str] | None:
    """The first desktop chooser this machine has, as argv; None when none."""
    for name in ("zenity", "yad"):
        if default_which(name):
            argv = [name, "--file-selection", "--directory", f"--title={TITLE}"]
            if initial:
                argv.append(f"--filename={initial.rstrip(os.sep)}" + os.sep)
            return argv
    if default_which("kdialog"):
        argv = ["kdialog", "--getexistingdirectory", initial or str(_home())]
        argv += ["--title", TITLE]
        return argv
    return None


def macos_argv(initial: str = "") -> list[str]:
    prompt = TITLE.replace('"', '\\"')
    where = ""
    if initial:
        where = f' default location POSIX file "{initial}"'
    script = f'POSIX path of (choose folder with prompt "{prompt}"{where})'
    return ["osascript", "-e", script]


def _home() -> str:
    try:
        return str(os.path.expanduser("~"))
    except Exception:  # noqa: BLE001 - no home is still a valid start
        return ""


def _first_path(text: str) -> str | None:
    """The first non-empty line that names an existing folder."""
    for line in str(text or "").splitlines():
        path = line.strip()
        if not path:
            continue
        # kdialog and zenity print one path; osascript may print a trailing slash.
        candidate = os.path.expanduser(path.rstrip("\r\n"))
        if os.path.isdir(candidate):
            return os.path.normpath(candidate)
        if os.path.isdir(path):
            return os.path.normpath(path)
    return None


def describe() -> str:
    """One sentence: is a system dialog available here?"""
    if sys.platform.startswith("win"):
        return "the Windows folder dialog"
    if sys.platform == "darwin":
        return "the macOS folder dialog"
    if linux_argv():
        for name in ("zenity", "yad", "kdialog"):
            if default_which(name):
                return f"the desktop folder dialog ({name})"
    return ""


def available() -> bool:
    return bool(describe())


def pick_folder(
    initial: str = "",
    *,
    which: WhichFn | None = None,
    run: RunFn | None = None,
    platform_name: str | None = None,
    sys_platform: str | None = None,
) -> str | None:
    """Open the desktop folder picker and return the chosen folder, or None.

    ``platform_name`` is ``os.name`` and ``sys_platform`` is ``sys.platform``;
    the tests pass both so one machine can exercise every branch.
    """
    which = which or default_which
    run = run or default_run
    platform_name = platform_name if platform_name is not None else os.name
    sys_platform = sys_platform if sys_platform is not None else sys.platform
    start = str(initial or "")

    if platform_name == "nt":
        argv = windows_argv(start)
    elif sys_platform == "darwin":
        argv = macos_argv(start)
    else:
        # linux_argv reads the real PATH; the injected which is used here so a
        # test can name the tool.  Rebuild against it.
        argv = _linux_argv_with(which, start)
    if argv is None:
        return None

    result = run(argv)
    if result is None:
        return None
    code = getattr(result, "returncode", 1)
    if code not in (0, None):
        return None
    return _first_path(getattr(result, "stdout", "") or "")


def _linux_argv_with(which: WhichFn, initial: str) -> list[str] | None:
    for name in ("zenity", "yad"):
        if which(name):
            argv = [name, "--file-selection", "--directory", f"--title={TITLE}"]
            if initial:
                argv.append(f"--filename={initial.rstrip(os.sep)}" + os.sep)
            return argv
    if which("kdialog"):
        argv = ["kdialog", "--getexistingdirectory", initial or _home()]
        argv += ["--title", TITLE]
        return argv
    return None


__all__ = [
    "TITLE",
    "available",
    "describe",
    "linux_argv",
    "macos_argv",
    "pick_folder",
    "windows_argv",
]
