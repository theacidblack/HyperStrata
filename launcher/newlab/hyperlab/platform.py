"""One answer for every OS-dependent name and path the lab shows.

The lab runs on Windows, Linux and macOS.  Everything that differs by host is
answered here, so a page or a service never carries a second copy: the engine
file name, its suffix, the installed path, the venv interpreter, the path
separator used in text, the process group a child starts in, how a whole
process tree is ended, and the tool that opens a folder.

A host is a string: ``windows``, ``linux`` or ``macos``.  Callers that already
know the host pass it in; a caller that has no host reads this machine.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

WINDOWS = "windows"
LINUX = "linux"
MACOS = "macos"


def _host(host: str | None) -> str:
    if host is None:
        return host_os()
    value = str(host).strip().lower()
    if value in ("win", "windows", "nt"):
        return WINDOWS
    if value in ("mac", "macos", "darwin", "osx"):
        return MACOS
    return LINUX


def host_os() -> str:
    """This machine: windows, macos or linux."""
    if os.name == "nt":
        return WINDOWS
    if sys.platform == "darwin":
        return MACOS
    return LINUX


def is_windows(host: str | None = None) -> bool:
    return _host(host) == WINDOWS


def engine_name(host: str | None = None) -> str:
    """``hyper.exe`` on Windows, ``hyper`` on every other host."""
    return "hyper.exe" if _host(host) == WINDOWS else "hyper"


def binary_suffix(host: str | None = None) -> str:
    """``.exe`` on Windows, empty on every other host."""
    return Path(engine_name(host)).suffix


def engine_path(root: str | Path, host: str | None = None) -> Path:
    """The installed engine under a dev root."""
    return Path(root) / "build" / engine_name(host)


def venv_python(venv: str | Path, host: str | None = None) -> Path:
    """The interpreter inside a venv: ``Scripts/python.exe`` or ``bin/python``."""
    folder = "Scripts/python.exe" if _host(host) == WINDOWS else "bin/python"
    return Path(venv) / folder


def display_path(path: str | Path) -> str:
    """A path for text: forward slashes on every OS."""
    return str(path).replace("\\", "/")


def process_group_kwargs(host: str | None = None) -> dict[str, object]:
    """Popen keyword arguments that give a child its own process group.

    Windows uses ``CREATE_NEW_PROCESS_GROUP`` so a Ctrl+C in the lab's console
    never reaches the child.  POSIX uses ``start_new_session`` so the lab can
    signal the whole tree and a closed terminal does not stop a build halfway.
    """
    if _host(host) == WINDOWS:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return {"creationflags": flags} if flags else {}
    return {"start_new_session": True}


def end_process_tree(
    popen,
    *,
    force: bool = False,
    host: str | None = None,
    run=None,
    killpg=None,
    getpgid=None,
) -> bool:
    """End one child and the children it started.  Never raises.

    Windows uses ``taskkill /T`` (and ``/F`` when ``force``), as the legacy lab
    did.  POSIX signals the child's own process group: SIGTERM, or SIGKILL when
    ``force``.  A child started before this seam has no group of its own; then
    the direct child is asked.  A dead child is already gone, so success means
    the calls were made, not that a process was found.
    """
    try:
        pid = int(getattr(popen, "pid", 0) or 0)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        if _host(host) == WINDOWS:
            command = ["taskkill", "/PID", str(pid), "/T"]
            if force:
                command.append("/F")
            caller = run or subprocess.run
            caller(command, capture_output=True, timeout=10, check=False)
            return True
        signaller = killpg or os.killpg
        group_of = getpgid or os.getpgid
        number = (
            getattr(signal, "SIGKILL", 9)
            if force
            else getattr(signal, "SIGTERM", 15)
        )
        try:
            signaller(group_of(pid), number)
            return True
        except OSError:
            # No group (started outside this seam): ask the child alone.
            if force:
                popen.kill()
            else:
                popen.terminate()
            return True
    except Exception:  # noqa: BLE001 - a dead child is already gone
        return False


def open_folder(
    folder: str | Path,
    host: str | None = None,
    *,
    starter=None,
    runner=None,
) -> bool:
    """Open one folder in the OS file manager.  A missing opener answers False.

    Windows uses ``os.startfile``, macOS ``open``, every other host
    ``xdg-open``.  ``starter`` and ``runner`` are injected by a test, so no
    test starts a file manager.
    """
    target = str(folder)
    try:
        if _host(host) == WINDOWS:
            start = starter or getattr(os, "startfile", None)
            if start is None:
                return False
            start(target)
            return True
        opener = "open" if _host(host) == MACOS else "xdg-open"
        launch = runner or subprocess.Popen
        launch([opener, target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:  # noqa: BLE001 - the folder manager is not fatal
        return False


def child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for a Python child: UTF-8 and unbuffered on every OS.

    The legacy lab forced the console to UTF-8 and started Python with ``-u``.
    A redirection into the lab's log would otherwise use the Windows ANSI code
    page and a block buffer, so the Server page could show a mojibake line
    minutes late.  Linux already defaults to UTF-8; the same values there cost
    nothing and keep both hosts on one rule.
    """
    env = dict(os.environ if base is None else base)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


__all__ = [
    "LINUX",
    "MACOS",
    "WINDOWS",
    "binary_suffix",
    "child_env",
    "display_path",
    "end_process_tree",
    "engine_name",
    "engine_path",
    "host_os",
    "is_windows",
    "open_folder",
    "process_group_kwargs",
    "venv_python",
]
