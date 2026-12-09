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

from . import brand

WINDOWS = "windows"
LINUX = "linux"
MACOS = "macos"

# The package root: platform.py is dev/launcher/newlab/hyperlab/platform.py, so the folder that
# holds dev is four levels up.  The lab home and its venv sit beside dev, not inside the worktree.
_WORKSPACE_ROOT = Path(__file__).resolve().parents[4]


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


def is_macos(host: str | None = None) -> bool:
    """True for a Mac.  The lab runs there; the engine does not."""
    return _host(host) == MACOS


def host_kind(host: str | None = None) -> str:
    """The canonical host word: windows, linux or macos.

    Callers that got a host from somewhere else pass it through here, so a
    mac is never collapsed into a Linux PC.
    """
    return _host(host)


def engine_build(host: str | None = None) -> tuple[bool, str]:
    """Whether this host can build the engine, and the one sentence if not.

    The engine is CUDA only.  There is no Metal build, so a Mac can run the
    lab but cannot build or run the engine.
    """
    if _host(host) == MACOS:
        return (
            False,
            "this PC builds no engine: the engine needs CUDA, and there is no Metal build",
        )
    return True, ""


def engine_buildable(host: str | None = None) -> bool:
    return engine_build(host)[0]


def pinning_available(host: str | None = None) -> bool:
    """Whether this host lets a process choose its CPUs.

    Windows sets a thread mask, Linux sets a process mask.  macOS has no
    per-process CPU selection, so a pin there is refused, not half applied.
    """
    return _host(host) != MACOS


def pinning_reason(host: str | None = None) -> str:
    """The one sentence when pinning is unavailable, else empty."""
    if _host(host) == MACOS:
        return "pinning is not available here: macOS does not let a program choose its CPUs"
    return ""


def sleep_block_available(host: str | None = None) -> bool:
    """Whether this host can be kept awake while a request runs."""
    return _host(host) == WINDOWS


def sleep_block_reason(host: str | None = None) -> str:
    """The one sentence when keeping the PC awake is unavailable, else empty."""
    if _host(host) == WINDOWS:
        return ""
    return (
        'keeping the PC awake is not available here: it needs the Windows '
        'SetThreadExecutionState call'
    )


def venv_dir(host: str | None = None, env: dict[str, str] | None = None) -> Path:
    """The lab's Python venv, inside the package and outside the repository.

    The venv lives beside ``dev`` in the extracted folder: ``<lab home>/venv``.
    That folder is one level above the git worktree, so a package can move or
    be deleted whole and nothing important stays on the system drive.
    ``LAB_HOME`` wins, the same rule as the rest of the lab data.

    The entry scripts create exactly this folder, so the lab must use it too.
    A folder that cannot be written (a read-only package) falls back to
    :func:`venv_fallback_dir`; the entry script prints one line when it does.
    """
    values = os.environ if env is None else env
    override = str(values.get("LAB_HOME", "") or "").strip()
    home = Path(override).expanduser() if override else _WORKSPACE_ROOT / "hyper-lab"
    return home / "venv"


def venv_fallback_dir(host: str | None = None, env: dict[str, str] | None = None) -> Path:
    """The profile venv, used only when the package folder cannot be written.

    This is the old location, kept so a read-only package still starts:
    ``%LOCALAPPDATA%\\<product>\\venv`` on Windows, and
    ``${XDG_DATA_HOME:-~/.local/share}/hyperhyper/venv`` on Linux and macOS.
    """
    values = os.environ if env is None else env
    home = Path(str(values.get("HOME") or "").strip() or Path.home())
    if _host(host) == WINDOWS:
        base = str(values.get("LOCALAPPDATA", "") or "").strip()
        if base:
            return Path(base) / brand.FAMILY / "venv"
        return home / "AppData" / "Local" / brand.FAMILY / "venv"
    base = str(values.get("XDG_DATA_HOME", "") or "").strip()
    if base:
        return Path(base) / "hyperhyper" / "venv"
    return home / ".local" / "share" / "hyperhyper" / "venv"


def launcher_name(host: str | None = None) -> str:
    """The lab entry file for a host: .bat, .sh or .command."""
    kind = _host(host)
    if kind == WINDOWS:
        return "newlab.bat"
    if kind == MACOS:
        return "newlab.command"
    return "newlab.sh"


def launcher_path(root: str | Path, host: str | None = None) -> Path:
    """The entry script under a dev root; the shim copies this file."""
    return Path(root) / "launcher" / launcher_name(host)


def user_bin_dir(host: str | None = None, env: dict[str, str] | None = None) -> Path:
    """A folder a user owns for the ``hyperlab`` shim.

    Windows uses ``%LOCALAPPDATA%\\<product>\\bin``.  POSIX uses
    ``$XDG_BIN_HOME`` when set, else ``~/.local/bin``.  The lab never writes a
    system folder.
    """
    values = os.environ if env is None else env
    home = Path(str(values.get("HOME") or "").strip() or Path.home())
    if _host(host) == WINDOWS:
        base = str(values.get("LOCALAPPDATA", "") or "").strip()
        if base:
            return Path(base) / brand.FAMILY / "bin"
        return home / "AppData" / "Local" / brand.FAMILY / "bin"
    base = str(values.get("XDG_BIN_HOME", "") or "").strip()
    if base:
        return Path(base)
    return home / ".local" / "bin"


def engine_name(host: str | None = None) -> str:
    """``hyper.exe`` on Windows, ``hyper`` on every other host."""
    return "hyper.exe" if _host(host) == WINDOWS else "hyper"


def binary_suffix(host: str | None = None) -> str:
    """``.exe`` on Windows, empty on every other host."""
    return Path(engine_name(host)).suffix


def engine_path(root: str | Path, host: str | None = None) -> Path:
    """The installed engine under a dev root."""
    return Path(root) / "build" / engine_name(host)


def vision_name(host: str | None = None) -> str:
    """The picture encoder beside the engine: hyper-vision.exe or hyper-vision."""
    return "hyper-vision.exe" if _host(host) == WINDOWS else "hyper-vision"


def venv_python(venv: str | Path, host: str | None = None) -> Path:
    """The interpreter inside a venv: ``Scripts/python.exe`` or ``bin/python``."""
    folder = "Scripts/python.exe" if _host(host) == WINDOWS else "bin/python"
    return Path(venv) / folder


def display_path(path: str | Path) -> str:
    """A path for text: forward slashes on every OS."""
    return str(path).replace("\\", "/")


def process_group_kwargs(host: str | None = None, detached: bool = False) -> dict[str, object]:
    """Popen keyword arguments that give a child its own process group.

    Windows uses ``CREATE_NEW_PROCESS_GROUP`` so a Ctrl+C in the lab's console
    never reaches the child.  With ``detached`` it also sets
    ``DETACHED_PROCESS``: the child has no console to lose, so closing the lab
    or its terminal does not end it (the server outlives the lab and is adopted
    again on the next start).  POSIX uses ``start_new_session`` so the lab can
    signal the whole tree and a closed terminal does not stop a build halfway.
    """
    if _host(host) == WINDOWS:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        # No console window: the child's words go to a log file or a pipe, so
        # a console Windows would allocate for it is just an empty black
        # window on screen.  It is ignored when DETACHED_PROCESS is set.
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        if detached:
            flags |= getattr(subprocess, "DETACHED_PROCESS", 0x8)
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


def end_process(
    pid: int,
    *,
    force: bool = False,
    host: str | None = None,
    run=None,
) -> bool:
    """End one process by pid, and on Windows the tree it started.  Never raises.

    This is the pid-only twin of :func:`end_process_tree`, for a process the lab
    did not spawn (an adopted server).  Windows uses ``taskkill /T`` (and ``/F``
    when ``force``); POSIX sends SIGTERM, or SIGKILL when ``force``.
    """
    try:
        number = int(pid)
    except (TypeError, ValueError):
        return False
    if number <= 0:
        return False
    try:
        if _host(host) == WINDOWS:
            command = ["taskkill", "/PID", str(number), "/T"]
            if force:
                command.append("/F")
            caller = run or subprocess.run
            caller(command, capture_output=True, timeout=10, check=False)
            return True
        os.kill(
            number,
            getattr(signal, "SIGKILL", 9) if force else getattr(signal, "SIGTERM", 15),
        )
        return True
    except Exception:  # noqa: BLE001 - a dead process is already gone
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


def python_split(executable: str, base: str, *, windows: bool) -> tuple[str, str]:
    """(the interpreter to start, the venv launcher it replaces or "").

    On Windows a venv's ``python.exe`` is a launcher: it starts the real interpreter as a child, and
    that child does not inherit the launcher's creation flags.  A windowless parent (CREATE_NO_WINDOW)
    therefore still gets a console window for the child.  Starting the base interpreter directly skips
    the middle process; the launcher path is handed on as ``__PYVENV_LAUNCHER__`` so it still runs the
    venv's packages with the venv's prefix.
    """
    if windows and base and os.path.normcase(base) != os.path.normcase(executable):
        return base, executable
    return executable, ""


def python_executable(host: str | None = None) -> str:
    """The interpreter to start a Python child with: the real one, not a Windows venv launcher."""
    return python_split(sys.executable, getattr(sys, "_base_executable", "") or "",
                        windows=is_windows(host))[0]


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
    launcher = python_split(sys.executable, getattr(sys, "_base_executable", "") or "",
                            windows=is_windows())[1]
    if launcher:
        # The launcher would have set this itself before starting the real interpreter.
        env["__PYVENV_LAUNCHER__"] = launcher
    return env


__all__ = [
    "LINUX",
    "MACOS",
    "WINDOWS",
    "binary_suffix",
    "child_env",
    "display_path",
    "end_process",
    "end_process_tree",
    "engine_build",
    "engine_buildable",
    "engine_name",
    "engine_path",
    "host_kind",
    "host_os",
    "is_macos",
    "is_windows",
    "launcher_name",
    "launcher_path",
    "open_folder",
    "python_executable",
    "python_split",
    "pinning_available",
    "pinning_reason",
    "process_group_kwargs",
    "sleep_block_available",
    "sleep_block_reason",
    "user_bin_dir",
    "venv_dir",
    "venv_fallback_dir",
    "venv_python",
    "vision_name",
]
