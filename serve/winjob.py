"""serve/winjob.py - tie the processes Hyper starts to the server's own lifetime.

Closing the console window, Task Manager or a crash end the server without running its cleanup, and the engine,
the vision encoder and the MCP servers kept running on their own. `contain(proc)` puts a child in a job object that
is set to kill everything in it when its last handle closes - and the only handle is this process's, which the OS
closes however the server ends. Processes the child starts later join the same job. The server itself stays out of
the job, so a browser that `--open` starts is not tied to it. Each child (and the server) is also opted out of Windows
power throttling, see `no_throttle` (#691).

Where there is no job object (POSIX, or a job that cannot be made) a child started with `child_keys()` runs in its own
session, so it and everything it starts end together, and the kernel sends it SIGTERM when the server dies; `end_group`
and `kill_group` end that session. Elsewhere the job object does the same work.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading

_PR_SET_PDEATHSIG = 1               # Linux prctl: the signal this process gets when its parent thread dies

_job = None
_lock = threading.Lock()

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                       "OtherOperationCount", "ReadTransferCount",
                                                       "WriteTransferCount", "OtherTransferCount")]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JobObjectExtendedLimitInformation = 9

    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)

    def _make_job():
        job = _k32.CreateJobObjectW(None, None)     # no security attributes: the handle is not inherited
        if not job:
            return None
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _k32.SetInformationJobObject(job, _JobObjectExtendedLimitInformation, ctypes.byref(info),
                                            ctypes.sizeof(info)):
            _k32.CloseHandle(job)
            return None
        return job

    class _PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    _k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.GetCurrentProcess.restype = wintypes.HANDLE

    def no_throttle(handle) -> bool:
        """Opt a process out of Windows power throttling (EcoQoS).  Without it Windows 11 treats a process whose console
        window is minimized as background work and, on a hybrid CPU, moves its threads to the E-cores: generation
        slowed by about 20% while the server window was minimized (#691, i9-13980HX: 36.6 -> 43.2 tok/s)."""
        for mask in (0x1 | 0x4, 0x1):               # EXECUTION_SPEED and IGNORE_TIMER_RESOLUTION, both off (Windows 11);
            info = _PowerThrottling(1, mask, 0)     # Windows 10 knows the first only: ERROR_INVALID_PARAMETER for both
            if _k32.SetProcessInformation(handle, 4, ctypes.byref(info), ctypes.sizeof(info)):   # ProcessPowerThrottling
                return True
        return False

    no_throttle(_k32.GetCurrentProcess())           # the server itself (tokenizing, streaming) too
else:
    def no_throttle(handle) -> bool:
        return False


def contain(proc) -> bool:
    """Put a started subprocess.Popen in the kill-on-close job. True if it is in; False (harmlessly) otherwise."""
    global _job
    if os.name != "nt" or proc is None:
        return False
    with _lock:
        if _job is None:
            _job = _make_job() or 0
        if not _job:
            return False
    try:
        no_throttle(int(proc._handle))
        return bool(_k32.AssignProcessToJobObject(_job, int(proc._handle)))
    except (AttributeError, OSError, ValueError):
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


def python_executable() -> str:
    """The interpreter to start a Python child with: the real one, not a Windows venv launcher."""
    return python_split(sys.executable, getattr(sys, "_base_executable", "") or "", windows=os.name == "nt")[0]


def launcher_env(env: dict[str, str]) -> dict[str, str]:
    """Add the venv marker the launcher would have set, when python_executable() is the base interpreter."""
    launcher = python_split(sys.executable, getattr(sys, "_base_executable", "") or "", windows=os.name == "nt")[1]
    if launcher:
        env["__PYVENV_LAUNCHER__"] = launcher
    return env


def child_keys(preexec=None) -> dict:
    """Popen keywords that keep a child with the server where there is no job object. On POSIX the child opens its own
    session (so it and what it starts can be ended together) and the kernel sends it SIGTERM when this process dies;
    `preexec`, when given, still runs in the child first. On Windows the job object does the lifetime work, and the
    child gets no console window: its words go to pipes and its log, so a console the OS would allocate for it is an
    empty black window on screen."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}

    def _setup():
        try:
            import ctypes
            ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
        except (OSError, AttributeError):
            pass                                        # no prctl (macOS): the session group still ends the child
        if preexec is not None:
            preexec()

    return {"start_new_session": True, "preexec_fn": _setup}


def _signal_group(proc, sig) -> bool:
    """Send `sig` to the child's process group on POSIX, to the child alone on Windows. False if it is gone.

    No poll() before the signal: poll consumes a test double's scripted answers and, on a real process, the
    signal call already reports a gone child (ESRCH) or raises OSError.  The caller waits afterwards."""
    if proc is None:
        return False
    if os.name == "nt":
        return False
    try:
        os.killpg(proc.pid, sig)                        # start_new_session makes the child its group's leader
        return True
    except OSError:
        return False


def end_group(proc) -> bool:
    """Ask a child and everything it started to stop: SIGTERM to its process group on POSIX, terminate() on Windows."""
    if proc is None:
        return False
    if os.name == "nt":
        try:
            proc.terminate()
            return True
        except OSError:
            return False
    if _signal_group(proc, signal.SIGTERM):
        return True
    try:
        proc.terminate()
        return True
    except OSError:
        return False


def kill_group(proc) -> bool:
    """End a child and everything it started at once: SIGKILL to its process group on POSIX, kill() on Windows."""
    if proc is None:
        return False
    if os.name == "nt":
        try:
            proc.kill()
            return True
        except OSError:
            return False
    if _signal_group(proc, signal.SIGKILL):
        return True
    try:
        proc.kill()
        return True
    except OSError:
        return False
