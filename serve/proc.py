"""serve/proc.py - process and CPU helpers: start a program, read the CPU topology, pin, and the env timeouts."""
from __future__ import annotations

import ctypes
import errno
import os
import subprocess
import sys
from pathlib import Path

# The OS seam for this file: one answer for "is this Windows" and one for
# "can a process choose its CPUs here", so no caller repeats the test.
def is_windows() -> bool:
    """True on Windows, from the one name this file reads."""
    return os.name == "nt"


def pinning_available() -> bool:
    """True when this OS lets a process choose its CPUs (Windows, Linux).

    macOS has no per-process CPU selection, so a pin there is refused up front
    instead of raising from deep inside psutil.
    """
    return is_windows() or hasattr(os, "sched_setaffinity")


def pinning_note() -> str:
    """The one plain sentence when pinning is unavailable, else empty."""
    if pinning_available():
        return ""
    return "pinning is not available here: this OS does not let a program choose its CPUs"


_PIN_NOTE_SHOWN = False


def popen(what: str, args: list, **kw):
    """#735: subprocess.Popen, but Windows' refusal to start a program (WinError 4551, or 1260 when a policy blocks it:
    Smart App Control on a clean Windows 11 blocks an exe that is not signed) is said in words instead of a bare
    OSError.  On POSIX the two common refusals are said the same way."""
    try:
        return subprocess.Popen(args, **kw)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, does "
                          "not let a program that is not signed run. Turn Smart App Control off (Windows Security > App "
                          "& browser control > Smart App Control settings), or - for the image encoder only - run setup "
                          "with --vision no (see docs/INSTALL.md, If something goes wrong)") from e
        if not is_windows() and e.errno == errno.EACCES:
            raise OSError(f"cannot run {what} ({args[0]}): not executable: chmod +x") from e
        if not is_windows() and e.errno == errno.ENOEXEC:
            raise OSError(f"cannot run {what} ({args[0]}): wrong binary format for this system") from e
        raise
_engine_pid = 0                   # the model's process, so the encoder reads the set it really holds now
def note_engine(pid: int) -> None:
    """Remember the engine's process id (0 when it ended), so `engine_busy_cpus` reads the set it really holds."""
    global _engine_pid
    try:
        _engine_pid = int(pid or 0)
    except (TypeError, ValueError):
        _engine_pid = 0
def cpu_list_text(cpus: list[int]) -> str:
    """CPU numbers as Windows shows them: [10, 12, 14] is "10,12,14"."""
    return ",".join(str(c) for c in cpus)
def physical_core_cpus() -> list[list[int]]:
    """The logical processors of each physical core, one list a core, in CPU order, from Windows itself
    (GetLogicalProcessorInformationEx, RelationProcessorCore).  On POSIX, from psutil's counts: Linux numbers a core's
    siblings apart by the core count (CPU 0 and CPU 8 on a 8-core, 16-thread PC), so they are paired that way.  Empty
    when the OS will not say, and then nothing is pinned."""
    if not hasattr(ctypes, "WinDLL"):                  # Linux and macOS: psutil, when it is installed
        try:
            import psutil
            logical = psutil.cpu_count(logical=True) or 0
            physical = psutil.cpu_count(logical=False) or 0
        except (ImportError, OSError, ValueError):
            return []
        if logical <= 0 or physical <= 0:
            return []
        per = max(1, logical // physical)
        return [[i + k * physical for k in range(per) if i + k * physical < logical] for i in range(physical)]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetLogicalProcessorInformationEx.argtypes = [ctypes.c_uint32, ctypes.c_void_p,
                                                         ctypes.POINTER(ctypes.c_uint32)]
        k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(1 << 16)
        size = ctypes.c_uint32(len(buf))
        if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):   # 0: RelationProcessorCore
            return []
        raw, off, cores = buf.raw[:size.value], 0, []
        while off + 32 <= len(raw):
            relationship = int.from_bytes(raw[off:off + 4], "little")
            length = int.from_bytes(raw[off + 4:off + 8], "little")
            if length <= 0 or off + length > len(raw):
                break
            if relationship == 0:                      # a physical core
                groups = int.from_bytes(raw[off + 30:off + 32], "little")
                for g in range(groups):
                    mask = int.from_bytes(raw[off + 32 + g * 16:off + 40 + g * 16], "little")
                    cores.append([c for c in range(64) if mask >> c & 1])
            off += length
        return [c for c in cores if c]
    except (OSError, ValueError):
        return []
def no_smt(cores: list[list[int]], count: int, last: bool) -> list[int]:
    """`count` physical cores from the front (or the back), one logical processor each: a thread per core, never a pair.
    Clamped to the machine, so 2, 4, 6 and 8 all give a valid mask."""
    if not cores or count <= 0:
        return []
    picked = cores[-count:] if last else cores[:count]
    return [c[0] for c in picked]
def pin_cpus(proc, cpus: list[int]) -> list[int]:
    """Pin a started process to these logical processors and give the set it reports afterwards, or [] when the OS
    refused.  The readback is what counts: a user's own tool (Process Lasso, a launcher) can pin the same program
    again, and a line that printed the request instead of the result would be a lie."""
    global _PIN_NOTE_SHOWN
    pid = getattr(proc, "pid", None)
    if not cpus or not pid:
        return []
    if not pinning_available():
        if not _PIN_NOTE_SHOWN:
            print(f"[hyper] {pinning_note()}", file=sys.stderr)
            _PIN_NOTE_SHOWN = True
        return []
    try:
        import psutil
        p = psutil.Process(pid)
        p.cpu_affinity(cpus)
        return sorted(p.cpu_affinity())
    except (ImportError, NotImplementedError, OSError, ValueError):
        return []
def below_normal_priority(proc) -> bool:
    """Windows: drop a started process to below normal so the model's threads win the CPU.  True when it was set, and
    false when psutil is missing or the OS refused (then the process keeps its class)."""
    pid = getattr(proc, "pid", None)
    if not pid:
        return False
    try:
        import psutil
        p = psutil.Process(pid)
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if is_windows() else 10)
        return True
    except Exception:                                  # noqa: BLE001 - psutil missing or no permission: not set
        return False
def encoder_args_with_threads(args: list, threads: int) -> list:
    """The encoder's arguments with --threads capped to the logical CPUs it is pinned to: a pinned count of 2 must run
    2 threads, not 6.  An existing --threads value is replaced, and 0 (no count) adds nothing."""
    out = list(args)
    if "--threads" in out:
        out[out.index("--threads") + 1] = str(threads)
    elif threads > 0:
        out += ["--threads", str(threads)]
    return out
def threads_argument(args: list) -> int:
    """The engine's --threads number, or 0 when the config does not give one."""
    try:
        return int(args[list(args).index("--threads") + 1])
    except (ValueError, IndexError, TypeError):
        return 0
def engine_busy_cpus() -> set[int]:
    """The logical processors the model holds right now, read from its process: a user's own tool can pin it after
    the server did, so the live set is the one that counts."""
    if not _engine_pid:
        return set()
    try:
        import psutil
        p = psutil.Process(_engine_pid)
        return set(p.cpu_affinity()) if p.is_running() else set()
    except (ImportError, OSError, ValueError):
        return set()
def encoder_cpus(count: int, busy: set[int] | None = None) -> list[int]:
    """One logical processor from each physical core the model does not hold, the last cores first, so an encode never
    takes a core the model computes on.  Empty when the model holds every core.  `busy` is the set the model holds;
    the live process is read when it is None, and the run config's pin is passed when the engine has not reported one
    yet (an elastic encoder can start before the engine's affinity is visible)."""
    if busy is None:
        busy = engine_busy_cpus()
    free = [c for c in physical_core_cpus() if not (set(c) & busy)]
    return no_smt(free, count, last=True)
def pin_from_args(args: list) -> set[int]:
    """The logical processors the run config pins the engine to, read from its own arguments.  Empty when it pins
    nothing: an unpinned engine can run anywhere, and a caller must treat every core as shared."""
    out: set[int] = set()
    try:
        argv = list(args)
        if "--cpu-threads" in argv:
            spec = str(argv[argv.index("--cpu-threads") + 1])
            for part in spec.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    a, b = part.split("-", 1)
                    out.update(range(int(a), int(b) + 1))
                else:
                    out.add(int(part))
        elif "--cpu-cores" in argv:
            spec = str(argv[argv.index("--cpu-cores") + 1])
            cores = physical_core_cpus()
            wanted: set[int] = set()
            for part in spec.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    a, b = part.split("-", 1)
                    wanted.update(range(int(a), int(b) + 1))
                else:
                    wanted.add(int(part))
            for i, c in enumerate(cores):
                if i in wanted and c:
                    out.add(c[0])
    except (ValueError, IndexError, TypeError):
        return set()
    return out
def listen_problem(host: str, port: int, e: OSError) -> str:
    """#769: why the server cannot listen.  Only an address that is taken says "already in use"; anything else (a port
    Windows keeps reserved, an address this PC does not have, no permission) says what the OS said."""
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"port {port} is already in use - is Hyper (or another server) already running? "
                f"Close it, or start this one with a different --port")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        hint = ("Windows may keep this port for itself (see `netsh int ipv4 show excludedportrange protocol=tcp`) "
                "or a firewall rule forbids it: start this one with a different --port")
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} is not an address of this PC: check \"host\" in the model's hyper-<model>.json or --host"
    else:
        hint = "check --host and --port"
    return f"cannot listen on {host}:{port}: {what} [{code}]. {hint}"
def write_temporary(path: Path, parts: list) -> None:
    """#874: write `parts` (files) one after the other into `path`; on Windows with FILE_ATTRIBUTE_TEMPORARY
    (os.O_SHORT_LIVED), so the file normally never reaches the drive before it is deleted."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())
def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    return None if v <= 0 else v
def _int_env(name: str, default: int) -> int:
    """A positive whole number from the environment, or `default` when it is unset or not one."""
    try:
        v = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return v if v > 0 else default
