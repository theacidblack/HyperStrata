"""Server lifecycle: start, stop, restart, health, port holders.

The page never runs a shell command by hand.  Every process comes from the
injected ``process_factory``; the default one starts ``serve/server.py`` with
the run config written for the selected model.  Tests pass a fake factory, a
fake HTTP getter and a fake port probe, so no engine and no server ever start.

Nothing in this module touches a process another program owns: a port held by
a foreign process is refused with its name and pid, never stopped.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

from .. import catalog, plan, platform
from ..actions import ActionResult
from . import catalog_store, gates, lane_advice, models, runconfig, runtime_state
from .log_store import BoundedLogWriter, prune_log_folder

HEALTH_BUDGET_S = 1.5
LIVE_STATUS_TTL_S = 0.9       # how long a /status reading is reused: the page ticks once a second
STARTUP_GRACE_S = 45.0
HTTP_TIMEOUT_S = HEALTH_BUDGET_S
UNLOAD_TIMEOUT_S = 20.0
FEED_LINES = 400
# How long a pid's liveness answer is reused.  ``tasklist`` costs a process on
# Windows, and a snapshot asks several times a frame.
PID_ALIVE_TTL_S = 1.0


@dataclass(frozen=True)
class StartPolicy:
    """The one give-up policy for a start, owned here and read by the views.

    The view used to carry its own 180 s, the service a 45 s health grace and the
    server a 900 s engine timeout: three answers to "is this load dead?".  A
    view asks the service instead, and the server's readiness timeout stays the
    outer bound.
    """

    startup_grace_s: float = STARTUP_GRACE_S
    ready_timeout_s: float = 180.0
    stall_window_s: float = 90.0
    unload_timeout_s: float = UNLOAD_TIMEOUT_S


START_POLICY = StartPolicy()


def start_policy() -> StartPolicy:
    """The one policy a view reads; tests may replace ``START_POLICY``."""
    return START_POLICY
# Physical RAM kept back for Windows and the other programs on the PC.
RAM_RESERVE_GIB = 2.0
# The newest run pairs the lab keeps; an older pair is deleted at the next start.
RUN_LOG_KEEP = 20

PortProbe = Callable[[int], bool]
HolderLookup = Callable[[int], "PortHolder | None"]
HttpGet = Callable[[str, float], tuple[int, str]]
StageRunner = Callable[[list[str], Callable[[str], None] | None, str | None], int]


# --------------------------------------------------------------------------
# Small value types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PortHolder:
    port: int
    name: str
    pid: int
    command: str = ""

    @property
    def is_server(self) -> bool:
        # A headless run may start the server as a script or as a module:
        # `python serve/server.py ...` or `python -m serve.server ...`.
        # Both are this lab's own server; anything else on the port is a stranger.
        return bool(
            re.search(r"serve[\\/]server\.py", self.command)
            or re.search(r"(?:^|\s)-m\s+serve\.server(?:\s|$)", self.command)
        )

    def sentence(self) -> str:
        name = self.name or "another program"
        return (
            f"port {self.port} is held by {name} (pid {self.pid}); "
            "the lab will not stop it. Stop that program, or pick another "
            "port on the Models page."
        )


_CONFIG_ARG = re.compile(r'--config\s+("[^"]*"|\S+)')


def run_file_from_command(command: str, base: Path | None = None) -> Path | None:
    """The run config a serve/server.py command was started with, if it names one.

    An adopted server has no handle of its own, but its command line still
    carries ``--config <path>``.  A relative path is resolved against ``base``
    (the lab's dev root, where the server is started from).
    """
    match = _CONFIG_ARG.search(str(command or ""))
    if not match:
        return None
    path = Path(match.group(1).strip('"'))
    if not path.is_absolute() and base is not None:
        path = Path(base) / path
    try:
        return path.resolve()
    except OSError:
        return path


# The engine's own lines, read newest first.  The words a page may show come
# from the run feed only; nothing here is guessed from the clock.
_PHASE_PREFILL = re.compile(
    r"^\s*read\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_PHASE_ANSWER = re.compile(
    r"^\s*(?:think|answer)\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_PHASE_WRITE = re.compile(
    r"^\s*write\s+([\d,]+)\s+/\s+([\d,]+)\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_PHASE_DONE = re.compile(r"^\s*done\s|^\[hyper\] done:")
_PHASE_READY = re.compile(r"^\s*ready\s|ready:\s+http")
_PHASE_LOAD = re.compile(r"^\s*load\s|loading the model|reading the model")
_PHASE_FAILED = re.compile(r"(?i)\bfatal\b|error:|out of memory|failed to|could not load")
_PHASE_LEGACY_PREFILL = re.compile(
    r"reading the prompt:\s*([\d,]+) of ([\d,]+) tokens"
)
_PHASE_LEGACY_ANSWER = re.compile(r"(thinking|answering):\s*(\d+) of ")
_PHASE_HYPER_PREFILL = re.compile(r"^\[hyper\]\s+prefill\b")
_PHASE_HYPER_ANSWER = re.compile(r"^\[hyper\]\s+(?:decode|thinking|tool)\b")
_PHASE_HYPER_DONE = re.compile(r"^\[hyper\]\s+(?:drafts|experts|cache|graphs)\b")


def phase_of(lines: Any) -> str:
    """One word for what the newest engine line says, or "" when it says none."""
    newest = list(lines)[-FEED_LINES:]
    for line in reversed(newest):
        if _PHASE_PREFILL.search(line) or _PHASE_LEGACY_PREFILL.search(line) or _PHASE_HYPER_PREFILL.search(line):
            return "prefill"
        if (
            _PHASE_ANSWER.search(line)
            or _PHASE_WRITE.search(line)
            or _PHASE_LEGACY_ANSWER.search(line)
            or _PHASE_HYPER_ANSWER.search(line)
        ):
            return "answering"
        if _PHASE_DONE.search(line) or _PHASE_HYPER_DONE.search(line):
            return "done"
        if _PHASE_READY.search(line):
            return "ready"
        if _PHASE_LOAD.search(line):
            return "loading"
        if _PHASE_FAILED.search(line):
            return "failed"
    return ""


@dataclass(frozen=True)
class Health:
    state: str  # ready | loading | failed | stopped | starting
    detail: str
    ok: bool = False
    status_code: int | None = None
    loaded: bool | None = None
    ctx: int | None = None
    model: str = ""
    checked_at: float | None = None

    def age_text(self, now: float | None = None) -> str:
        if self.checked_at is None:
            return "not checked"
        age = max(0.0, (now if now is not None else time.monotonic()) - self.checked_at)
        return f"{age:.0f} s ago"


# One word per state, shared by the run bar, the Server page and the load view.
# A phase word is never a state word; the engine's own stage stays a stage.
STATE_WORD_ALIASES = {
    "starting": "loading",
    "loading": "loading",
    "resolve": "loading",
    "preparing": "loading",
    "reading": "working",
    "generating": "working",
    "queued": "working",
    "prefill": "working",
    "answering": "working",
    "done": "ready",
    "ready": "ready",
    "stopping": "unloading",
    "unloading": "unloading",
    "cancelling": "unloading",
    "cancelled": "stopped",
    "unresponsive": "unresponsive",
    "recovering": "loading",
    "failed": "failed",
    "error": "failed",
    "stopped": "stopped",
    "": "stopped",
}

# How long the run feed may stay silent before the screen says "stalled".
LINE_STALL_SECONDS = 10.0

# A stopped server is explained in plain words, with the one next action.
# The words in the log belong to serve/server.py; only the reading is here.
_CRASH_CAUSES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("address already in use", "only one usage of each socket address", "10048"),
        "the port is already in use; stop the other program or pick another "
        "port on the Models page",
    ),
    (
        ("no kernel image",),
        "the engine has no code for this card; rebuild it on the Build page "
        "for this card's lane",
    ),
    (
        ("out of memory",),
        "the model did not fit in memory; free memory or use a smaller model",
    ),
    (
        ("cannot find the file", "no such file", "filenotfound", "is not recognized"),
        "a file the server needs is missing; check the engine on Build and "
        "the model file on Models",
    ),
    (
        ("unknown option", "unrecognized argument", "invalid argument"),
        "the engine refused its options; this build and the run config do not "
        "match, so rebuild on the Build page",
    ),
)


def crash_cause(line: str) -> str:
    """One plain sentence for a line that stopped the server, or ""."""
    text = str(line or "").lower()
    for needles, sentence in _CRASH_CAUSES:
        if any(needle in text for needle in needles):
            return sentence
    return ""


def state_word(state: str) -> str:
    """The shared word for one service state; unknown words pass through."""
    word = str(state or "").strip().lower()
    return STATE_WORD_ALIASES.get(word, word or "stopped")


def shown_state(phase: str, health: Health) -> str:
    """The one word the state and the health fact both show (design 11.1).

    The run feed owns progress, so a loading feed stays loading even when a
    probe answers early.  The health probe confirms readiness: once it is ok,
    a feed that has not caught up cannot leave the state saying loading.
    """
    phase_word = state_word(phase) if phase else ""
    health_word = state_word("ready" if health.ok else health.state)
    if phase_word == "loading":
        return "loading"
    if phase_word == "failed":
        return "failed"
    if health_word == "ready":
        return "ready"
    return phase_word or health_word


@dataclass(frozen=True)
class Snapshot:
    state: str
    detail: str
    pid: int | None
    port: int
    model: str
    run_file: Path | None
    started_at: float | None
    health: Health
    log_path: Path | None
    holder: PortHolder | None = None
    phase: str = ""
    exit_code: int | None = None
    model_file: str = ""
    context: int | None = None

    @property
    def alive(self) -> bool:
        return self.pid is not None


class ProcessHandle(Protocol):
    """The four calls the lab needs from a child process."""

    pid: int

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int | None: ...

    def kill(self) -> None: ...


# --------------------------------------------------------------------------
# The real process and the real probes
# --------------------------------------------------------------------------
class SubprocessProcess:
    """A ``subprocess.Popen`` child, in its own process group."""

    def __init__(
        self,
        argv: list[str],
        cwd: str | None,
        log_path: Path | None,
        env: dict[str, str] | None = None,
        headless: bool = False,
    ) -> None:
        self._log = None
        self._writer: BoundedLogWriter | None = None
        self._pump: threading.Thread | None = None
        kwargs: dict[str, Any] = {"cwd": cwd}
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = BoundedLogWriter(log_path)
            kwargs["stdout"] = subprocess.PIPE
            kwargs["stderr"] = subprocess.STDOUT
            kwargs["bufsize"] = 0
        else:
            # No log file was asked for: the child's words are not the page.
            # The Server page reads files, so the streams are simply dropped.
            kwargs["stdout"] = subprocess.DEVNULL
            kwargs["stderr"] = subprocess.DEVNULL
        # headless: the server must outlive this lab (settings.json "headless").
        # Default off: closing the lab stops the server and unloads the model.
        kwargs.update(platform.process_group_kwargs(detached=headless))
        if headless and platform.is_windows():
            # No console to inherit: the detached server must not read one.
            kwargs["stdin"] = subprocess.DEVNULL
        kwargs["env"] = platform.child_env(env)
        try:
            self._popen = subprocess.Popen(argv, **kwargs)
        except Exception:
            if self._writer is not None:
                self._writer.close()
            raise
        self.pid = int(self._popen.pid)
        if self._writer is not None:
            self._pump = threading.Thread(
                target=self._pump_log, name="hyperlab-server-log", daemon=True
            )
            self._pump.start()

    def _pump_log(self) -> None:
        """Move the child's stdout into the bounded writer until EOF."""
        stream = getattr(self._popen, "stdout", None)
        writer = self._writer
        if stream is None or writer is None:
            return
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                writer.write(chunk)
        except (OSError, ValueError):
            pass
        finally:
            writer.flush()
            try:
                stream.close()
            except OSError:
                pass
            writer.close()

    def _close_log(self) -> None:
        if self._pump is not None:
            self._pump.join(timeout=2.0)
            self._pump = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def poll(self) -> int | None:
        return self._popen.poll()

    def terminate(self) -> None:
        platform.end_process_tree(self._popen)

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self._popen.wait(timeout=timeout)
        finally:
            if self._popen.poll() is not None:
                self._close_log()

    def kill(self) -> None:
        platform.end_process_tree(self._popen, force=True)
        self._close_log()


class AdoptedProcess:
    """A server this lab started in an earlier run, found again by the port it holds.

    A lab that dies while its server runs leaves a child whose parent is gone: the server keeps the model
    loaded and the port bound, but the new lab has no handle, so it could neither report the run nor stop
    it (2026-12-06: a NameError killed the lab mid-load and the engine kept 20 GB of RAM and port 8080).

    This handle is the missing half of the one thing a stop needs.  Adopting it never kills anything by
    itself; it only lets ``stop`` end the process it finds.  ``poll`` answers None while the pid lives, so
    the run is reported as the live run it is.
    """

    def __init__(
        self,
        pid: int,
        alive: Callable[[int], bool] | None = None,
        end: Callable[..., None] | None = None,
    ) -> None:
        self.pid = int(pid)
        self._alive = alive or _pid_alive
        self._end = end or _end_pid
        self._ended: int | None = None

    def poll(self) -> int | None:
        if self._ended is not None:
            return self._ended
        return None if self._alive(self.pid) else 0

    def terminate(self) -> None:
        # An adopted server is a windowless console app: a polite end only posts WM_CLOSE, which such a
        # process ignores.  There is no graceful channel to a process whose parent is gone, so the end is forced.
        self._end(self.pid, force=True)
        self._ended = 0

    def wait(self, timeout: float | None = None) -> int | None:
        deadline = time.monotonic() + (timeout if timeout is not None else 10.0)
        while time.monotonic() < deadline:
            if not self._alive(self.pid):
                break
            time.sleep(0.05)
        self._ended = 0
        return 0

    def kill(self) -> None:
        self._end(self.pid, force=True)
        self._ended = 1


_PID_ALIVE_CACHE: dict[int, tuple[float, bool]] = {}
_PID_ALIVE_CACHE_MAX = 16


def _pid_alive(pid: int, *, now: float | None = None) -> bool:
    """Whether a pid still names a running process.  Never raises.

    The answer is cached for ``PID_ALIVE_TTL_S``: an adopted run's ``poll`` is
    asked several times a frame, and every miss on Windows runs ``tasklist``.
    """
    if pid <= 0:
        return False
    at = time.monotonic() if now is None else now
    cached = _PID_ALIVE_CACHE.get(pid)
    if cached is not None and at - cached[0] < PID_ALIVE_TTL_S:
        return cached[1]
    try:
        if platform.is_windows():
            out = _run_text(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"])
            alive = False
            for line in out.splitlines():
                cells = [cell.strip('"') for cell in line.split('","')]
                if len(cells) >= 2 and cells[1] == str(pid):
                    alive = True
                    break
        else:
            os.kill(pid, 0)
            alive = True
    except Exception:  # noqa: BLE001 - an unreadable pid is not a live one
        alive = False
    if len(_PID_ALIVE_CACHE) >= _PID_ALIVE_CACHE_MAX:
        _PID_ALIVE_CACHE.pop(next(iter(_PID_ALIVE_CACHE)))
    _PID_ALIVE_CACHE[pid] = (at, alive)
    return alive


def _end_pid(pid: int, *, force: bool) -> None:
    """End one adopted server through the platform seam.  Never raises."""
    platform.end_process(pid, force=force)


def port_is_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        return False


def port_holder(port: int) -> PortHolder | None:
    """Name the process listening on a port. Windows first, then POSIX."""
    try:
        if platform.is_windows():
            return _holder_windows(port)
        return _holder_posix(port)
    except Exception:  # noqa: BLE001 - a missing tool must not hide the refusal
        return PortHolder(port, "another program", 0)


def _holder_windows(port: int) -> PortHolder | None:
    out = _run_text(["netstat", "-ano", "-p", "tcp"])
    pid = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        local = parts[1]
        if not local.endswith(f":{port}"):
            continue
        if parts[3].upper() != "LISTENING":
            continue
        try:
            pid = int(parts[4])
        except ValueError:
            continue
        break
    if not pid:
        return PortHolder(port, "another program", 0)
    name = ""
    command = ""
    task = _run_text(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"])
    for line in task.splitlines():
        cells = [cell.strip('"') for cell in line.split('","')]
        if len(cells) >= 2 and cells[1].isdigit():
            name = cells[0]
            break
    try:
        command = _command_windows(pid)
    except Exception:  # noqa: BLE001 - an unreadable command keeps the refusal
        command = ""
    return PortHolder(port, name or f"pid {pid}", pid, command)


def _command_windows(pid: int) -> str:
    """The process command line, or "" when the read fails."""
    out = _run_text(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
        ]
    )
    for line in out.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _command_posix(pid: int) -> str:
    """The process command line from /proc, or "" when the read fails."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def _holder_posix(port: int) -> PortHolder | None:
    out = _run_text(["ss", "-lptn", f"sport = :{port}"])
    pattern = re.compile(r'users:\(\("([^"]*)",pid=(\d+)')
    for line in out.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        name = match.group(1)
        pid = int(match.group(2))
        try:
            command = _command_posix(pid)
        except Exception:  # noqa: BLE001 - an unreadable command keeps the refusal
            command = ""
        return PortHolder(port, name or f"pid {pid}", pid, command)
    return PortHolder(port, "another program", 0)


def _run_text(argv: list[str]) -> str:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=4, check=False)
    except Exception:  # noqa: BLE001 - the holder is unknown, not fatal
        return ""
    return result.stdout or ""


def run_stage(
    argv: list[str],
    on_line: Callable[[str], None] | None,
    cwd: str | None,
) -> int:
    """Run one bounded stage (the tokenizer) and stream its own output."""
    process = subprocess.Popen(
        [str(part) for part in argv],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=platform.child_env(),
    )
    assert process.stdout is not None
    for line in process.stdout:
        if on_line is not None:
            on_line(line.rstrip("\r\n"))
    return process.wait()


def http_get(url: str, timeout: float = HTTP_TIMEOUT_S) -> tuple[int, str]:
    """One GET with a whole-request budget. No redirects, no retries."""
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(1 << 20).decode("utf-8", errors="replace")
            return int(getattr(response, "status", 200)), body
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(1 << 20).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            body = ""
        return int(exc.code), body


def model_need_gib(model: dict[str, Any]) -> float:
    """The GGUF bytes a model needs, every shard counted, in GiB."""
    return models.size_bytes(model) / (1024 ** 3)


def memory_note(model: dict[str, Any], ram_gib: float) -> str:
    """One sentence when the model will not fit in physical RAM, else ""."""
    need = model_need_gib(model)
    if ram_gib <= 0 or need <= 0:
        return ""
    if need <= ram_gib - RAM_RESERVE_GIB:
        return ""
    return (
        f"this model needs {need:.0f} GB and this PC has {ram_gib:.0f} GB of RAM; "
        "it will page to disk and be very slow"
    )


def _switch(value: Any) -> bool:
    """One log switch: a real bool, else the words a settings file may hold."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in ("1", "true", "on", "yes")


def keep_running_on_exit(lab: catalog.LabPaths) -> bool:
    """``keep_running_on_exit`` from settings.json: leave the server running after the lab closes.

    Off by default.  On, the server child is started detached from this lab's
    console, so closing the lab (or its terminal) does not stop it; the next lab
    adopts it from the port, and the user can unload it there.  Off, the server
    is this lab's child and ends with it, which is the normal day-to-day case.
    """
    state = catalog_store.read_json_state(lab.settings_file)
    data = state.json if state.ok and isinstance(state.json, dict) else {}
    return _switch(data.get("keep_running_on_exit"))


def log_switches(lab: catalog.LabPaths) -> tuple[bool, bool]:
    """``(server_log, engine_log)`` from settings.json; both off when absent.

    ``run_logs`` ("keep a log file for each run", on by default) is the same
    switch as ``server_log`` from a user's point of view: a lab that says it
    keeps a log must write one.  Reading only ``server_log`` meant a settings
    file with ``run_logs: true`` and no ``server_log`` key wrote no file at
    all, so no run was recorded and the Server page had nothing live to show.
    An explicit ``server_log`` still decides when it is present."""
    state = catalog_store.read_json_state(lab.settings_file)
    data = state.json if state.ok and isinstance(state.json, dict) else {}
    server = data.get("server_log")
    if server is None:
        server = data.get("run_logs")
    return _switch(server), _switch(data.get("engine_log"))


def _run_pair(folder: Path, stem: str) -> list[Path]:
    """The files one run owns: its server log and its engine log."""
    return [
        path
        for path in (folder / f"{stem}.log", folder / f"{stem}.engine.log")
        if path.is_file()
    ]


def prune_run_logs(
    lab: catalog.LabPaths,
    *,
    current_log: Path | None = None,
    keep: int = RUN_LOG_KEEP,
) -> list[Path]:
    """Delete run pairs older than the newest ``keep``; never another file.

    A run pair is only considered when its stem names a run config in
    ``lab.run_dir``, so a stray log in the folder is left alone.  One line is
    appended to ``current_log`` for each pair it deletes.
    """
    folder = catalog.run_logs_dir(lab)
    try:
        stems = {path.stem for path in Path(lab.run_dir).glob("*.json")}
    except OSError:
        return []
    if not stems:
        return []
    pairs: list[tuple[float, str, list[Path]]] = []
    for stem in stems:
        files = _run_pair(folder, stem)
        if not files:
            continue
        try:
            newest = max(path.stat().st_mtime for path in files)
        except OSError:
            continue
        pairs.append((newest, stem, files))
    pairs.sort(key=lambda item: item[0], reverse=True)
    removed: list[Path] = []
    for _newest, stem, files in pairs[max(0, int(keep)):]:
        for path in files:
            try:
                path.unlink()
            except OSError:
                continue
            removed.append(path)
        if current_log is not None:
            try:
                with Path(current_log).open("a", encoding="utf-8") as handle:
                    handle.write(f"log: deleted the oldest run pair ({stem})\n")
            except OSError:
                pass
    # Count is not enough: one busy run can write a large engine log.  Keep the
    # whole folder inside a byte budget as well, protecting this run's pair.
    protected: list[Path] = []
    if current_log is not None:
        protected.append(Path(current_log))
        protected.extend(_run_pair(folder, Path(current_log).stem))
    removed.extend(prune_log_folder(folder, current=tuple(protected)))
    return removed


def _factory_takes_env(factory: Any) -> bool:
    """True when a process factory accepts a fourth ``env`` argument."""
    try:
        params = list(inspect.signature(factory).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [
        item
        for item in params
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 4 or any(
        item.kind == inspect.Parameter.VAR_POSITIONAL for item in params
    )


def _default_process(
    argv: list[str],
    cwd: str | None,
    log_path: Path | None,
    env: dict[str, str] | None = None,
    headless: bool = False,
) -> SubprocessProcess:
    return SubprocessProcess(argv, cwd, log_path, env=env, headless=headless)


# --------------------------------------------------------------------------
# The service
# --------------------------------------------------------------------------
class ServerService:
    """One lab server at a time, with the run config and the log beside it."""

    def __init__(
        self,
        lab: catalog.LabPaths | None = None,
        *,
        process_factory: Callable[[list[str], str | None, Path | None], ProcessHandle] | None = None,
        http: HttpGet | None = None,
        probe: PortProbe | None = None,
        holder: HolderLookup | None = None,
        clock: Callable[[], float] = time.monotonic,
        python: str | None = None,
        stage_runner: StageRunner | None = None,
        ram_gib: float | None = None,
        adopt_handle: Callable[[int], ProcessHandle] | None = None,
    ) -> None:
        self.lab = lab or catalog.paths()
        self._factory = process_factory or _default_process
        self._factory_env = _factory_takes_env(self._factory)
        self._http = http or http_get
        self._probe = probe or port_is_open
        self._holder = holder or port_holder
        self._clock = clock
        self._python = python or platform.python_executable()
        self._stage = stage_runner or run_stage
        self._ram_gib = ram_gib
        self._adopt_handle = adopt_handle or AdoptedProcess
        self._process: ProcessHandle | None = None
        self._model: dict[str, Any] | None = None
        self._feed_cache: dict[str, tuple[tuple, str]] = {}
        self._run_file: Path | None = None
        self._started_at: float | None = None
        self._health = Health("stopped", "no server is running")
        self._last_error = ""
        self._holder_seen: PortHolder | None = None
        self._unloading = False
        self._unload_at: float | None = None
        self._starting: float | None = None
        # One operation owns a start or a stop; a cancel is checked between
        # stages by the start job and set by a stop (V-SRV-20/21).
        self._operation: str = ""
        self._cancel = threading.Event()
        self.task_lines: list[str] = []
        self.task_stage = ""
        self._phase_key: tuple | None = None
        self._phase_word = ""
        self._live_cache: dict[str, Any] | None = None
        self._live_at = 0.0
        self._exit_code: int | None = None
        self._runtime_written: dict[str, Any] | None = None
        self._reconciled = False

    # --- paths ---------------------------------------------------------
    def update_paths(self, lab: catalog.LabPaths) -> bool:
        """Follow a Settings save, unless this service owns a live process."""
        if self.is_alive():
            return False
        self.lab = lab
        return True

    @property
    def port(self) -> int:
        return int((self._model or {}).get("port") or 8080)

    @property
    def model_name(self) -> str:
        model = self._model or {}
        return str(model.get("title") or model.get("name") or model.get("id") or "")

    @property
    def run_file(self) -> Path | None:
        return self._run_file

    @property
    def adopted(self) -> bool:
        """True when the live handle came from the port, not from this Lab."""
        return isinstance(self._process, AdoptedProcess)

    @property
    def operation(self) -> str:
        """The one word for what the service is doing: start, stop, running..."""
        return self._operation

    def log_path(self) -> Path | None:
        folder = catalog.run_logs_dir(self.lab)
        if self._run_file is not None:
            return folder / f"{self._run_file.stem}.log"
        if not str((self._model or {}).get("id") or ""):
            return None
        return folder / f"{runconfig.model_stem(self._model or {})}.log"

    # --- tokenizer pack -------------------------------------------------
    def packs_root(self) -> Path:
        return self.lab.lab_home / "packs"

    def pack_key(self, model: dict[str, Any]) -> str:
        raw = str(model.get("id") or "")
        if not raw:
            raw = Path(str(model.get("gguf") or "")).stem
        if not raw:
            raw = str(model.get("family") or "")
        key = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
        return key or "model"

    def pack_dir(self, model: dict[str, Any]) -> Path:
        return self.packs_root() / self.pack_key(model)

    def tokenizer_dir(self, model: dict[str, Any]) -> Path:
        return self.pack_dir(model) / "tokenizer"

    def pack_ready(self, model: dict[str, Any]) -> bool:
        folder = self.tokenizer_dir(model)
        if not folder.is_dir():
            return False
        names = {item.name.lower() for item in folder.iterdir()}
        needed = {"vocab.json", "token_type.json", "tokenizer.json"}
        if not needed <= names:
            return False
        return "merges.txt" in names or "merges.json" in names

    def pack_stale(self, model: dict[str, Any]) -> bool:
        vocab = self.tokenizer_dir(model) / "vocab.json"
        gguf = Path(str(model.get("gguf") or ""))
        try:
            if not vocab.is_file():
                return True
            if not gguf.is_file():
                return False
            return vocab.stat().st_mtime < gguf.stat().st_mtime
        except OSError:
            return False

    # --- the run feed ---------------------------------------------------
    def engine_log_path(self) -> Path | None:
        model_id = str((self._model or {}).get("id") or "")
        if not model_id:
            return None
        return (
            catalog.run_logs_dir(self.lab)
            / f"{runconfig.model_stem(self._model or {})}.engine.log"
        )

    def logging_text(self) -> str:
        """One line: the two log paths when on, or that logging is off."""
        server, engine = log_switches(self.lab)
        if not (server or engine):
            return "logging is off"
        parts = [f"server {self.log_path()}"]
        if engine:
            parts.append(f"engine {self.engine_log_path()}")
        return "logging: " + "; ".join(parts)

    def _spawn_env(self, engine_log: bool) -> dict[str, str]:
        """The server process environment; the engine inherits it."""
        env = platform.child_env()
        if engine_log:
            env["HYPER_DEV_LOG"] = "1"
        return env

    def _tail_cached(self, path: Path | None, max_lines: int) -> str:
        """One log's tail, read again only when the file changed.

        ``feed_lines`` runs several times a tick (the run bar, the state, the
        page), and each read of two logs blocked the UI thread for nothing
        when nothing had been written.
        """
        if path is None:
            return ""
        try:
            stat = Path(path).stat()
            key: tuple | None = (stat.st_size, stat.st_mtime_ns, max_lines)
        except OSError:
            key = None
        if key is None:
            return catalog.tail_text(path, max_lines=max_lines)
        name = str(path)
        cached = self._feed_cache.get(name)
        if cached is not None and cached[0] == key:
            return cached[1]
        text = catalog.tail_text(path, max_lines=max_lines)
        if len(self._feed_cache) >= 8:
            self._feed_cache.pop(next(iter(self._feed_cache)))
        self._feed_cache[name] = (key, text)
        return text

    def feed_lines(self, max_lines: int = FEED_LINES) -> list[str]:
        """The run's own logs: the engine's lines first, then the server's.

        The engine log is the one that carries ``load: 42% (weights)``; the
        server log is the one that says the port answered.  Both are read so a
        load view can show the engine's percentage while the server starts.
        Before the engine exists, the start's own notes are the only true lines.
        """
        if self._starting is not None:
            return [line for line in self.task_lines if line.strip()][-max_lines:]
        lines: list[str] = []
        for path in (self.engine_log_path(), self.log_path()):
            text = self._tail_cached(path, max_lines)
            lines.extend(line for line in text.splitlines() if line.strip())
        if lines:
            return lines[-max_lines:]
        return [line for line in self.task_lines if line.strip()][-max_lines:]

    def phase(self) -> str:
        """loading, ready, prefill, answering, done, failed, unloading or stopped."""
        if not self.is_alive():
            if self._unloading:
                self._poll_unload()
            if self._last_error:
                return "failed"
            if self._starting is not None:
                return "starting"
            return "stopped"
        if self._unloading:
            # The unload was asked for and the blocking stop is still ending the child: the honest word now,
            # not "loading", which is what the run feed's last line still says.
            return "unloading"
        word = self._cached_phase()
        if word:
            return word
        if self._health.state == "ready":
            return "ready"
        return "loading"

    def _feed_key(self) -> tuple | None:
        """Identity of everything ``feed_lines`` reads: both logs, size and mtime.

        Keying on the server log alone left the state word stale whenever only
        the engine log changed (V-SRV-08).
        """
        parts: list[tuple] = []
        for path in (self.engine_log_path(), self.log_path()):
            if path is None:
                continue
            try:
                stat = Path(path).stat()
            except OSError:
                continue
            parts.append((str(path), stat.st_size, stat.st_mtime_ns))
        if not parts and not self.task_lines:
            return None
        # The lines themselves, not just their count: a same-length rewrite
        # (a start note replaced by the first engine line) still changes the
        # phase word.
        parts.append(("task", tuple(self.task_lines), self._starting))
        return tuple(parts)

    def _cached_phase(self) -> str:
        """phase_of over the run feed, once per file write, not once per tick."""
        key = self._feed_key()
        if key is not None and key == self._phase_key:
            return self._phase_word
        word = phase_of(self.feed_lines())
        if key is not None:
            self._phase_key = key
            self._phase_word = word
        return word

    # --- models --------------------------------------------------------
    def models(self) -> list[dict[str, Any]]:
        """The one catalog the Models page shows: merge, repair, no seeds."""
        return [
            row
            for row in catalog_store.load_catalog(self.lab).rows
            if isinstance(row, dict)
        ]

    def host_ram_gib(self) -> float:
        """Physical RAM: the injected number in tests, else this PC's."""
        if self._ram_gib is not None:
            return float(self._ram_gib)
        try:
            return float(plan._detect_ram_gib())  # noqa: SLF001 - one host probe
        except Exception:  # noqa: BLE001 - an unknown RAM is no warning
            return 0.0

    def memory_note(self, model: dict[str, Any]) -> str:
        """The pre-start RAM sentence for this model, or "" when it fits."""
        return memory_note(model, self.host_ram_gib())

    def select_model(self, model_id: str | None = None) -> dict[str, Any] | None:
        """The running one, else the newest run's model, else the first row."""
        rows = self.models()
        if not rows:
            return None
        if model_id:
            for row in rows:
                if str(row.get("id")) == model_id:
                    return row
            return None
        newest = catalog.newest_run(self.lab)
        if newest is not None:
            stem = newest.stem
            for row in rows:
                if str(row.get("id")) == stem:
                    self._run_file = newest
                    return row
        return rows[0]

    # --- lifecycle -----------------------------------------------------
    def adopt(self) -> ActionResult:
        """Take over a server this lab started in an earlier run and lost track of.

        The case: the lab process died (a crash, a closed console) while its server kept the model loaded and
        the port bound.  The new lab has no handle, so the run is invisible and cannot be stopped - the user is
        left with 20 GB of RAM and an engine they cannot unload.  Here the port names the process, and the
        process is adopted only when it is this lab's own serve/server.py (``PortHolder.is_server``): a
        stranger on the port is still refused, never stopped.

        Called on a tick, so it must be cheap and must never act when this lab already has a handle, when a
        start or an unload is in flight, or when the port is free.
        """
        if self._process is not None or self._starting is not None or self._unloading:
            return ActionResult(False, "this lab owns the server")
        if not self._reconciled:
            self._reconciled = True
            self.reconcile()
        try:
            if not self._probe(self.port):
                return ActionResult(False, "no server is running")
        except Exception:  # noqa: BLE001 - an unreachable probe is a free port
            return ActionResult(False, "no server is running")
        try:
            holder = self._holder(self.port)
        except Exception:  # noqa: BLE001 - an unreadable holder is not adoptable
            return ActionResult(False, "no server is running")
        if holder is None or not holder.pid or not holder.is_server:
            return ActionResult(False, "the port is held by another program")
        self._holder_seen = holder
        self._process = self._adopt_handle(holder.pid)
        self._operation = "running"
        # The command carries the run config, so an adopted server still has
        # a model name and a log to show.  A relative path is the lab's own.
        run_file = run_file_from_command(holder.command, getattr(self.lab, "dev_root", None))
        if run_file is None or not run_file.is_file():
            # The durable record names the run even when the command line is
            # unreadable; reconcile already checked it against the pid.
            found = runtime_state.latest_record(self.lab.run_dir)
            if found is not None:
                _path, record = found
                if int(record.get("pid") or 0) == holder.pid:
                    named = Path(str(record.get("run_config") or ""))
                    if named.is_file():
                        run_file = named
                    if self._model is None and record.get("model"):
                        self._model = {
                            "id": named.stem,
                            "title": str(record.get("model")),
                            "port": self.port,
                        }
        if run_file is not None and run_file.is_file():
            self._run_file = run_file
            if self._model is None:
                # The run config names the model file: the page shows which
                # model is loaded instead of an empty name.
                try:
                    spec = json.loads(run_file.read_text(encoding="utf-8"))
                    args = [str(a) for a in (spec.get("args") or [])]
                    gguf = args[args.index("--model") + 1] if "--model" in args else ""
                    if gguf:
                        self._model = {"id": run_file.stem, "gguf": gguf,
                                       "title": Path(gguf).stem, "port": self.port}
                except (OSError, ValueError, IndexError):
                    pass
        self._started_at = self._started_at or self._clock()
        self._last_error = ""
        self._exit_code = None
        self._unloading = False
        self._unload_at = None
        self._health = Health("loading", f"adopted the running server (pid {holder.pid})")
        self._note_task(
            f"server: took over the running server on port {self.port} (pid {holder.pid}); "
            "its model is still loaded"
        )
        self._record_runtime()
        return ActionResult(True, f"took over the running server (pid {holder.pid})", data=self.snapshot())

    def is_alive(self) -> bool:
        if self._process is None:
            return False
        code = self._process.poll()
        if code is None:
            return True
        self._exit_code = int(code)
        self._last_error = self._crash_line(code)
        self._health = Health("failed", self._last_error)
        self._process = None
        self._operation = ""
        self._record_runtime()
        return False

    def _crash_line(self, code: int | None) -> str:
        log = self.log_path()
        last = ""
        if log is not None:
            for line in reversed(catalog.tail_text(log, max_lines=40).splitlines()):
                if line.strip():
                    last = line.strip()
                    break
        cause = crash_cause(last)
        if cause:
            if last:
                return f"the server stopped: {cause}; last line: {last}"
            return f"the server stopped: {cause}"
        if last:
            return f"the server exited (code {code}); last line: {last}"
        return f"the server exited (code {code})"

    def request_cancel(self) -> bool:
        """Ask a running start to stop between stages; a stop calls this too."""
        if self._operation not in ("start",):
            return False
        self._cancel.set()
        self._health = Health("cancelling", "the start is being cancelled")
        return True

    def _cancelled(self) -> ActionResult:
        """End the start at a stage boundary: no process was spawned.

        A cancel is its own terminal outcome, not a failure (design 11.1/11.5):
        the start was stopped by request, so the sentence says what did not
        happen instead of blaming the server.
        """
        self._starting = None
        self._operation = ""
        self.task_stage = ""
        self._last_error = ""
        self._health = Health("cancelled", "start cancelled before the engine process")
        self._note_task("start: cancelled before the server started")
        self._record_runtime()
        return ActionResult(False, "start cancelled before the engine process")

    def start(
        self,
        model: dict[str, Any] | None = None,
        *,
        on_line: Callable[[str], None] | None = None,
        confirm: bool = False,
    ) -> ActionResult:
        if self.is_alive():
            return ActionResult(
                False,
                f"a server is already running (pid {self._process.pid}); "
                "stop it with x before starting another",
            )
        # A fresh start owns the operation and clears the last cancel.  The
        # unload half is cleared here too, so a restart never paints
        # "unloading" while the new start runs (V-SRV-21).
        self._cancel.clear()
        self._operation = "start"
        self._unloading = False
        self._unload_at = None
        # C4: the load view is pushed before this call, so a retry must not
        # read the previous run's failure.  The error state goes first, before
        # the tokenizer stage and the run config write.
        self._last_error = ""
        self._starting = None
        self._health = Health("stopped", "no server is running")
        if model is None:
            model = self.select_model()
        if not model:
            return ActionResult(
                False,
                "no model is selected; press O on the Models page to add a "
                "model folder, then start it from Launchers",
            )
        model = dict(model)
        # H9: one readiness gate before any process starts.  The same helper
        # the Models page uses says whether the file is there and whether this
        # engine can load its architecture.
        state = models.model_state(model)
        if state.word != "ready":
            gguf_text = str(model.get("gguf") or "").strip()
            gguf = Path(gguf_text) if gguf_text else None
            reason = state.reason or state.word
            message = f"this model cannot start: {reason}"
            if gguf is not None and not gguf.is_file():
                message += f": {gguf}"
            message += (
                "; add the file or pick another model on the Models page (O)"
            )
            self._last_error = message
            self._health = Health("failed", message)
            return ActionResult(False, message)
        engine = Path(self.lab.engine_file)
        if not engine.is_file():
            message = (
                f"the engine is missing: {engine}; build it on the Build page "
                "(B), or press U there to install a built engine file"
            )
            self._last_error = message
            self._health = Health("failed", message)
            return ActionResult(False, message)
        # R3: the editor's own validation runs here too, so a context, KV or
        # batch value the editor would refuse cannot reach a process.
        problems = [
            item
            for item in models.validate_row(model)
            # The name is a label on the list; it does not reach the engine.
            if item != "name is empty"
        ]
        if problems:
            message = (
                f"this launcher cannot start: {problems[0]}; "
                "fix it on the Models page (O)"
            )
            self._last_error = message
            self._health = Health("failed", message)
            return ActionResult(False, message)
        # One precondition before any process starts: a model larger than this
        # PC's RAM pages to disk.  The sentence is the question; the caller
        # passes confirm=True once the user has answered it.
        note = self.memory_note(model)
        if note and not confirm:
            self._last_error = note
            self._health = Health("failed", note)
            return ActionResult(False, note)
        model_id = str(model.get("id") or model.get("name") or "model")
        port = int(model.get("port") or 8080)
        if self._probe(port):
            holder = self._holder(port)
            self._holder_seen = holder
            self._health = Health("failed", holder.sentence() if holder else
                                  f"port {port} is in use; the lab will not stop it. "
                                  "Stop the other program, or pick another port on "
                                  "the Models page.")
            return ActionResult(False, self._health.detail, data=holder)
        self.task_lines = []
        self._note_lane_advice(model)
        server = self.lab.dev_root / "serve" / "server.py"
        if not server.is_file():
            message = (
                f"the server script is missing: {server}; reinstall the lab, "
                "then start again"
            )
            self._last_error = message
            self._health = Health("failed", message)
            return ActionResult(False, message)
        self._starting = self._clock()
        self.task_stage = "tokenizer"
        self._health = Health("starting", "preparing the start")
        if self._cancel.is_set():
            return self._cancelled()
        tokenizer = self._run_tokenizer_stage(model, on_line)
        if isinstance(tokenizer, ActionResult):
            self._starting = None
            self._operation = ""
            return tokenizer
        if self._cancel.is_set():
            return self._cancelled()
        self.task_stage = "server"
        server_log, engine_log = log_switches(self.lab)
        # The two switches are independent: an agent-facing engine log must
        # not silently start a user-facing server log as well.
        write_server = server_log
        run_file = self._write_run_config(
            model, model_id, tokenizer, engine_log=engine_log
        )
        stem = run_file.stem
        log = catalog.run_logs_dir(self.lab) / f"{stem}.log"
        if write_server:
            self._rotate_run_log(log, stem)
        # The engine log keeps the run before this one, so the feed and the load
        # view never read a percentage from a run that already ended.
        if engine_log:
            self._rotate_engine_log(stem)
        # One line in this run's log for each pair the retention removes.
        self._prune_run_logs(
            log if write_server else (
                catalog.run_logs_dir(self.lab) / f"{stem}.engine.log"
                if engine_log
                else None
            ),
        )
        self._note_task(
            f"server: serve/server.py --engine hyper --port {port} --config {run_file.name}"
        )
        argv = [
            self._python,
            str(Path("serve") / "server.py"),
            "--engine",
            "hyper",
            "--port",
            str(port),
            "--config",
            str(run_file),
        ]
        spawn_log = log if write_server else None
        spawn_env = self._spawn_env(engine_log)
        if self._cancel.is_set():
            return self._cancelled()
        try:
            if self._factory is _default_process:
                # "keep running" decides whether the server outlives this lab.
                process = _default_process(
                    argv, str(self.lab.dev_root), spawn_log, spawn_env,
                    keep_running_on_exit(self.lab),
                )
            elif self._factory_env:
                process = self._factory(
                    argv, str(self.lab.dev_root), spawn_log, spawn_env
                )
            else:
                process = self._factory(argv, str(self.lab.dev_root), spawn_log)
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            # C3: an app-pushed load view watches this state; without it the
            # overlay waits out its 180 s give-up after the start already failed.
            message = f"the server did not start: {exc}"
            self._last_error = message
            self._exit_code = None
            self._starting = None
            self._operation = ""
            self._health = Health("failed", message, checked_at=self._clock())
            return ActionResult(False, message)
        self._process = process
        self._starting = None
        self._operation = "running"
        self._model = model
        self._run_file = run_file
        self._started_at = self._clock()
        self._last_error = ""
        self._exit_code = None
        self._holder_seen = None
        self._unloading = False
        self._unload_at = None
        self._health = Health(
            "starting", "waiting for the server", checked_at=self._clock()
        )
        self._record_runtime()
        return ActionResult(
            True,
            f"started {self.model_name or model_id} on port {port} (pid {process.pid})",
            data=Snapshot(
                "starting",
                "waiting for the server",
                process.pid,
                port,
                self.model_name,
                run_file,
                self._started_at,
                self._health,
                log,
            ),
        )

    def _run_tokenizer_stage(
        self,
        model: dict[str, Any],
        on_line: Callable[[str], None] | None,
    ) -> Path | None | ActionResult:
        """Build the model's tokenizer pack when it is missing or stale."""
        if self.pack_ready(model) and not self.pack_stale(model):
            self._note_task("tokenizer: pack ready")
            self._note_task(self._template_note(model))
            return self.tokenizer_dir(model)
        gguf = Path(str(model.get("gguf") or ""))
        if not gguf.is_file():
            self._note_task("tokenizer: skipped, the model file is missing")
            return None
        self.task_stage = "tokenizer"
        pack = self.pack_dir(model)
        tokenizer = self.tokenizer_dir(model)
        self._note_task(f"tokenizer: python tools/hyper_tokenizer.py --gguf {gguf.name}")
        argv = [
            self._python,
            "-u",
            str(Path("tools") / "hyper_tokenizer.py"),
            "--gguf",
            str(gguf),
            "--out",
            str(pack),
        ]

        def relay(line: str) -> None:
            self._note_task(line)
            if on_line is not None:
                on_line(line)

        try:
            code = self._stage(argv, relay, str(self.lab.dev_root))
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            message = (
                f"the tokenizer stage did not run: {exc}; make the pack by hand "
                "with tools/hyper_tokenizer.py, or reinstall the lab"
            )
            self._note_task(message)
            self._last_error = message
            return ActionResult(False, message)
        if code != 0:
            message = (
                f"the tokenizer stage exited (code {code}); make the pack by "
                "hand with tools/hyper_tokenizer.py, or pick another model"
            )
            self._last_error = message
            self._note_task(message)
            return ActionResult(False, message)
        self._note_task("tokenizer: pack ready")
        self._note_task(self._template_note(model))
        return tokenizer

    def _note_task(self, line: str) -> None:
        self.task_lines.append(line)
        if len(self.task_lines) > FEED_LINES:
            self.task_lines = self.task_lines[-FEED_LINES:]

    def _template_note(self, model: dict[str, Any]) -> str:
        """The chat template the server will read, said from the pack itself."""
        folder = self.tokenizer_dir(model)
        if (folder / "chat_template.jinja").is_file():
            return "tokenizer: chat template ready"
        return "tokenizer: no chat template in the pack"

    # --- the start's own steps -----------------------------------------
    def preparing(self) -> bool:
        """True from the first gate until the server process exists."""
        return self._starting is not None

    def load_steps(self) -> list[tuple[str, bool]]:
        """The four jobs a start does and whether each one is done.

        Every answer comes from this run's own notes or its own process; a
        step is never marked done by a guess.
        """
        notes = "\n".join(self.task_lines).lower()
        tokenizer = "tokenizer: pack ready" in notes or "tokenizer: skipped" in notes
        template = (
            "chat template ready" in notes or "no chat template" in notes
        )
        server = self._process is not None
        engine = server and self.phase() in ("ready", "prefill", "answering", "done")
        return [
            ("tokenizer", tokenizer),
            ("chat template", template),
            ("server", server),
            ("engine", engine),
        ]

    def _note_lane_advice(self, model: dict[str, Any]) -> None:
        """H05: the lane's cache advice reaches the run feed as note or warn."""
        build = catalog.load_build(self.lab)
        try:
            ctx = int(float(str(model.get("ctx") or 0)))
        except (TypeError, ValueError):
            ctx = 0
        advice = lane_advice.lane_advice(build.lane, model.get("kv") or "q4_0", ctx)
        if advice.kv_note:
            tag = "warn" if advice.warn else "note"
            self._note_task(f"{tag}  {advice.kv_note}")

    def _rotate_run_log(self, log: Path, model_id: str) -> None:
        """Keep the last run as <id>.previous.log; the new run starts empty."""
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            runconfig.rotate_run_log(log)
            log.write_text("", encoding="utf-8")
        except OSError:
            pass

    def _rotate_engine_log(self, stem: str) -> None:
        """Keep the last run's engine log as <stem>.engine.previous.log.

        The engine appends to its log across runs, so without this the feed and
        the load view read the previous run's percentage before this one has
        written a line.
        """
        try:
            runconfig.rotate_run_log(
                catalog.run_logs_dir(self.lab) / f"{stem}.engine.log"
            )
        except OSError:
            pass

    def _prune_run_logs(self, current_log: Path | None) -> None:
        """Apply the newest-20 run pairs rule; the current run is never removed."""
        removed = prune_run_logs(self.lab, current_log=current_log)
        if removed:
            self._note_task(
                f"log: deleted {len(removed)} old log file(s); "
                f"the newest {RUN_LOG_KEEP} runs stay"
            )

    def stop(self) -> ActionResult:
        self._cancel.set()
        if not self.is_alive():
            self._process = None
            if self._last_error:
                # A child that died after a crash is not "no server": report
                # the recorded crash line and the two ways out (V-SRV-23).
                line = self._last_error
                self._health = Health("failed", line)
                self._operation = ""
                return ActionResult(
                    False, f"{line}; press x to clear it, or S to retry"
                )
            self._health = Health("stopped", "no server is running")
            self._operation = ""
            return ActionResult(False, "no server is running")
        process = self._process
        assert process is not None
        pid = process.pid
        adopted = isinstance(process, AdoptedProcess)
        holder = self._holder(self.port) if self._probe(self.port) else None
        if holder is not None and holder.pid and holder.pid != pid and not holder.is_server:
            self._holder_seen = holder
            self._last_error = holder.sentence()
            self._health = Health("failed", self._last_error)
            return ActionResult(False, self._last_error, data=holder)
        try:
            process.terminate()
            process.wait(timeout=10)
        except Exception as exc:  # noqa: BLE001 - a stubborn child is killed
            try:
                process.kill()
                process.wait(timeout=5)
            except Exception:  # noqa: BLE001 - the child is gone or cannot be reaped
                # Keep the handle, but never leave the failure silent: the
                # next start would only say "already running" (V-SRV-22).
                message = (
                    f"the server (pid {pid}) did not stop: {exc}; "
                    f"it is still running. Retry the stop, or end pid {pid} in "
                    "Task Manager"
                )
                self._last_error = message
                self._operation = "stop-failed"
                self._health = Health("failed", message)
                self._record_runtime()
                return ActionResult(False, message)
        self._process = None
        self._starting = None
        self._operation = "stop"
        self._unloading = True
        self._unload_at = self._clock()
        self._health = Health("unloading", "waiting for the port to clear")
        detail = f"stopped the server (pid {pid})"
        if adopted:
            detail = f"forced stop (adopted server, pid {pid})"
            self._health = Health(
                "unloading", "forced stop (the server was adopted); waiting for the port to clear"
            )
        self._record_runtime()
        return ActionResult(True, detail)

    def begin_unload(self) -> ActionResult:
        """Record that an unload was asked for, before the blocking stop runs.

        ``stop`` probes the port and waits up to 15 s for the child, and until it returns the lab had no word
        for the user: ten seconds of a dead screen, then the model gone.  This sets the same state the end of a
        stop does - "unloading", waiting for the port to clear - so the shared word and the unload view are
        honest from the moment the question is answered.  It kills nothing; ``stop`` still does that work.
        """
        if not self.is_alive():
            return ActionResult(False, "no server is running")
        self._cancel.set()
        self._unloading = True
        self._unload_at = self._clock()
        self._operation = "stop"
        self._health = Health("unloading", "waiting for the port to clear")
        return ActionResult(True, "unloading")

    def clear_failure(self) -> ActionResult:
        """H2: drop a failed run's state without starting anything."""
        if self.is_alive():
            return ActionResult(False, "a server is running; stop it first")
        self._last_error = ""
        self._exit_code = None
        self._holder_seen = None
        self._starting = None
        self._unloading = False
        self._unload_at = None
        self._operation = ""
        self._cancel.clear()
        self._health = Health("stopped", "no server is running")
        self._phase_key = None
        self._phase_word = ""
        self._record_runtime()
        return ActionResult(True, "cleared the failed run")

    def _poll_unload(self, allow_probe: bool = False) -> None:
        """Finish the unload on the clock, and only probe when the caller allows.

        A poll from the screen tick passes no probe: a port check is a socket
        call and can take as long as the program holding the port makes it
        take, so it belongs on a worker.  ``check_unload`` is that worker.
        """
        if not self._unloading:
            return
        elapsed = self._clock() - (self._unload_at or self._clock())
        if elapsed >= UNLOAD_TIMEOUT_S:
            self._finish_unload()
            return
        if not allow_probe:
            return
        try:
            open_port = bool(self._probe(self.port))
        except Exception:  # noqa: BLE001 - an unreachable probe is a free port
            open_port = False
        if not open_port:
            self._finish_unload()

    def _finish_unload(self) -> None:
        self._unloading = False
        self._unload_at = None
        self._operation = ""
        self._cancel.clear()
        self._health = Health("stopped", "the server was stopped")
        self._record_runtime()

    def check_unload(self) -> Snapshot:
        """Probe the port once, on a worker, and report the new state."""
        self._poll_unload(allow_probe=True)
        return self.snapshot()

    def live_status(self, block: bool = True) -> dict[str, Any]:
        """The running request's own numbers from the server's /status, or {} when it answers none.

        The Server page reads speed from the run's log files, and both log switches default off - so a run
        started with logging off showed no t/s anywhere, and the user could not tell a fast run from a slow one.
        /status carries the same numbers the server already computes for its own live line, with no log file at
        all: ``tokens_per_s``, ``tokens_per_s_mean``, ``generated``, ``prompt`` and the state word.  A server
        that is not running, not loaded, or too old to answer gives {}.

        Never raises: a status read is a nicety on a tick.  The answer is cached for
        ``LIVE_STATUS_TTL_S`` seconds, so the page's one-second tick does not make a
        blocking HTTP read of the server on every frame."""
        if not self.is_alive():
            return {}
        now = self._clock()
        if self._live_cache is not None and now - self._live_at < LIVE_STATUS_TTL_S:
            return self._live_cache
        if not block:
            # The page's tick must never wait for a socket: it reads what the last
            # worker got and a worker refreshes the cache.
            return self._live_cache or {}
        try:
            code, body = self._http(f"http://127.0.0.1:{self.port}/status", HEALTH_BUDGET_S)
        except Exception:  # noqa: BLE001 - an unanswered read is no numbers
            return {}
        if code != 200:
            self._live_cache, self._live_at = {}, now
            return {}
        try:
            data = json.loads(body)
        except ValueError:
            data = {}
        data = data if isinstance(data, dict) else {}
        self._live_cache, self._live_at = data, now
        return data

    def restart(self) -> ActionResult:
        model = self._model or self.select_model()
        if self.is_alive():
            stopped = self.stop()
            if not stopped.ok:
                return stopped
        if model is None:
            return ActionResult(
                False,
                "no model is selected; press O on the Models page to add a "
                "model folder, then start it from Launchers",
            )
        return self.start(model)

    # --- health --------------------------------------------------------
    def check_health(self) -> Health:
        now = self._clock()
        if not self.is_alive():
            if self._unloading:
                self._poll_unload(allow_probe=True)
            elif not self._last_error:
                self._health = Health("stopped", "no server is running", checked_at=now)
            return self._health
        url = f"http://127.0.0.1:{self.port}/health"
        try:
            code, body = self._http(url, HEALTH_BUDGET_S)
        except Exception as exc:  # noqa: BLE001 - a refused socket is a state, not a crash
            elapsed = now - (self._started_at or now)
            if elapsed < STARTUP_GRACE_S:
                state, detail = "starting", "waiting for the server"
            else:
                state, detail = "failed", f"/health did not answer ({type(exc).__name__})"
            self._health = Health(state, detail, checked_at=now)
            return self._health
        payload: dict[str, Any] = {}
        try:
            parsed = json.loads(body)
            payload = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            payload = {}
        loaded = payload.get("loaded")
        ctx = payload.get("max_context")
        model = str(payload.get("model") or self.model_name)
        if code == 200 and loaded is True:
            self._health = Health(
                "ready",
                f"/health 200  {self.model_name or model}",
                True,
                code,
                True,
                int(ctx) if isinstance(ctx, int) else None,
                model,
                now,
            )
        elif code == 200:
            self._health = Health(
                "loading",
                "/health 200  loaded false",
                True,
                code,
                False,
                int(ctx) if isinstance(ctx, int) else None,
                model,
                now,
            )
        else:
            self._health = Health(
                "failed",
                f"/health {code}",
                False,
                code,
                bool(loaded) if loaded is not None else None,
                int(ctx) if isinstance(ctx, int) else None,
                model,
                now,
            )
        return self._health

    def snapshot(self) -> Snapshot:
        self._poll_unload()
        alive = self.is_alive()
        # One phase() read: it parses the feed and stats both logs, so the
        # state and the snapshot field must not compute it twice (V-SRV-09).
        phase = self.phase()
        if not alive:
            if self._last_error:
                state = "failed"
            elif self._unloading:
                state = "unloading"
            elif self._starting is not None:
                state = "starting"
            else:
                state = "stopped"
        else:
            # A live process is loading or ready, and the run feed says which.
            # The health probe only runs on demand, so its last word can be
            # "stopped" while the model is already reading its weights.
            state = shown_state(phase, self._health)
            if self._last_error:
                # A failed stop keeps the handle but is still a failure: report
                # it as failed (design 11.1/16.4), never as if it were loading.
                state = "failed"
            if self._unloading:
                state = "unloading"
        model = self._model or {}
        model_file = str(model.get("gguf") or "")
        try:
            context = int(float(str(model.get("ctx")))) if model.get("ctx") else None
        except (TypeError, ValueError):
            context = None
        return Snapshot(
            state=state,
            detail=self._health.detail or self._last_error,
            pid=self._process.pid if self._process is not None else None,
            port=self.port,
            model=self.model_name,
            run_file=self._run_file or catalog.newest_run(self.lab),
            started_at=self._started_at,
            health=self._health,
            log_path=self.log_path(),
            holder=self._holder_seen,
            phase=phase,
            exit_code=self._exit_code,
            model_file=model_file,
            context=context,
        )

    # --- durable run record -------------------------------------------
    def _runtime_id(self) -> str:
        if self._run_file is not None:
            return self._run_file.stem
        model = self._model or {}
        return str(model.get("id") or model.get("name") or "server")

    def _runtime_record(self) -> dict[str, Any]:
        state = self._health.state or "stopped"
        if self._unloading:
            state = "unloading"
        elif self._last_error:
            state = "failed"
        elif self._starting is not None:
            state = "preparing"
        return {
            "schema": runtime_state.SCHEMA,
            "launcher_id": self._runtime_id(),
            "run_config": str(self._run_file) if self._run_file else "",
            "pid": self._process.pid if self._process is not None else None,
            "port": self.port,
            "state": state,
            "phase": self._phase_word,
            "model": self.model_name,
            "started_at": self._started_at,
            "updated_at": time.time(),
            "exit_code": self._exit_code,
            "server_log": str(self.log_path()) if self.log_path() else "",
            "engine_log": str(self.engine_log_path()) if self.engine_log_path() else "",
            "last_error": self._last_error,
            "last_task": {
                "name": self._operation or "idle",
                "state": "failed" if self._last_error else state,
                "at": time.time(),
            },
        }

    def _record_runtime(self) -> None:
        """Write the record when it changed; called on transitions only."""
        record = self._runtime_record()
        settled = {key: value for key, value in record.items() if key != "updated_at"}
        if isinstance(settled.get("last_task"), dict):
            settled["last_task"] = dict(settled["last_task"], at=0)
        if settled == self._runtime_written:
            return
        if runtime_state.write_record(self.lab.run_dir, record) is not None:
            self._runtime_written = settled

    def reconcile(self) -> str:
        """Check the newest record at boot against the pid and the port."""
        try:
            return runtime_state.reconcile(
                self.lab.run_dir,
                pid_alive=_pid_alive,
                port_holder=self._holder,
                port_open=self._probe,
            )
        except Exception:  # noqa: BLE001 - a boot check never fails the lab
            return ""

    def running_model_id(self) -> str:
        if not self.is_alive():
            return ""
        return str((self._model or {}).get("id") or "")

    def status_word(self) -> str:
        snap = self.snapshot()
        return str(snap.phase or snap.state).upper()

    def health_age_text(self) -> str:
        checked = self._health.checked_at
        if checked is None:
            return "not checked"
        return f"{max(0.0, self._clock() - checked):.0f} s ago"

    # --- run config ----------------------------------------------------
    def _write_run_config(
        self,
        model: dict[str, Any],
        model_id: str,
        tokenizer: Path | None = None,
        *,
        engine_log: bool = False,
    ) -> Path:
        model = dict(model)
        model.setdefault("id", model_id)
        # C13: apply the engine's gate notes before this config is written.
        try:
            rows = catalog_store.load_catalog(self.lab).rows
            gates.apply_gate_results(self.lab, rows=rows)
            for item in rows:
                if str(item.get("id") or "") == str(model.get("id") or ""):
                    model = dict(item)
                    model.setdefault("id", model_id)
                    break
        except Exception:  # noqa: BLE001 - a bad note never stops a start
            pass
        notes: list[str] = []
        config = runconfig.build_run_config(
            model,
            self.lab,
            preset=str(model.get("preset") or ""),
            notes=notes,
        )
        for note in notes:
            self._note_task(note)
        if tokenizer is not None:
            config["tokenizer"] = str(tokenizer)
        stem = runconfig.model_stem(model)
        if engine_log:
            config["log"] = str(
                catalog.run_logs_dir(self.lab) / f"{stem}.engine.log"
            )
        else:
            # No engine log means no file at all: the server writes the engine's
            # words nowhere and its run config says so.
            config.pop("log", None)
        config.setdefault("exe", str(self.lab.engine_file))
        config.setdefault("cwd", str(self.lab.dev_root))
        self.lab.run_dir.mkdir(parents=True, exist_ok=True)
        path = runconfig.run_config_path(self.lab, model)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(config, indent=2), encoding="utf-8")
        os.replace(temp, path)
        return path

    # --- display helpers ----------------------------------------------
    def started_text(self) -> str:
        if self._started_at is None:
            return "--"
        now = self._clock()
        seconds = max(0, int(now - self._started_at))
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}"

    def busy_elapsed_text(self) -> str:
        """How long the current start or stop has run, from its own clock."""
        start = self._starting
        if start is None and self._unloading:
            start = self._unload_at
        if start is None:
            start = self._started_at
        if start is None:
            return ""
        seconds = max(0, int(self._clock() - start))
        if seconds < 60:
            return f"{seconds} s"
        minutes, secs = divmod(seconds, 60)
        return f"{minutes}:{secs:02d}"

    def last_run_text(self) -> str:
        run = self._run_file or catalog.newest_run(self.lab)
        if run is None:
            return "--"
        try:
            stamp = datetime.fromtimestamp(run.stat().st_mtime).strftime("%d %b %H:%M:%S")
        except OSError:
            stamp = ""
        return f"{run.name}  {stamp}".strip()


# --------------------------------------------------------------------------
# One service for the live app (the shell mounts pages without arguments)
# --------------------------------------------------------------------------
_SERVICE: ServerService | None = None


def get_service(lab: catalog.LabPaths | None = None) -> ServerService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = ServerService(lab)
    return _SERVICE


def install_service(service: ServerService | None) -> None:
    """Replace the shared service; ``None`` builds a fresh one on next use."""
    global _SERVICE
    _SERVICE = service


def reset_service() -> None:
    install_service(None)


__all__ = [
    "FEED_LINES",
    "HEALTH_BUDGET_S",
    "Health",
    "PID_ALIVE_TTL_S",
    "PortHolder",
    "ServerService",
    "Snapshot",
    "START_POLICY",
    "STATE_WORD_ALIASES",
    "StartPolicy",
    "LINE_STALL_SECONDS",
    "UNLOAD_TIMEOUT_S",
    "crash_cause",
    "get_service",
    "http_get",
    "install_service",
    "memory_note",
    "model_need_gib",
    "phase_of",
    "port_holder",
    "port_is_open",
    "reset_service",
    "run_stage",
    "start_policy",
    "state_word",
]
