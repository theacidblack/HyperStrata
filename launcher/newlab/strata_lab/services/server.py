"""Server lifecycle: start, stop, restart, health, port holders.

The page never runs a shell command by hand.  Every process comes from the
injected ``process_factory``; the default one starts ``serve/server.py`` with
the run config written for the selected model.  Tests pass a fake factory, a
fake HTTP getter and a fake port probe, so no engine and no server ever start.

Nothing in this module touches a process another program owns: a port held by
a foreign process is refused with its name and pid, never stopped.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

from .. import catalog, plan
from ..actions import ActionResult

HEALTH_BUDGET_S = 1.5
STARTUP_GRACE_S = 45.0
HTTP_TIMEOUT_S = HEALTH_BUDGET_S

PortProbe = Callable[[int], bool]
HolderLookup = Callable[[int], "PortHolder | None"]
HttpGet = Callable[[str, float], tuple[int, str]]


# --------------------------------------------------------------------------
# Small value types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PortHolder:
    port: int
    name: str
    pid: int
    command: str = ""

    def sentence(self) -> str:
        name = self.name or "another program"
        return f"port {self.port} is held by {name} (pid {self.pid}); the lab will not stop it"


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

    def __init__(self, argv: list[str], cwd: str | None, log_path: Path | None) -> None:
        self._log = None
        kwargs: dict[str, Any] = {"cwd": cwd}
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = log_path.open("ab")
            kwargs["stdout"] = self._log
            kwargs["stderr"] = subprocess.STDOUT
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            self._popen = subprocess.Popen(argv, **kwargs)
        except Exception:
            if self._log is not None:
                self._log.close()
            raise
        self.pid = int(self._popen.pid)

    def poll(self) -> int | None:
        return self._popen.poll()

    def terminate(self) -> None:
        _end_tree(self._popen)

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self._popen.wait(timeout=timeout)
        finally:
            if self._log is not None and self._popen.poll() is not None:
                self._log.close()

    def kill(self) -> None:
        try:
            self._popen.kill()
        except Exception:  # noqa: BLE001 - a dead child is already gone
            pass


def _end_tree(popen: subprocess.Popen) -> None:
    """End one child and its own children; never another program's process."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(popen.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(popen.pid), 15)
            except OSError:
                popen.terminate()
    except Exception:  # noqa: BLE001 - fall back to the child alone
        try:
            popen.terminate()
        except Exception:  # noqa: BLE001
            pass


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
        if os.name == "nt":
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
    return PortHolder(port, name or f"pid {pid}", pid, command)


def _holder_posix(port: int) -> PortHolder | None:
    out = _run_text(["ss", "-lptn", f"sport = :{port}"])
    for line in out.splitlines():
        marker = "pid="
        if marker not in line:
            continue
        tail = line.split(marker, 1)[1]
        pid_text = tail.split(",", 1)[0]
        name = tail.split("users:((", 1)[-1].split(",", 1)[0].strip('"')
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        return PortHolder(port, name or f"pid {pid}", pid)
    return PortHolder(port, "another program", 0)


def _run_text(argv: list[str]) -> str:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=4, check=False)
    except Exception:  # noqa: BLE001 - the holder is unknown, not fatal
        return ""
    return result.stdout or ""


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
    ) -> None:
        self.lab = lab or catalog.paths()
        self._factory = process_factory or SubprocessProcess
        self._http = http or http_get
        self._probe = probe or port_is_open
        self._holder = holder or port_holder
        self._clock = clock
        self._python = python or sys.executable
        self._process: ProcessHandle | None = None
        self._model: dict[str, Any] | None = None
        self._run_file: Path | None = None
        self._started_at: float | None = None
        self._health = Health("stopped", "no server is running")
        self._last_error = ""
        self._holder_seen: PortHolder | None = None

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

    def log_path(self) -> Path | None:
        if self._run_file is not None:
            return self.lab.logs_dir / f"{self._run_file.stem}.log"
        model_id = str((self._model or {}).get("id") or "")
        return self.lab.logs_dir / f"{model_id}.log" if model_id else None

    # --- models --------------------------------------------------------
    def models(self) -> list[dict[str, Any]]:
        for path in (self.lab.runtime_models_file, self.lab.models_file):
            try:
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception:  # noqa: BLE001 - a missing file is an empty list
                continue
            rows = raw.get("models") if isinstance(raw, dict) else None
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
        return []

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
    def is_alive(self) -> bool:
        if self._process is None:
            return False
        code = self._process.poll()
        if code is None:
            return True
        self._last_error = self._crash_line(code)
        self._health = Health("failed", self._last_error)
        self._process = None
        return False

    def _crash_line(self, code: int | None) -> str:
        log = self.log_path()
        if log is not None:
            for line in reversed(catalog.tail_text(log, max_lines=40).splitlines()):
                if line.strip():
                    return f"the server exited (code {code}); last line: {line.strip()}"
        return f"the server exited (code {code})"

    def start(self, model: dict[str, Any] | None = None) -> ActionResult:
        if self.is_alive():
            return ActionResult(False, f"a server is already running (pid {self._process.pid})")
        if model is None:
            model = self.select_model()
        if not model:
            return ActionResult(False, "no model is selected; add one on the Models page first")
        model = dict(model)
        model_id = str(model.get("id") or model.get("name") or "model")
        port = int(model.get("port") or 8080)
        if self._probe(port):
            holder = self._holder(port)
            self._holder_seen = holder
            self._health = Health("failed", holder.sentence() if holder else
                                  f"port {port} is in use; the lab will not stop it")
            return ActionResult(False, self._health.detail, data=holder)
        run_file = self._write_run_config(model, model_id)
        server = self.lab.dev_root / "serve" / "server.py"
        if not server.is_file():
            return ActionResult(False, f"the server script is missing: {server}")
        log = self.lab.logs_dir / f"{model_id}.log"
        argv = [
            self._python,
            str(Path("serve") / "server.py"),
            "--engine",
            "strata",
            "--config",
            str(run_file),
        ]
        try:
            process = self._factory(argv, str(self.lab.dev_root), log)
        except Exception as exc:  # noqa: BLE001 - report, never raise into a key
            return ActionResult(False, f"the server did not start: {exc}")
        self._process = process
        self._model = model
        self._run_file = run_file
        self._started_at = self._clock()
        self._last_error = ""
        self._holder_seen = None
        self._health = Health(
            "starting", "waiting for the server", checked_at=self._clock()
        )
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

    def stop(self) -> ActionResult:
        if not self.is_alive():
            self._process = None
            self._health = Health("stopped", "no server is running")
            return ActionResult(False, "no server is running")
        process = self._process
        assert process is not None
        pid = process.pid
        try:
            process.terminate()
            process.wait(timeout=10)
        except Exception as exc:  # noqa: BLE001 - a stubborn child is killed
            try:
                process.kill()
            except Exception:  # noqa: BLE001
                return ActionResult(False, f"the server (pid {pid}) did not stop: {exc}")
        self._process = None
        self._health = Health("stopped", "the server was stopped")
        return ActionResult(True, f"stopped the server (pid {pid})")

    def restart(self) -> ActionResult:
        model = self._model or self.select_model()
        if self.is_alive():
            stopped = self.stop()
            if not stopped.ok:
                return stopped
        if model is None:
            return ActionResult(False, "no model is selected; add one on the Models page first")
        return self.start(model)

    # --- health --------------------------------------------------------
    def check_health(self) -> Health:
        now = self._clock()
        if not self.is_alive():
            if not self._last_error:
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
        alive = self.is_alive()
        state = self._health.state
        if not alive:
            state = "failed" if self._last_error else "stopped"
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
        )

    def status_word(self) -> str:
        return self.snapshot().state.upper()

    def health_age_text(self) -> str:
        checked = self._health.checked_at
        if checked is None:
            return "not checked"
        return f"{max(0.0, self._clock() - checked):.0f} s ago"

    # --- run config ----------------------------------------------------
    def _write_run_config(self, model: dict[str, Any], model_id: str) -> Path:
        model = dict(model)
        model.setdefault("id", model_id)
        model.setdefault("log", str(self.lab.logs_dir / f"{model_id}.engine.log"))
        model.setdefault("exe", str(self.lab.engine_file))
        model.setdefault("cwd", str(self.lab.dev_root))
        draft = model.get("draft")
        config = plan.run_config(
            model,
            model.get("ctx") or 131072,
            model.get("kv") or "q4_0",
            model.get("threads") or 6,
            model.get("batch") or 1024,
            draft=False if draft is False else None,
            mmproj=model.get("mmproj") or None,
            extra=model.get("extra") or None,
        )
        self.lab.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.lab.run_dir / f"{model_id}.json"
        temp = path.with_suffix(".json.tmp")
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
    "HEALTH_BUDGET_S",
    "Health",
    "PortHolder",
    "ServerService",
    "Snapshot",
    "get_service",
    "http_get",
    "install_service",
    "port_holder",
    "port_is_open",
    "reset_service",
]
