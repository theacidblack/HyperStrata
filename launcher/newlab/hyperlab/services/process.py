"""Start one subprocess and stream its output, line by line.

The page calls :meth:`Runner.run` for a command that finishes (configure,
build) and :meth:`Runner.start` for the engine, which stays alive until
:meth:`Runner.stop`.  ``FakeRunner`` uses the same surface, keyed by command,
so tests never start a real process.

A callback receives one line without its trailing newline.  stderr is merged
into stdout so the log reads in the order the compiler printed it.
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from typing import Callable, Mapping, Sequence

from .. import platform

LineCallback = Callable[[str], None]
Command = Sequence[str]

# After the child exits, keep reading for this long before deciding that a
# grandchild still holds the pipe.  Long enough to flush a slow compiler line;
# far shorter than the minutes MSBuild's reused nodes hold it.
PIPE_GRACE_SECONDS = 1.0
_POLL_SECONDS = 0.1


def _key(command: Command | str) -> str:
    if isinstance(command, str):
        return command
    return " ".join(str(part) for part in command)


def _split_response(value: object) -> tuple[list[str], int]:
    """Accept a line list, a (lines, code) pair or a dict from a test."""
    if isinstance(value, dict):
        lines = value.get("lines", value.get("output", []))
        code = value.get("code", value.get("returncode", 0))
        return [str(line) for line in lines], int(code)
    if isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(
        value[1], int
    ):
        return [str(line) for line in value[0]], int(value[1])
    if isinstance(value, (tuple, list)):
        return [str(line) for line in value], 0
    if isinstance(value, int):
        return [], value
    return [str(value)], 0


def _drain(process, on_line: LineCallback | None, grace: float = PIPE_GRACE_SECONDS) -> None:
    """Stream stdout line by line, and stop soon after the process exits.

    A grandchild can inherit the pipe and keep it open long after the job is
    done: MSBuild's node reuse left the Build screen at 79% for 22 minutes
    (owner report 2026-12-02).  So the exit code, not the EOF, decides.  Once
    the process has exited, keep reading until the pipe goes quiet for
    ``grace`` seconds and then leave the reader thread to wind down.
    """
    stream = process.stdout
    if stream is None:
        return
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        try:
            for line in stream:
                lines.put(line)
        except (OSError, ValueError):  # a closed pipe at shutdown is not a crash
            pass
        finally:
            lines.put(None)

    threading.Thread(target=pump, daemon=True, name="pipe-reader").start()
    quiet_since: float | None = None
    while True:
        if quiet_since is None and process.poll() is not None:
            quiet_since = time.monotonic()
        wait = _POLL_SECONDS if quiet_since is None else grace
        try:
            line = lines.get(timeout=wait)
        except queue.Empty:
            if quiet_since is not None and time.monotonic() - quiet_since >= grace:
                return
            if quiet_since is None and process.poll() is not None:
                quiet_since = time.monotonic()
            continue
        if line is None:
            return
        quiet_since = None
        if on_line is not None:
            on_line(line.rstrip("\r\n"))


class Runner:
    """A real subprocess runner."""

    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding
        self.process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self.exit_code: int | None = None
        # A build step can be stopped from the UI thread while ``run`` waits
        # in this one.  The flag survives the ended child so the caller can
        # say "cancelled" instead of "failed".
        self._cancel = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def clear_cancel(self) -> None:
        self._cancel.clear()

    def cancel(self) -> None:
        """Stop the step that is running now; a no-op when none is.

        The child owns a process group, so the compiler children go with it.
        ``run`` then returns the child's exit code and the build reports a
        cancellation, not a failure.
        """
        self._cancel.set()
        process = self.process
        if process is not None and process.poll() is None:
            platform.end_process_tree(process)

    def run(
        self,
        command: Command,
        on_line: LineCallback | None = None,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Run to completion, stream every line, and return the exit code.

        The child gets its own process group, as a started server does.  Without
        it a build shares the lab's console group, and one Ctrl+C in that window
        kills cmake or MSBuild halfway: the 2026-12-02 build died at configure
        with 3221225786 (STATUS_CONTROL_C_EXIT) for exactly that reason.
        """
        process = subprocess.Popen(
            [str(part) for part in command],
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding=self.encoding,
            errors="replace",
            bufsize=1,
            **platform.process_group_kwargs(),
        )
        self.process = process
        try:
            _drain(process, on_line)
            return process.wait()
        finally:
            self.process = None

    def start(
        self,
        command: Command,
        on_line: LineCallback | None = None,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Start a long-running process and stream it in a background thread."""
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("a process is already running")
        grouped = dict(platform.process_group_kwargs())
        process = subprocess.Popen(
            [str(part) for part in command],
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding=self.encoding,
            errors="replace",
            bufsize=1,
            **grouped,
        )
        self.process = process
        self.exit_code = None

        def pump() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                if on_line is not None:
                    on_line(line.rstrip("\r\n"))
            self.exit_code = process.wait()

        self._thread = threading.Thread(target=pump, daemon=True)
        self._thread.start()
        return process.pid

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self, timeout: float = 5.0) -> int:
        """End the live process tree, then kill it if it ignores the first ask.

        The child owns a process group (see :func:`platform.process_group_kwargs`),
        so a build's compiler children and a server's engine child fall with it.
        The legacy lab stopped the whole tree on both hosts; a direct
        ``terminate()`` left the grandchildren running on both.
        """
        process = self.process
        if process is None or process.poll() is not None:
            self.process = None
            return self.exit_code if self.exit_code is not None else 0
        platform.end_process_tree(process)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            platform.end_process_tree(process, force=True)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = self.exit_code if self.exit_code is not None else -1
        self.process = None
        self.exit_code = code
        return code


class _FakeProcess:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid


class FakeRunner:
    """A runner keyed by command; it starts nothing and records every call."""

    def __init__(self, responses: Mapping[object, object] | None = None) -> None:
        self.responses = {
            _key(command): value for command, value in (responses or {}).items()
        }
        self.calls: list[tuple[tuple[str, ...], str | None]] = []
        self.running = False
        self.stopped = False
        self.exit_code: int | None = None
        self._process: _FakeProcess | None = None
        self._cancel = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def clear_cancel(self) -> None:
        self._cancel.clear()

    def cancel(self) -> None:
        self._cancel.set()

    def _reply(self, command: Command) -> tuple[list[str], int]:
        value = self.responses.get(_key(command))
        if value is None:
            return [], 0
        return _split_response(value)

    def run(
        self,
        command: Command,
        on_line: LineCallback | None = None,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        self.calls.append((tuple(str(part) for part in command), str(cwd) if cwd else None))
        lines, code = self._reply(command)
        for line in lines:
            if on_line is not None:
                on_line(line)
        self.exit_code = code
        return code

    def start(
        self,
        command: Command,
        on_line: LineCallback | None = None,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        self.calls.append((tuple(str(part) for part in command), str(cwd) if cwd else None))
        lines, _code = self._reply(command)
        for line in lines:
            if on_line is not None:
                on_line(line)
        self.running = True
        self.stopped = False
        self._process = _FakeProcess()
        return self._process.pid

    def stop(self, timeout: float = 5.0) -> int:
        self.running = False
        self.stopped = True
        self._process = None
        self.exit_code = 0
        return 0


__all__ = ["FakeRunner", "LineCallback", "Runner"]
