"""The private Python task (X04): venv, requirements, import check.

The lab keeps its own Python in ``<lab home>/venv`` so nothing is added to the
Python installed on the PC.  A stamp file holds the SHA-256 of
``requirements.txt``: when the stamp matches, the task is already current and
does not run at all.  Every line a command prints is streamed to the caller;
the exact line that failed is kept on the result.

Ported from ``legacy/lab/python.ps1:Start-LabVenvTask``.  The runner is
injectable, so a test never starts Python and never touches the network.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import catalog, platform

LineCallback = Callable[[str], None]
_Runner = Any

STAGE_NAMES: tuple[str, ...] = ("venv", "pip", "requirements", "imports")
IMPORT_MODULES: tuple[str, ...] = ("textual", "rich")


@dataclass(frozen=True)
class VenvPaths:
    venv_dir: Path
    python: Path
    stamp: Path
    requirements: Path
    server_requirements: Path

    @property
    def windows(self) -> bool:
        return self.python.name.lower().startswith("python.exe")


@dataclass(frozen=True)
class VenvState:
    ready: bool
    reason: str
    paths: VenvPaths
    wanted_hash: str = ""
    stamp_hash: str = ""


@dataclass(frozen=True)
class VenvStep:
    name: str
    command: tuple[str, ...]
    code: int
    ok: bool
    lines: tuple[str, ...] = ()
    failing_line: str = ""


@dataclass(frozen=True)
class VenvResult:
    ok: bool
    steps: tuple[VenvStep, ...] = ()
    failing_line: str = ""
    reason: str = ""
    ran: bool = False
    state: VenvState | None = None


def _root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    # services/venv_task.py -> hyperlab/services -> hyperlab -> newlab
    return Path(__file__).resolve().parents[2]


def venv_paths(
    lab: catalog.LabPaths | None = None,
    root: str | Path | None = None,
    *,
    windows: bool | None = None,
    venv: str | Path | None = None,
) -> VenvPaths:
    lab = lab or catalog.paths()
    base = _root(root)
    is_windows = platform.is_windows() if windows is None else bool(windows)
    host = platform.WINDOWS if is_windows else platform.LINUX
    # The entry scripts create exactly this folder; a second guess would make
    # the lab repair a venv nobody runs.  A caller may pass one for a test.
    folder = Path(venv) if venv is not None else platform.venv_dir(host)
    python = platform.venv_python(folder, host)
    return VenvPaths(
        venv_dir=folder,
        python=python,
        stamp=folder / "hyper-requirements.txt",
        requirements=base / "requirements.txt",
        server_requirements=base.parent.parent / "requirements.txt",
    )


def requirements_hash(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def venv_state(
    lab: catalog.LabPaths | None = None,
    root: str | Path | None = None,
    *,
    windows: bool | None = None,
    venv: str | Path | None = None,
) -> VenvState:
    paths = venv_paths(lab, root, windows=windows, venv=venv)
    wanted = requirements_hash(paths.requirements)
    if not paths.python.is_file():
        return VenvState(False, "the private venv is not there", paths, wanted)
    if not wanted:
        return VenvState(
            False,
            f"requirements.txt is missing from the tree: {paths.requirements}",
            paths,
            wanted,
        )
    try:
        stamp = paths.stamp.read_text(encoding="ascii").strip()
    except OSError:
        return VenvState(
            False, "the venv has no stamp; requirements.txt is not installed", paths, wanted
        )
    if stamp != wanted:
        return VenvState(
            False, "requirements.txt changed since the venv was built", paths, wanted, stamp
        )
    return VenvState(True, "the private venv is already current", paths, wanted, stamp)


def _failing_line(lines: tuple[str, ...]) -> str:
    for line in reversed(lines):
        if re.search(r"(?i)\berror\b|fatal|no module|could not|failed|exception", line):
            return line.strip()
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return ""


class VenvTask:
    """Create the venv, install requirements, prove the imports.  One job."""

    def __init__(
        self,
        lab: catalog.LabPaths | None = None,
        root: str | Path | None = None,
        *,
        runner: _Runner | None = None,
        system_python: str | None = None,
        on_line: LineCallback | None = None,
        windows: bool | None = None,
        venv: str | Path | None = None,
    ) -> None:
        self.lab = lab or catalog.paths()
        self.root = _root(root)
        self._windows = windows
        self._venv = Path(venv) if venv is not None else None
        self.paths = venv_paths(self.lab, self.root, windows=windows, venv=self._venv)
        self._runner = runner
        self._system_python = system_python or sys.executable or "python"
        self._on_line = on_line

    # --- state ---------------------------------------------------------
    def state(self) -> VenvState:
        return venv_state(self.lab, self.root, windows=self._windows, venv=self._venv)

    def commands(self) -> dict[str, tuple[str, ...]]:
        py = str(self.paths.python)
        reqs: list[str] = []
        for path in (self.paths.server_requirements, self.paths.requirements):
            if path.is_file():
                reqs.extend(("-r", str(path)))
        return {
            "venv": (
                str(self._system_python),
                "-m",
                "venv",
                "--system-site-packages",
                str(self.paths.venv_dir),
            ),
            "pip": (
                py,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--upgrade",
                "pip",
            ),
            "requirements": (
                py,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                *reqs,
            ),
            "imports": (py, "-c", f"import {', '.join(IMPORT_MODULES)}"),
        }

    # --- run -----------------------------------------------------------
    def run(self, on_line: LineCallback | None = None) -> VenvResult:
        state = self.state()
        if state.ready:
            return VenvResult(
                True,
                reason=state.reason,
                ran=False,
                state=state,
            )
        callback = on_line or self._on_line
        if not self.paths.requirements.is_file():
            return VenvResult(
                False,
                failing_line=str(self.paths.requirements),
                reason=f"requirements.txt is missing from the tree: {self.paths.requirements}",
                state=state,
            )
        if self._runner is None:
            return VenvResult(
                False,
                reason="no runner is installed, so nothing was started",
                state=state,
            )
        commands = self.commands()
        steps: list[VenvStep] = []
        failed: VenvStep | None = None

        for name in STAGE_NAMES:
            command = commands[name]
            if name == "venv" and self.paths.python.is_file():
                steps.append(
                    VenvStep(name, command, 0, True, ("the venv is already there",), "")
                )
                continue
            lines: list[str] = []

            def relay(line: str, sink: list[str] = lines) -> None:
                sink.append(line)
                if callback is not None:
                    callback(line)

            try:
                code = int(
                    self._runner.run(
                        command,
                        on_line=relay,
                        cwd=str(self.root),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a failed command is a result
                line = f"{type(exc).__name__}: {exc}"
                steps.append(VenvStep(name, command, -1, False, (line,), line))
                failed = steps[-1]
                break
            body = tuple(lines)
            step = VenvStep(
                name,
                command,
                code,
                code == 0,
                body,
                "" if code == 0 else _failing_line(body),
            )
            steps.append(step)
            if code != 0:
                failed = step
                break

        if failed is not None:
            reason = f"the {failed.name} stage failed"
            return VenvResult(
                False,
                tuple(steps),
                failed.failing_line,
                reason,
                True,
                state,
            )
        try:
            self.paths.stamp.parent.mkdir(parents=True, exist_ok=True)
            self.paths.stamp.write_text(
                requirements_hash(self.paths.requirements), encoding="ascii"
            )
        except OSError as exc:
            return VenvResult(
                False,
                tuple(steps),
                "",
                f"the venv stamp was not written: {exc}",
                True,
                state,
            )
        return VenvResult(
            True,
            tuple(steps),
            reason="the private venv is ready",
            ran=True,
            state=self.state(),
        )


__all__ = [
    "IMPORT_MODULES",
    "STAGE_NAMES",
    "VenvPaths",
    "VenvResult",
    "VenvState",
    "VenvStep",
    "VenvTask",
    "requirements_hash",
    "venv_paths",
    "venv_state",
]
