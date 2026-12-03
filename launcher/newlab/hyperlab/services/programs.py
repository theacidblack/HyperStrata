"""Probe the external programs the lab can call, one row each (X12).

Every probe returns a found path, a version when one is cheap and a reason in
plain words.  The cheap half (``which`` and ``is_file``) is all
:meth:`Programs.probe_all` does, so a page can paint a list on its first frame.
A version probe is opt-in and cached: a caller asks for one row, never a whole
grid, and a missing tool is a sentence, not an exception.

Ported from the places the archived PowerShell lab looked a tool up:
``tasks.ps1``, ``buildenv.ps1``, ``serverproc.ps1`` and ``platform.ps1``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import catalog, platform

Which = Callable[[str], str | None]
Exists = Callable[[str], bool]
VersionRunner = Callable[[list[str]], str]
Clock = Callable[[], float]


@dataclass(frozen=True)
class ProgramSpec:
    key: str
    label: str
    kind: str  # "command" or "file"
    names: tuple[str, ...] = ()
    relatives: tuple[str, ...] = ()
    version_args: tuple[str, ...] = ()
    hint: str = ""
    found_reason: str = "found on PATH"


PROGRAM_SPECS: tuple[ProgramSpec, ...] = (
    ProgramSpec(
        "cmake",
        "CMake",
        "command",
        ("cmake",),
        version_args=("--version",),
        hint="install CMake 3.24 or newer",
    ),
    ProgramSpec(
        "nvcc",
        "CUDA compiler",
        "command",
        ("nvcc",),
        version_args=("--version",),
        hint="install the NVIDIA CUDA Toolkit and open a new terminal",
    ),
    ProgramSpec(
        "nvidia-smi",
        "NVIDIA driver tool",
        "command",
        ("nvidia-smi",),
        version_args=("--query-gpu=name", "--format=csv,noheader"),
        hint="install the NVIDIA display driver",
    ),
    ProgramSpec(
        "vswhere",
        "Visual Studio locator",
        "command",
        ("vswhere",),
        hint="install Visual Studio 2022 Build Tools with the C++ workload",
    ),
    ProgramSpec(
        "ninja",
        "Ninja",
        "command",
        ("ninja",),
        version_args=("--version",),
        hint="install ninja, or put it in the private venv",
    ),
    ProgramSpec(
        "vcvars64",
        "VS x64 environment",
        "file",
        ("vcvars64.bat",),
        hint="install Visual Studio 2022 Build Tools with the C++ workload",
    ),
    ProgramSpec(
        "python",
        "Python",
        "file",
        ("python.exe", "python3", "python", "py"),
        version_args=("--version",),
        hint="install Python 3.11 or newer and add it to PATH",
    ),
    ProgramSpec(
        "strata_tokenizer",
        "Tokenizer builder",
        "file",
        relatives=("tools/strata_tokenizer.py", "tools/strata_tokenizer.py"),
        hint="run the lab from the dev tree; tools/strata_tokenizer.py is missing",
    ),
    ProgramSpec(
        "server",
        "Server",
        "file",
        relatives=("serve/server.py", "serve/server.py"),
        hint="run the lab from the dev tree; serve/server.py is missing",
    ),
    ProgramSpec(
        "hyper",
        "Engine",
        "file",
        relatives=(
            f"build/{platform.engine_name(platform.WINDOWS)}",
            f"build/{platform.engine_name(platform.LINUX)}",
        ),
        hint="build the engine on the Engine page",
    ),
    ProgramSpec(
        "hyper_vision",
        "Picture encoder",
        "file",
        relatives=(
            f"build/{platform.vision_name(platform.WINDOWS)}",
            f"build/{platform.vision_name(platform.LINUX)}",
        ),
        hint="build the pictures target on the Engine page",
    ),
    ProgramSpec(
        "clip",
        "Clipboard tool",
        "command",
        ("clip", "clip.exe"),
        hint="the clipboard tool was not found on PATH",
    ),
)

PROGRAM_KEYS: tuple[str, ...] = tuple(spec.key for spec in PROGRAM_SPECS)
_BY_KEY = {spec.key: spec for spec in PROGRAM_SPECS}


@dataclass(frozen=True)
class ProgramResult:
    key: str
    label: str
    path: str
    version: str
    ok: bool
    reason: str

    @property
    def text(self) -> str:
        if not self.ok:
            return self.reason
        if self.version:
            return f"{self.version}   {self.path}"
        return self.path


def _run_version(argv: list[str]) -> str:
    """One cheap version call, with a short ceiling; failure is an empty string."""
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except Exception:  # noqa: BLE001 - a probe may never stop a page
        return ""
    text = (result.stdout or result.stderr or "").strip()
    return text.splitlines()[0].strip() if text else ""


def _vs_installer_hint() -> str:
    root = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles") or ""
    if not root:
        return ""
    return str(Path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")


class Programs:
    """One cached probe table.  Nothing here starts a long process."""

    def __init__(
        self,
        lab: catalog.LabPaths | None = None,
        *,
        which: Which | None = None,
        exists: Exists | None = None,
        version_runner: VersionRunner | None = None,
        clock: Clock = time.monotonic,
        ttl: float = 60.0,
        env: dict[str, str] | None = None,
        python_name: str | None = None,
    ) -> None:
        self.lab = lab or catalog.paths()
        self._which = which or shutil.which
        self._exists = exists or (lambda path: Path(path).is_file())
        self._version = version_runner or _run_version
        self._clock = clock
        self._ttl = max(0.0, float(ttl))
        self._env = dict(env if env is not None else os.environ)
        self._python_name = python_name
        self._cache: dict[str, tuple[float, ProgramResult]] = {}

    # --- public --------------------------------------------------------
    def specs(self) -> tuple[ProgramSpec, ...]:
        return PROGRAM_SPECS

    def probe_all(self, *, with_version: bool = False) -> list[ProgramResult]:
        """Every row, in table order.  No version call unless asked for one."""
        return [self.probe(spec.key, with_version=with_version) for spec in PROGRAM_SPECS]

    def probe(self, key: str, *, with_version: bool = False) -> ProgramResult:
        spec = _BY_KEY.get(key)
        if spec is None:
            return ProgramResult(key, key, "", "", False, f"unknown program {key}")
        cached = self._cache.get(key)
        now = self._clock()
        if cached is not None and now - cached[0] < self._ttl:
            if not with_version or cached[1].version:
                return cached[1]
        result = self._probe_spec(spec, with_version=with_version)
        self._cache[key] = (now, result)
        return result

    def version_of(self, key: str) -> str:
        return self.probe(key, with_version=True).version

    def clear(self) -> None:
        self._cache.clear()

    # --- probing -------------------------------------------------------
    def _probe_spec(self, spec: ProgramSpec, *, with_version: bool) -> ProgramResult:
        path, where = self._find(spec)
        if not path:
            return ProgramResult(spec.key, spec.label, "", "", False, self._missing(spec))
        version = ""
        if with_version and spec.version_args:
            version = self._version([path, *spec.version_args])
        reason = where or spec.found_reason
        return ProgramResult(spec.key, spec.label, path, version, True, reason)

    def _missing(self, spec: ProgramSpec) -> str:
        hint = spec.hint or "install it and open the lab again"
        return f"not found; {hint}"

    def _find(self, spec: ProgramSpec) -> tuple[str, str]:
        if spec.key == "hyper":
            engine = Path(str(self.lab.engine_file))
            if self._exists(str(engine)):
                return str(engine), "in the build folder"
        if spec.kind == "command":
            for name in spec.names:
                found = self._which(name)
                if found and self._exists(found):
                    return found, spec.found_reason
            if spec.key == "vswhere":
                candidate = _vs_installer_hint()
                if candidate and self._exists(candidate):
                    return candidate, "found through the Visual Studio installer"
            if spec.key == "clip" and platform.is_windows():
                system = self._env.get("SystemRoot") or self._env.get("windir") or ""
                if system:
                    candidate = str(Path(system) / "System32" / "clip.exe")
                    if self._exists(candidate):
                        return candidate, "in the Windows folder"
            if spec.key == "vcvars64":
                candidate = self._find_vcvars()
                if candidate:
                    return candidate, "found through Visual Studio"
            return "", ""
        # A file in the tree, or one of the known names.
        for relative in spec.relatives:
            candidate = Path(self.lab.dev_root) / relative
            if self._exists(str(candidate)):
                return str(candidate), "in the dev tree"
        if spec.key == "python":
            candidate = self._find_python()
            if candidate:
                return candidate, "the interpreter the lab runs"
        for name in spec.names:
            found = self._which(name)
            if found and self._exists(found):
                return found, spec.found_reason
        if spec.key == "vcvars64":
            candidate = self._find_vcvars()
            if candidate:
                return candidate, "found through Visual Studio"
        return "", ""

    def _find_python(self) -> str:
        if self._python_name and self._exists(self._python_name):
            return self._python_name
        venv = platform.venv_dir()
        names = (
            venv / "Scripts" / "python.exe",
            venv / "bin" / "python",
            Path(sys.executable),
        )
        for candidate in names:
            if self._exists(str(candidate)):
                return str(candidate)
        return ""

    def _find_vcvars(self) -> str:
        roots: list[Path] = []
        for key in ("VSINSTALLDIR", "ProgramFiles", "ProgramFiles(x86)"):
            value = self._env.get(key)
            if value:
                roots.append(Path(value))
        for root in roots:
            direct = root / "Microsoft Visual Studio" / "2022"
            try:
                if not direct.is_dir():
                    continue
                editions = sorted(direct.iterdir())
            except OSError:
                continue
            for edition in editions:
                candidate = (
                    edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                )
                if self._exists(str(candidate)):
                    return str(candidate)
        return ""


_SERVICE: Programs | None = None


def get_service(lab: catalog.LabPaths | None = None) -> Programs:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = Programs(lab)
    return _SERVICE


def install_service(service: Programs | None) -> None:
    global _SERVICE
    _SERVICE = service


def reset_service() -> None:
    install_service(None)


__all__ = [
    "PROGRAM_KEYS",
    "PROGRAM_SPECS",
    "ProgramResult",
    "ProgramSpec",
    "Programs",
    "get_service",
    "install_service",
    "reset_service",
]
