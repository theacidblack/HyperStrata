"""Build a Linux engine inside WSL, from the Windows lab.

NVIDIA does not cross-compile: ``nvcc`` on Windows emits Windows binaries only.
So the Linux target runs a real Linux toolchain inside WSL and the lab copies
the artifact back.  The UI word is ``linux (wsl)``; the copied file is an ELF,
never a renamed Windows binary.

Every refusal is one sentence, produced here and shown under the target row and
as the plan's blocker.  A test injects ``which`` and ``run``, so the suite never
starts WSL.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from .. import plan, platform

DEFAULT_DISTRO = "Ubuntu-24.04"
REMOTE_DIR = "~/src/hyperstrata"
UI_WORD = "linux (wsl)"
ARTIFACT_DIR = "build/dist/linux-x64"
# Anchored to the repository root for the build folders, and to a path
# component for caches.  A bare ``build*`` would also match
# ``hyperlab/services/build.py`` and break the copied lab.
EXCLUDES: tuple[str, ...] = (
    "/build/",
    "/build-*/",
    "/hyper-lab/",
    "/packs/",
    "__pycache__/",
    ".pytest_cache/",
    "/.git/",
    "*.gguf",
)

WSL_MISSING = (
    "needs WSL2 with a distribution that has CUDA 13.0: "
    "wsl --install -d Ubuntu-24.04"
)
DISTRO_MISSING = "no Linux distribution is installed: wsl --install -d Ubuntu-24.04"
NVCC_MISSING = (
    "the distribution has no CUDA toolkit: install cuda-toolkit-13-0 inside {distro}"
)
SYNC_FAILED = "the engine source did not reach {distro}; the source sync failed"
WINDOWS_FROM_LINUX = "a Windows engine cannot be built from Linux; use a Windows PC"

RunResult = tuple[int, str, str]
Run = Callable[[Sequence[str]], RunResult]
Which = Callable[[str], str | None]


def wsl_missing() -> str:
    return WSL_MISSING


def distro_missing() -> str:
    return DISTRO_MISSING


def nvcc_missing(distro: str = DEFAULT_DISTRO) -> str:
    return NVCC_MISSING.format(distro=distro)


def sync_failed(distro: str = DEFAULT_DISTRO) -> str:
    return SYNC_FAILED.format(distro=distro)


@dataclass(frozen=True)
class WslStatus:
    ok: bool
    sentence: str = ""
    wsl: str = ""
    distro: str = DEFAULT_DISTRO
    distros: tuple[str, ...] = ()
    nvcc: str = ""


@dataclass(frozen=True)
class LinuxResult:
    ok: bool
    message: str
    artifact: Path | None = None
    sha256: str = ""


def configured_distro(lab) -> str:
    """The wsl_distro setting, or the owner default."""
    path = Path(str(getattr(lab, "settings_file", "") or ""))
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        value = str(raw.get("wsl_distro") or "").strip()
    except (OSError, ValueError, AttributeError):
        value = ""
    return value or DEFAULT_DISTRO


def find_wsl(which: Which | None = None) -> str:
    lookup = which or shutil.which
    for name in ("wsl", "wsl.exe"):
        try:
            found = lookup(name)
        except Exception:  # noqa: BLE001 - a probe never raises
            found = None
        if found:
            return str(found)
    return ""


def _text(argv: Sequence[str]) -> RunResult:
    try:
        result = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - a probe never raises
        return -1, "", str(exc)
    return int(result.returncode or 0), result.stdout or "", result.stderr or ""


def list_distros(wsl: str, run: Run | None = None) -> tuple[str, ...]:
    runner = run or _text
    code, out, _err = runner([wsl, "-l", "-q"])
    if code != 0:
        return ()
    cleaned = out.replace("\x00", "")
    return tuple(line.strip() for line in cleaned.splitlines() if line.strip())


def wsl_bash(wsl: str, distro: str, script: str) -> list[str]:
    return [wsl, "-d", distro, "bash", "-lc", script]


def probe(
    distro: str = DEFAULT_DISTRO,
    *,
    which: Which | None = None,
    run: Run | None = None,
) -> WslStatus:
    """Is WSL, this distribution and nvcc inside it usable?"""
    wsl = find_wsl(which)
    if not wsl:
        return WslStatus(False, wsl_missing(), "", distro)
    distros = list_distros(wsl, run)
    if not distros or distro not in distros:
        return WslStatus(False, distro_missing(), wsl, distro, distros)
    runner = run or _text
    code, out, _err = runner(wsl_bash(wsl, distro, "command -v nvcc"))
    nvcc = out.replace("\x00", "").strip().splitlines()
    if code != 0 or not nvcc:
        return WslStatus(False, nvcc_missing(distro), wsl, distro, distros)
    return WslStatus(True, "", wsl, distro, distros, nvcc[0].strip())


def toolkit_for(
    distro: str,
    wsl: str,
    *,
    run: Run | None = None,
) -> plan.Toolkit | None:
    """The Linux CUDA toolkit, read from nvcc inside the distribution."""
    runner = run or _text
    code, out, _err = runner(wsl_bash(wsl, distro, "nvcc --version"))
    if code != 0:
        return None
    match = re.search(r"release\s+(\d+\.\d+)", out)
    version = match.group(1) if match else ""
    arches: list[int] = []
    code, listing, _err = runner(wsl_bash(wsl, distro, "nvcc --list-gpu-arch"))
    if code == 0:
        for line in listing.splitlines():
            found = re.search(r"sm_(\d+)", line)
            if found and int(found.group(1)) not in arches:
                arches.append(int(found.group(1)))
    if not version:
        return None
    return plan.Toolkit(version, "wsl", "nvcc", tuple(arches))


def linux_host(base: plan.Host, distro: str, status: WslStatus) -> plan.Host:
    """The host the plan reads for a Linux target: Linux toolkits only."""
    toolkits: tuple[plan.Toolkit, ...] = ()
    if status.ok:
        toolkit = toolkit_for(distro, status.wsl)
        if toolkit is not None:
            toolkits = (toolkit,)
    return replace(base, os="linux", toolkits=toolkits)


def explanation(target: str, host: str, status: WslStatus | None = None) -> str:
    """The one line under the target row, or empty when the target is usable."""
    value = str(target or "").strip().lower()
    native = "windows" if str(host or "").strip().lower().startswith("win") else "linux"
    if value == "linux" and native == "windows":
        if status is not None and not status.ok:
            return status.sentence
        return wsl_missing()
    if value == "windows" and native != "windows":
        return WINDOWS_FROM_LINUX
    return ""


def build_commands(
    wsl: str, distro: str, lanes: str, jobs: str
) -> list[list[str]]:
    """Configure then build, inside the distribution, in that order."""
    arch = str(lanes or "auto")
    configure = (
        f"cd {REMOTE_DIR} && cmake -S . -B build-hyper -G Ninja "
        f"-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON "
        f"-DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES={shlex.quote(arch)}"
    )
    build = (
        f"cd {REMOTE_DIR} && cmake --build build-hyper --target hyper "
        f"--parallel {shlex.quote(str(jobs or '2'))}"
    )
    return [wsl_bash(wsl, distro, configure), wsl_bash(wsl, distro, build)]


def cuda_family(current: plan.Plan) -> str:
    version = str(current.toolkit or "")
    major = version.split(".")[0]
    if major in ("12", "13"):
        return f"cuda{major}"
    bases = plan.arch_bases(current.arch)
    if any(base in plan.CUDA12_ONLY for base in bases):
        return "cuda12"
    return "cuda13"


def artifact_path(lab, current: plan.Plan) -> Path:
    root = Path(str(getattr(lab, "dev_root", "") or "."))
    name = platform.engine_name(platform.LINUX)
    return root / "build" / "dist" / "linux-x64" / cuda_family(current) / name


def lanes_row(current: plan.Plan) -> str:
    bases = plan.arch_bases(current.arch)
    lane = ";".join(str(item) for item in bases) if bases else (current.arch or "auto")
    cuda = current.toolkit or "auto"
    isa = current.isa or current.floor or "native"
    return (
        f"{cuda_family(current)}\t{lane}\tCUDA {cuda}\t{isa}\t"
        f"os=linux\tarch=x64"
    )


def sha_line(digest: str, name: str) -> str:
    return f"sha256  {digest}  {name}"


def wsl_path(path: str | Path) -> str:
    """A Windows path as WSL sees it: D:\\x -> /mnt/d/x."""
    text = Path(path).resolve().as_posix()
    if re.match(r"^[A-Za-z]:/", text):
        return f"/mnt/{text[0].lower()}/{text[3:]}"
    return text


def excluded(name: str) -> bool:
    """True when one source path is a build folder, a cache or a model file."""
    text = str(name).strip()
    while text.startswith("./"):
        text = text[2:]
    parts = [part for part in text.split("/") if part and part != "."]
    if not parts:
        return False
    root = parts[0]
    if root == "build" or root.startswith("build-"):
        return True
    if root in ("hyper-lab", "packs", ".git"):
        return True
    if any(part in ("__pycache__", ".pytest_cache") for part in parts):
        return True
    return any(part.endswith(".gguf") for part in parts)


def tar_bytes(source: str | Path) -> bytes:
    """The source tree as a tar stream, with the build and model folders out."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        archive.add(
            str(source),
            arcname=".",
            filter=lambda info: None if excluded(info.name) else info,
        )
    return buffer.getvalue()


def _stream(argv: Sequence[str], log: Callable[[str], None] | None) -> int:
    try:
        process = subprocess.Popen(
            list(argv),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        if log is not None:
            log(str(exc))
        return -1
    assert process.stdout is not None
    for line in process.stdout:
        if log is not None:
            log(line.rstrip("\r\n"))
    return int(process.wait())


def _stream_stdin(
    argv: Sequence[str],
    data: bytes,
    log: Callable[[str], None] | None,
) -> int:
    try:
        process = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        if log is not None:
            log(str(exc))
        return -1
    output, _err = process.communicate(data)
    if log is not None:
        for line in (output or b"").decode("utf-8", errors="replace").splitlines():
            log(line)
    return int(process.returncode or 0)


def _capture(argv: Sequence[str]) -> tuple[int, bytes]:
    try:
        result = subprocess.run(list(argv), capture_output=True, check=False)
    except OSError:
        return -1, b""
    return int(result.returncode or 0), result.stdout or b""


class LinuxBuilder:
    """Sync, configure, build and copy one Linux engine back."""

    def __init__(
        self,
        lab,
        settings,
        current: plan.Plan,
        *,
        distro: str = "",
        log: Callable[[str], None] | None = None,
        which: Which | None = None,
        run: Run | None = None,
        stream: Callable[[Sequence[str], Callable[[str], None] | None], int] = _stream,
        stream_stdin: Callable[
            [Sequence[str], bytes, Callable[[str], None] | None], int
        ] = _stream_stdin,
        capture: Callable[[Sequence[str]], tuple[int, bytes]] = _capture,
    ) -> None:
        self.lab = lab
        self.settings = settings
        self.current = current
        self.distro = distro or configured_distro(lab)
        self.log = log
        self.which = which
        self.run = run or _text
        self._stream = stream
        self._stream_stdin = stream_stdin
        self._capture = capture

    def run_build(self) -> LinuxResult:
        status = probe(self.distro, which=self.which, run=self.run)
        if not status.ok:
            return LinuxResult(False, status.sentence)
        source = Path(str(getattr(self.lab, "dev_root", "") or "."))
        if not self._sync(source, status):
            return LinuxResult(False, sync_failed(self.distro))
        jobs = str(self.settings.jobs or "2")
        for command in build_commands(status.wsl, self.distro, self.current.arch, jobs):
            if self._stream(command, self.log) != 0:
                return LinuxResult(
                    False, f"the Linux build failed inside {self.distro}"
                )
        target = artifact_path(self.lab, self.current)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return LinuxResult(False, f"the artifact folder was not made: {exc}")
        code, data = self._capture(
            [status.wsl, "-d", self.distro, "cat", f"{REMOTE_DIR}/build-hyper/hyper"]
        )
        if code != 0 or not data:
            return LinuxResult(False, "the Linux engine was not copied back")
        try:
            target.write_bytes(data)
            try:
                os.chmod(target, 0o755)
            except OSError:
                pass
        except OSError as exc:
            return LinuxResult(False, f"the Linux engine was not written: {exc}")
        digest = hashlib.sha256(data).hexdigest()
        self._write_lanes(target, digest)
        return LinuxResult(
            True,
            f"the Linux engine is at {platform.display_path(target)}",
            target,
            digest,
        )

    def _sync(self, source: Path, status: WslStatus) -> bool:
        code, out, _err = self.run(
            wsl_bash(status.wsl, self.distro, "command -v rsync")
        )
        if code == 0 and out.strip():
            excludes = " ".join(
                f"--exclude={shlex.quote(pattern)}" for pattern in EXCLUDES
            )
            script = (
                f"mkdir -p {REMOTE_DIR} && rsync -a --delete {excludes} "
                f"{shlex.quote(wsl_path(source))}/ {REMOTE_DIR}/"
            )
            if self._stream(wsl_bash(status.wsl, self.distro, script), self.log) == 0:
                return True
        try:
            data = tar_bytes(source)
        except (OSError, tarfile.TarError) as exc:
            if self.log is not None:
                self.log(str(exc))
            return False
        script = f"mkdir -p {REMOTE_DIR} && tar -xf - -C {REMOTE_DIR}"
        return (
            self._stream_stdin(
                wsl_bash(status.wsl, self.distro, script), data, self.log
            )
            == 0
        )

    def _write_lanes(self, target: Path, digest: str) -> None:
        text = "\n".join(
            (lanes_row(self.current), sha_line(digest, target.name))
        ) + "\n"
        try:
            (target.parent / "LANES.txt").write_text(text, encoding="utf-8")
        except OSError:
            pass


__all__ = [
    "ARTIFACT_DIR",
    "DEFAULT_DISTRO",
    "DISTRO_MISSING",
    "EXCLUDES",
    "LinuxBuilder",
    "LinuxResult",
    "NVCC_MISSING",
    "REMOTE_DIR",
    "SYNC_FAILED",
    "UI_WORD",
    "WINDOWS_FROM_LINUX",
    "WSL_MISSING",
    "WslStatus",
    "artifact_path",
    "build_commands",
    "configured_distro",
    "cuda_family",
    "distro_missing",
    "excluded",
    "explanation",
    "find_wsl",
    "lanes_row",
    "linux_host",
    "list_distros",
    "nvcc_missing",
    "probe",
    "sha_line",
    "sync_failed",
    "tar_bytes",
    "toolkit_for",
    "wsl_bash",
    "wsl_missing",
    "wsl_path",
]
