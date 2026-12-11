"""Run one build the way the legacy lab did.

Everything here goes through the injectable :class:`Runner`: the C++
environment, the configure and build commands, and the optional pictures
stage.  A test hands in ``FakeRunner`` and no real process starts.

The environment is the legacy ``Start-CmakeTask`` shell in Python form:

* ``CL`` is cleared, because a stale value makes cl.exe fail with C1004;
* the lab's private venv goes at the end of ``PATH``, so a tool the user
  installed still wins;
* on Windows ``vcvars64.bat`` is called and its environment is captured, so
  MSBuild and Ninja both see cl.exe and the Windows SDK;
* Ninja must be on ``PATH``; its own folder is put in front when it was found
  outside ``PATH``;
* on Linux and macOS there is no vcvars and the environment passes through.

Only the engine folder is read by the configure and build.  When the compile
succeeds the binary is then installed the way ``tasks.ps1:1333-1343`` did it:
the present engine is backed up, the new one is copied over
``dev/build/<engine>``, the copy is hashed, and the engine row is recorded.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .. import brand, plan, platform
from . import build_config, engines, update

LineCallback = Callable[[str], None]

# buildenv.ps1: Copy-EngineSideDlls.  One pattern covers cublas64_*.dll and
# cublasLt64_*.dll on Windows, and both shared objects on Linux.
DLL_PATTERNS_WINDOWS: tuple[str, ...] = ("cublas*64_*.dll",)
DLL_PATTERNS_POSIX: tuple[str, ...] = ("libcublas.so*", "libcublasLt.so*")


@dataclass
class EnvResult:
    env: dict[str, str]
    lines: tuple[str, ...] = ()
    blocked: str = ""


@dataclass(frozen=True)
class FolderReport:
    path: str
    name: str
    exists: bool
    size_mb: int
    has_cache: bool

    @property
    def sentence(self) -> str:
        if not self.exists:
            return f"{self.name} does not exist."
        cache = "CMakeCache.txt is present." if self.has_cache else (
            "CMakeCache.txt is missing."
        )
        return f"{self.name} holds {self.size_mb} MB. {cache}"


@dataclass(frozen=True)
class BuildOutcome:
    ok: bool
    stage: str
    code: int
    copied: tuple[str, ...] = ()
    warning: str = ""
    blocked: str = ""
    env_lines: tuple[str, ...] = field(default_factory=tuple)
    installed: str = ""
    cancelled: bool = False


@dataclass(frozen=True)
class InstallResult:
    """What became of the binary a build wrote.

    ``found`` is False when the build reported success but wrote no engine
    file; that is a warning, not a failed build (a forced rebuild of one stale
    object can still leave the older binary in place).  ``ok`` is False only
    when the file exists and could not be installed, which the user must see.
    """

    ok: bool
    found: bool
    path: str
    message: str


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
def build_folder(lab, current: plan.Plan) -> Path:
    """The build folder as an absolute path; ``plan`` keeps it relative."""
    folder = Path(current.build_dir)
    if folder.is_absolute():
        return folder
    return Path(lab.dev_root) / folder


def _head_sha(dev_root) -> str:
    """The commit the next binary would name, or '' when git cannot say."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=9", "HEAD"],
            cwd=str(dev_root), capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def head_serial(lab) -> str:
    """The commit the next binary names, for the build hero."""
    return _head_sha(getattr(lab, "dev_root", ""))


def _stamp_current(lab, current: plan.Plan) -> bool:
    """True when the folder's stamp header already names HEAD and today (UTC).

    The stamp is date+commit (d6a930a9a), so this is exact: a match proves a
    configure now would rewrite the header byte-for-byte, i.e. change nothing.
    A dirty tree is still safe: CMake reconfigures itself inside ``--build``
    when a CMake file changed, and the stamp it writes is the same string.
    """
    header = build_folder(lab, current) / "generated" / "hyper_build_stamp.hpp"
    try:
        text = header.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    match = re.search(r'HYPER_BUILD_ID "([^"]+)"', text)
    sha = _head_sha(lab.dev_root)
    if not match or not sha:
        return False
    stamp_date, _, stamp_sha = match.group(1).partition("+")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return stamp_date == today and stamp_sha == sha


def configure_needed(lab, current: plan.Plan) -> bool:
    """Configure unless the stamp proves this press would change nothing.

    The build stamp and the binary name ``hyper_<commit>`` are read at
    configure time in CMakeLists.txt, so a build-only press after a commit
    would compile new sources under the old name (the b32b66343 bug).  The
    safe fast path (2026-12-10): skip configure only when the stamp header
    already names HEAD and today's date — then configure is a no-op rewrite
    and the build-only press takes seconds, as it used to.  Anything else
    (no stamp, old commit, old date, no git) configures.
    """
    return not _stamp_current(lab, current)


def folder_report(lab, current: plan.Plan) -> FolderReport:
    folder = build_folder(lab, current)
    exists = folder.is_dir()
    size = 0
    if exists:
        try:
            size = sum(
                item.stat().st_size
                for item in folder.rglob("*")
                if item.is_file()
            )
        except OSError:
            size = 0
    return FolderReport(
        path=str(folder),
        name=Path(current.build_dir).name,
        exists=exists,
        size_mb=round(size / (1024 ** 2)),
        has_cache=(folder / "CMakeCache.txt").is_file(),
    )


def remove_folder(lab, current: plan.Plan) -> tuple[bool, str]:
    """Delete the build folder.  The engine and the settings stay."""
    report = folder_report(lab, current)
    if not report.exists:
        return False, f"Nothing to clean: {report.name} does not exist."
    try:
        shutil.rmtree(report.path)
    except OSError as exc:  # noqa: BLE001 - one sentence, no traceback
        return False, f"The folder could not be removed: {exc}"
    return True, f"Build folder removed: {report.name}."


# --------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------
def _append_path(current: str, folder: str) -> str:
    if not folder:
        return current  # an empty PATH entry would mean the current folder
    return f"{current}{os.pathsep}{folder}" if current else folder


def _prepend_path(current: str, folder: str) -> str:
    if not folder:
        return current  # an empty PATH entry would mean the current folder
    return f"{folder}{os.pathsep}{current}" if current else folder


def venv_tools() -> str:
    """The scripts folder of the venv this lab runs in, or ''."""
    try:
        folder = Path(sys.executable).parent
        if (folder.parent / "pyvenv.cfg").is_file():
            return str(folder)
    except Exception:  # noqa: BLE001 - a missing venv is not a build error
        pass
    return ""


def _parse_set_output(lines: Sequence[str]) -> dict[str, str]:
    """``set`` prints KEY=VALUE; a line without '=' is not a variable."""
    result: dict[str, str] = {}
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            result[key] = value
    return result


# The vcvars path goes in the child environment and is quoted there.  A quote
# written in an argv element is escaped by subprocess.list2cmdline as \" (an
# older call did exactly that), and cmd.exe does not understand the backslash,
# so the call exited 1 with no environment.  cmd expands %NAME% while it parses,
# after the quotes are already part of the value, so the path survives.
_VCVARS_VAR = "HYPERLAB_VCVARS_BAT"


def capture_vcvars(runner, vcvars: str) -> dict[str, str]:
    """Call vcvars64.bat in cmd and read the environment it leaves behind."""
    collected: list[str] = []
    shell_env = dict(os.environ)
    shell_env[_VCVARS_VAR] = f'"{vcvars}"'
    command = ["cmd", "/c", f"call %{_VCVARS_VAR}% >nul && set"]
    try:
        runner.run(command, collected.append, cwd=None, env=shell_env)
    except Exception:  # noqa: BLE001 - a shell problem is a build problem
        return {}
    captured = _parse_set_output(collected)
    captured.pop(_VCVARS_VAR, None)
    return captured


def environment(
    current: plan.Plan,
    host: plan.Host,
    runner,
    *,
    base_env: Mapping[str, str] | None = None,
    venv_scripts: str = "",
) -> EnvResult:
    """The shell the configure and build commands run in."""
    env = dict(base_env if base_env is not None else os.environ)
    lines: list[str] = []

    if "CL" in env:
        env.pop("CL", None)
        lines.append("[env] CL cleared so a stale value cannot break cl.exe.")

    os_name = plan._host_os(host)
    if os_name != "windows":
        lines.append("[env] no vcvars on this system; the environment passes through.")
    else:
        needs_cpp = current.generator == "vs" or current.needs_vcvars
        if needs_cpp:
            vcvars = host.vcvars
            if vcvars:
                captured = capture_vcvars(runner, vcvars)
                if captured:
                    env.update(captured)
                    env.pop("CL", None)
                    lines.append(f"[env] vcvars64.bat loaded: {vcvars}")
                else:
                    lines.append(
                        f"[env] vcvars64.bat printed no environment: {vcvars}"
                    )
            elif host.has_vcvars:
                lines.append(
                    "[env] vcvars64.bat was not named; the current shell is used."
                )
            else:
                return EnvResult(
                    env,
                    tuple(lines),
                    "vcvars64.bat is missing; install Visual Studio 2022 Build "
                    "Tools with the C++ workload",
                )

        if current.needs_vcvars:  # the Ninja generator on Windows
            ninja = host.ninja
            if ninja:
                env["PATH"] = _prepend_path(
                    env.get("PATH", ""), str(Path(ninja).parent)
                )
                lines.append(f"[env] ninja on PATH: {ninja}")
            elif not host.has_ninja:
                return EnvResult(
                    env,
                    tuple(lines),
                    "ninja.exe was not found; install Ninja, then build again",
                )
            else:
                lines.append("[env] ninja is on the shell PATH.")

    # The venv goes last, after vcvars has replaced PATH, so the private
    # cmake and ninja stay reachable.  It sits at the end, so a tool the user
    # installed still wins.
    if venv_scripts and Path(venv_scripts).is_dir():
        env["PATH"] = _append_path(env.get("PATH", ""), venv_scripts)
        lines.append(f"[env] lab tools added to PATH: {venv_scripts}")

    # MSBuild's reused nodes outlive the build and hold the log pipe open, so
    # the Build screen waited minutes after the compiler was done.  One build
    # per lab run does not need node reuse.
    env["MSBUILDDISABLENODEREUSE"] = "1"

    # Parallelism inside one project, not only across projects: without the
    # multi-tool task each .vcxproj compiles its sources through one batched
    # cl.exe call, so most cores idle however high /m is set.  MTT launches
    # one cl per source, capped across all projects at the PC's job count.
    if current.generator == "vs":
        env["UseMultiToolTask"] = "true"
        env["EnforceProcessCountAcrossBuilds"] = "true"
        env["CL_MPCount"] = pc_jobs(host)
        lines.append(
            f"[env] MSBuild multi-tool task on, {env['CL_MPCount']} parallel compiles."
        )

    return EnvResult(env, tuple(lines))


# --------------------------------------------------------------------------
# Side DLLs (buildenv.ps1: Copy-EngineSideDlls)
# --------------------------------------------------------------------------
def side_dll_patterns(os_name: str) -> tuple[str, ...]:
    return (
        DLL_PATTERNS_WINDOWS
        if os_name == "windows"
        else DLL_PATTERNS_POSIX
    )


def dll_source(current: plan.Plan, host: plan.Host) -> Path:
    """The folder the CUDA runtime DLLs live in, beside the built exe otherwise."""
    if current.toolkit:
        for toolkit in host.toolkits:
            if toolkit.version and toolkit.version == current.toolkit:
                if toolkit.nvcc:
                    return Path(toolkit.nvcc).parent
            if toolkit.path and toolkit.path == current.toolkit:
                return Path(toolkit.path) / "bin"
    exe = Path(current.exe_path) if current.exe_path else None
    return exe.parent if exe is not None else Path(".")


def copy_side_dlls(
    source_dir: str | os.PathLike[str],
    dest_dir: str | os.PathLike[str],
    os_name: str,
    patterns: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Copy the CUDA runtime pair beside the engine; return every file name."""
    source = Path(source_dir)
    dest = Path(dest_dir)
    if not source.is_dir() or not dest.is_dir() or source == dest:
        return ()
    found: list[Path] = []
    for pattern in patterns or side_dll_patterns(os_name):
        try:
            found.extend(sorted(source.glob(pattern)))
        except OSError:
            continue
    copied: list[str] = []
    for item in found:
        if not item.is_file():
            continue
        try:
            shutil.copy2(item, dest / item.name)
        except OSError:
            continue
        copied.append(item.name)
    return tuple(copied)


# --------------------------------------------------------------------------
# What the build will do, in one sentence
# --------------------------------------------------------------------------
def plan_sentence(current: plan.Plan, settings: build_config.BuildSettings) -> str:
    """The chosen lane, toolkit and job count, as the owner reads them."""
    lanes = plan.arch_bases(current.arch)
    lane = ";".join(str(item) for item in lanes) if lanes else (current.arch or "auto")
    toolkit = f"CUDA {current.toolkit}" if current.toolkit else "CUDA auto"
    jobs = str(settings.jobs or "2")
    return f"lane {lane}, {toolkit}, {jobs} jobs"


def needs_confirm(lab, current: plan.Plan) -> bool:
    """Only a recompile or an overwrite of an installed engine asks first.

    A first build writes a new folder and a new binary; the B key is already
    the answer, so no question stands between the owner and the work.
    """
    installed = Path(str(getattr(lab, "engine_file", "") or "")).is_file()
    cache = (build_folder(lab, current) / "CMakeCache.txt").is_file()
    return bool(installed or cache)


def install_bundle(lab, current: plan.Plan, log: LineCallback | None = None):
    """Copy each family's binary to ``build/dist/<family>/<engine>`` + LANES.txt."""
    say: LineCallback = log or (lambda _line: None)
    root = Path(str(getattr(lab, "dev_root", "") or "."))
    dist = Path(current.dist_dir) if current.dist_dir else root / "build" / "dist"
    if not dist.is_absolute():
        dist = root / dist
    made: list[str] = []
    lines: list[str] = [f"# {brand.FAMILY} lane bundle", ""]
    for part in current.bundle:
        source = built_exe(lab, part)
        if source is None or not source.is_file():
            say(f"[install] no binary for {part.arch}; nothing copied for that family.")
            continue
        family = f"cuda{plan.lane_family(plan.arch_bases(part.arch)[0])}"
        folder = dist / family
        try:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / source.name
            shutil.copy2(source, target)
        except OSError as exc:
            return InstallResult(False, True, "", f"the bundle was not written: {exc}")
        made.append(str(target))
        lanes = ";".join(str(item) for item in plan.arch_bases(part.arch))
        shown = platform.display_path(Path(folder.name) / target.name)
        lines.append(
            f"{lanes}\tCUDA {part.toolkit or 'auto'}\t{shown}"
        )
        say(f"[install] bundled {lanes} as {shown}")
    if not made:
        message = "The bundle wrote no binary; nothing was installed."
        say(f"[install] {message}")
        return InstallResult(True, False, "", message)
    try:
        (dist / "LANES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        pass
    message = "The bundle is at " + " and ".join(shown_path(item, lab) for item in made) + "."
    return InstallResult(True, True, str(dist), message)


# --------------------------------------------------------------------------
# Install the binary a build wrote (tasks.ps1:1333-1343)
# --------------------------------------------------------------------------
def built_exe(lab, current: plan.Plan) -> Path | None:
    """The engine a build wrote, as an absolute path.  ``plan`` is relative."""
    text = str(current.exe_path or "")
    if not text:
        return None
    exe = Path(text)
    if not exe.is_absolute():
        exe = Path(lab.dev_root) / exe
    return exe


def shown_path(path: str | Path, lab) -> str:
    """A path under the tree as ``build/<engine>``; elsewhere whole."""
    try:
        relative = Path(path).resolve().relative_to(Path(lab.dev_root).resolve())
        return platform.display_path(relative)
    except (OSError, ValueError):
        return platform.display_path(path)


def _store_lane(current: plan.Plan) -> str:
    """The CUDA lane this build belongs to, named the way the binary is: cu12 or cu13.

    The engine names its own file `hyper-cu13-0.2.0.exe`, so the store's identity has to say
    the same thing or a user reading both would see two different names for one build.  The
    architecture list is still the honest description of what the binary carries, so it is
    kept in the fallback when the toolkit cannot be named.
    """
    bases = plan.arch_bases(current.arch)
    if not bases:
        return ""
    family = plan.lane_family(bases[0])
    if family:
        return f"cu{family}"
    return "-".join(str(item) for item in bases)


def _is_side_file(name: str, os_name: str) -> bool:
    """True for a file a launch reads beside the engine: pictures, DLLs, PDB."""
    lowered = name.lower()
    if lowered == platform.vision_name(os_name).lower():
        return True
    if lowered.endswith(".pdb"):
        return True
    return any(Path(name).match(pattern) for pattern in side_dll_patterns(os_name))


def _stage_engine(source: Path, target: Path, stage: Path, os_name: str) -> None:
    """Copy the binary and every side file beside it that a launch reads."""
    shutil.copy2(source, stage / source.name)
    seen = {source.name.lower()}
    for folder in (target.parent, source.parent):
        try:
            items = sorted(folder.iterdir())
        except OSError:
            continue
        for item in items:
            name = item.name
            if name.lower() in seen or not item.is_file():
                continue
            if not _is_side_file(name, os_name):
                continue
            seen.add(name.lower())
            try:
                shutil.copy2(item, stage / name)
            except OSError:
                continue


def _install_into_store(
    lab, current: plan.Plan, source: Path, target: Path, say: LineCallback
) -> None:
    """Keep this build in the engine store; the flat install stays the fallback.

    The store can be refused for a reason the build cannot fix (an unwritable
    lab home, a source tree with no readable version).  That is one printed
    line, never a failed build: the engine already installed beside the flat
    path is still launchable.
    """
    home = str(getattr(lab, "lab_home", "") or "")
    dev_root = str(getattr(lab, "dev_root", "") or "")
    stage: Path | None = None
    try:
        if not home:
            raise update.UpdateError("the lab home is not known")
        if not dev_root:
            raise update.UpdateError("the source root is not known")
        version = update.read_source_version(dev_root)
        lane = _store_lane(current)
        if not lane:
            raise update.UpdateError("the build lane is not known")
        root = Path(home)
        root.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="hyper-engine-"))
        _stage_engine(source, target, stage, platform.host_os())
        result = update.EngineStore(root).install(stage, version, lane)
    except (update.UpdateError, OSError) as exc:
        reason = str(exc) or exc.__class__.__name__
        say(
            f"[install] the kept-engine store was not used ({reason}); "
            "the engine beside the flat install is still launchable."
        )
        return
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
    say(
        f"[install] kept {result.entry.version} {result.entry.lane} "
        f"as the current engine ({result.entry.id})"
    )
    if result.removed:
        names = ", ".join(
            f"{item.version} {item.lane}" for item in result.removed
        )
        say(f"[install] the store removed the oldest kept engine(s): {names}")
    change_lines = update.change_notes(result.changes) or (
        engines.install_change_notes(lab, target, target)
    )
    for line in change_lines:
        say(f"[install] change: {line}")


def install_built_engine(
    lab, current: plan.Plan, log: LineCallback | None = None
) -> InstallResult:
    """Copy the build's engine to ``build/<engine>``, backup, verify, record.

    Every step the old lab took after a successful compile: keep the engine it
    replaces, copy the new one over the installed path, prove the copy matches,
    and add the row the Versions screen reads.
    """
    say: LineCallback = log or (lambda _line: None)
    source = built_exe(lab, current)
    target = Path(str(getattr(lab, "engine_file", "") or ""))
    if source is None or not source.is_file():
        message = (
            f"The build wrote no {Path(str(current.exe_path or 'hyper')).name}"
            f"{f' at {source}' if source is not None else ''}; nothing was installed."
        )
        say(f"[install] {message}")
        return InstallResult(True, False, "", message)
    if not str(target):
        message = "the lab does not know where the engine goes; nothing was installed."
        say(f"[install] {message}")
        return InstallResult(False, True, "", message)
    try:
        same = target.is_file() and source.resolve() == target.resolve()
    except OSError:
        same = False
    if not same:
        if target.is_file():
            backup = engines.backup_engine(lab, target)
            if backup is None:
                message = f"the present engine at {target} could not be backed up; nothing changed."
                say(f"[install] {message}")
                return InstallResult(False, True, "", message)
            say(f"[install] kept the present engine as {backup.name}")
        identity = engines.file_identity(source)
        temp = target.with_name(target.name + ".new")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, temp)
            if not platform.is_windows():
                temp.chmod(0o755)
            copied = engines.file_identity(temp)
            if identity["sha256"] and copied["sha256"] != identity["sha256"]:
                temp.unlink(missing_ok=True)
                message = "the copy does not match the built engine; nothing changed."
                say(f"[install] {message}")
                return InstallResult(False, True, "", message)
            os.replace(temp, target)
            if not platform.is_windows():
                target.chmod(0o755)
        except OSError as exc:
            # A full disk can leave a partial .new beside the engine.  Remove
            # it, so the failed attempt does not keep the disk partly full.
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            message = f"the built engine was not installed: {exc}"
            say(f"[install] {message}")
            return InstallResult(False, True, "", message)
        if not target.is_file():
            message = f"the built engine was not written to {target}."
            say(f"[install] {message}")
            return InstallResult(False, True, "", message)
    arch = plan.arch_bases(current.arch)
    try:
        engines.add_row(lab, target, "this-pc", arch, probe=False)
    except Exception:  # noqa: BLE001 - the list is a record, not the build
        pass
    _install_into_store(lab, current, source, target, say)
    shown = shown_path(target, lab)
    label = f"sm_{arch[0]}" if arch else "this PC"
    message = f"The build installed {shown} for {label}."
    say(f"[install] installed {shown} for {label}")
    return InstallResult(True, True, str(target), message)



# --------------------------------------------------------------------------
# Tuned build (screens/build.ps1: Request-TunedBuild)
# --------------------------------------------------------------------------
def pc_jobs(host: plan.Host) -> str:
    """Every logical core, auto-resolved from the host probe.

    A build is the one moment the PC has nothing else to do; holding a core
    back bought nothing and cost a sixteenth of every compile.
    """
    cores = host.cores or 0
    return str(cores) if cores else "2"


def tuned_generator(host: plan.Host) -> str:
    """The generator a tuned build asks for.

    Ninja schedules one object per job and stops at the first file that fails.
    The Visual Studio generator hands the whole engine project to MSBuild,
    which keeps compiling the remaining objects after one has failed, so a
    broken kernel file used to cost minutes before the error surfaced.  Visual
    Studio stays the fallback whenever Ninja or a toolkit's nvcc is missing;
    ``auto`` then resolves exactly as before.
    """
    if plan._host_os(host) != "windows":
        return "auto"
    if not host.has_ninja:
        return "auto"
    if not any(item.nvcc for item in host.toolkits):
        return "auto"
    return "ninja"


def tuned_settings(
    settings: build_config.BuildSettings, host: plan.Host
) -> build_config.BuildSettings:
    """This card, native arch plus -real, and the PC's own job count."""
    return replace(
        settings,
        lanes=(),
        toolkit="auto",
        generator=tuned_generator(host),
        sm60="auto",
        jobs=pc_jobs(host),
    )


# --------------------------------------------------------------------------
# Run it
# --------------------------------------------------------------------------
def _vision_generator(folder: Path, current: plan.Plan) -> tuple[str, list[str]]:
    """The generator the pictures tree already uses, else this build's one.

    A CMake folder keeps its generator: a tuned build that switched to Ninja
    must not reconfigure an existing Visual Studio ``build-vision``, because
    CMake refuses the change and the whole build stops at the pictures stage.
    The cache is read first; a folder with no cache takes this build's choice.
    """
    cached = ""
    try:
        for line in (folder / "CMakeCache.txt").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("CMAKE_GENERATOR:INTERNAL="):
                cached = line.split("=", 1)[1].strip()
                break
    except OSError:
        cached = ""
    if cached.lower().startswith("visual studio"):
        return "vs", ["-G", cached, "-A", "x64"]
    if cached:
        return "ninja", ["-G", cached]
    if current.generator == "vs":
        return "vs", ["-G", "Visual Studio 17 2022", "-A", "x64"]
    return "ninja", ["-G", "Ninja"]


def _vision_stage(
    current: plan.Plan,
    settings: build_config.BuildSettings,
    lab,
    runner,
    env: Mapping[str, str],
    on_line: LineCallback,
    host: plan.Host | None = None,
) -> bool:
    """Build the picture encoder and install it beside the engine.

    The owner's rule: an engine build always carries vision.  So this stage is
    part of the job, not a warning: a failed picture build fails the whole
    build and nothing is installed.  ``_run_build`` decides when a fixture lab
    without ``tools/vision`` skips the stage by name before calling this.
    """
    root = Path(lab.dev_root)
    tools = root / "tools" / "vision"
    if not tools.is_dir():
        on_line("[ERROR] tools/vision is missing; the engine build needs it.")
        return False
    folder = root / "build-vision"
    llama = Path(str(lab.lab_home)) / "src" / "llama.cpp"
    if not (llama / "CMakeLists.txt").is_file():
        # Fall back to a checkout named by an earlier configure of this folder.
        cache = folder / "CMakeCache.txt"
        try:
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("LLAMA_DIR:"):
                    llama = Path(line.split("=", 1)[1].strip())
                    break
        except OSError:
            pass
    if not (llama / "CMakeLists.txt").is_file():
        on_line(
            "[ERROR] no llama.cpp checkout for the picture encoder; expected "
            f"{llama}. Put one there and build again."
        )
        return False
    vision_generator, generator_args = _vision_generator(folder, current)
    if not (folder / "CMakeCache.txt").is_file():
        on_line("[stage] configure pictures")
        configure = [
            "cmake",
            "-S",
            str(tools),
            "-B",
            str(folder),
            f"-DLLAMA_DIR={llama}",
        ]
        configure += generator_args
        configure.append("-DCMAKE_BUILD_TYPE=Release")
        code = runner.run(configure, on_line, cwd=str(root), env=dict(env))
        if _stopped(runner):
            return False
        if code != 0:
            on_line(
                f"[ERROR] pictures: configure failed with exit code {code}"
                f"{explain_code(code)}."
            )
            return False
    else:
        on_line(
            "[skip] configure pictures: the folder is already configured; "
            "CMake reconfigures itself when its files change."
        )
    on_line("[stage] build pictures")
    build = ["cmake", "--build", str(folder), "--target", "hyper-vision"]
    if vision_generator == "vs":
        build += ["--config", "Release"]
    build += ["--parallel", str(settings.jobs or (os.cpu_count() or 4))]
    code = runner.run(build, on_line, cwd=str(root), env=dict(env))
    if _stopped(runner):
        return False
    if code != 0:
        on_line(
            f"[ERROR] pictures: build failed with exit code {code}"
            f"{explain_code(code)}."
        )
        return False
    built = None
    suffix = platform.binary_suffix(plan._host_os(host) if host is not None else None)
    for name in ("hyper-vision.exe", "hyper-vision"):
        if name.endswith(".exe") and suffix != ".exe":
            continue
        if not name.endswith(".exe") and suffix == ".exe":
            continue
        for folder_part in (("bin", "Release"), ("Release",), ("bin",), ()):
            candidate = folder.joinpath(*folder_part, name)
            if candidate.is_file():
                built = candidate
                break
        if built is not None:
            break
    if built is None:
        on_line(f"[ERROR] pictures: the build wrote no hyper-vision{suffix}.")
        return False
    target = vision_path(lab, plan._host_os(host) if host is not None else None)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            target.with_name(
                f"{target.stem}-{stamp}{target.suffix}"
            ).write_bytes(target.read_bytes())
        shutil.copy2(built, target)
    except OSError as exc:
        on_line(f"[ERROR] pictures: could not install {target}: {exc}")
        return False
    on_line(f"[install] pictures: {target.name} from {built.name}")
    return True


def _vision_fresh(root: Path, folder: Path) -> bool:
    """True when the pictures binary exists and nothing it is built from is newer.

    Incremental rule (owner order 2026-12-10): with an engine already installed, a rebuild
    re-runs only what changed.  The pictures stage configures its own tree and rebuilds
    llama.cpp, which is minutes for no change.  A binary newer than every source, header and
    CMake file under tools/vision is up to date; anything newer, or a missing binary, runs
    the stage exactly as before.
    """
    binary = None
    for part in (("bin", "Release"), ("Release",), ("bin",), ()):
        candidate = folder.joinpath(*part, platform.vision_name())
        if candidate.is_file():
            binary = candidate
            break
    if binary is None:
        return False
    stamp = binary.stat().st_mtime
    base = root / "tools" / "vision"
    if not base.is_dir():
        return False
    for item in base.rglob("*"):
        if not item.is_file():
            continue
        if item.suffix.lower() not in {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".txt", ".cmake"}:
            continue
        try:
            if item.stat().st_mtime > stamp:
                return False
        except OSError:
            return False
    return True


def vision_path(lab, os_name: str | None = None) -> Path:
    """Where the picture encoder is installed: beside the engine file.

    The build's own install step and every reader share this one path, so a
    ready encoder cannot show as missing because a view looked elsewhere.
    """
    return Path(str(lab.engine_file)).parent / platform.vision_name(os_name)


def build_log_path(lab) -> Path:
    """The build log in the folder the Logs page reads.

    ``lab.logs_dir`` follows Settings and ``LAB_HOME``; ``lab_home/logs`` does
    not, so a build log written there was invisible on the Logs page.
    """
    logs = getattr(lab, "logs_dir", None)
    if logs is None:
        logs = Path(lab.lab_home) / "logs"
    return Path(logs) / "build.log"


def keep_previous_log(path: Path) -> Path | None:
    """Move an earlier build log aside before this build truncates it.

    One build per ``build.log`` is what the Logs page shows live.  The log of
    the build before it is kept as ``build-<stamp>.log`` so a failure can still
    be read after a retry.  An empty or missing file moves nothing.
    """
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        kept = path.with_name(f"build-{stamp}.log")
        path.replace(kept)
        return kept
    except OSError:
        return None


def execute_build(
    current: plan.Plan,
    settings: build_config.BuildSettings,
    lab,
    host: plan.Host,
    runner,
    on_line: LineCallback | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    venv_scripts: str = "",
) -> BuildOutcome:
    """Run one build and keep its lines in the lab data folder as well."""
    sink: LineCallback = on_line or (lambda _line: None)
    clear = getattr(runner, "clear_cancel", None)
    if clear is not None:
        clear()
    handle = None
    path = build_log_path(lab)
    log_note = ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        keep_previous_log(path)
        handle = path.open("w", encoding="utf-8")
    except OSError as exc:
        handle = None
        reason = exc.strerror or str(exc)
        log_note = f"the build log could not be written to {path}: {reason}"
        # L3: a failed open used to be silent, so the owner looked in a folder
        # for a log that was never written.  Say it in the window instead.
        sink(f"[lab] {log_note}; the lines stay in this window")

    def log(line: str) -> None:
        if handle is not None:
            try:
                handle.write(f"{line}\n")
                handle.flush()
            except OSError:
                pass
        sink(line)

    try:
        outcome = _run_build(
            current,
            settings,
            lab,
            host,
            runner,
            log,
            base_env=base_env,
            venv_scripts=venv_scripts,
        )
        if log_note:
            warning = f"{outcome.warning}; {log_note}" if outcome.warning else log_note
            outcome = replace(outcome, warning=warning)
        return outcome
    finally:
        if handle is not None:
            handle.close()


# Exit codes the owner must not have to look up.  Windows reports a stopped
# process as a huge negative number; a bare number reads as a lab fault.
_EXIT_WORDS: dict[int, str] = {
    3221225786: " (stopped by Ctrl+C in this window)",
    3221225477: " (the compiler crashed)",
    1: " (the tool refused the command)",
}


def explain_code(code: int) -> str:
    """A short plain-words note for a known exit code, else nothing."""
    return _EXIT_WORDS.get(int(code), "")


def _stopped(runner) -> bool:
    """True when the user stopped this build from the screen."""
    return bool(getattr(runner, "cancelled", False))


def _run_build(
    current: plan.Plan,
    settings: build_config.BuildSettings,
    lab,
    host: plan.Host,
    runner,
    log: LineCallback,
    *,
    base_env: Mapping[str, str] | None = None,
    venv_scripts: str = "",
) -> BuildOutcome:
    """Configure, build, the optional pictures stage, then copy the DLLs."""
    env_result = environment(
        current, host, runner, base_env=base_env, venv_scripts=venv_scripts
    )
    for line in env_result.lines:
        log(line)
    if env_result.blocked:
        log(f"[ERROR] {env_result.blocked}")
        return BuildOutcome(
            False,
            "Environment",
            1,
            blocked=env_result.blocked,
            env_lines=env_result.lines,
        )

    root = str(Path(lab.dev_root))
    parts = current.bundle or (current,)
    for part in parts:
        label = part.arch or "the engine"
        if configure_needed(lab, part):
            log(f"[stage] configure engine ({label})")
            code = runner.run(part.command, log, cwd=root, env=env_result.env)
            if _stopped(runner):
                log("[stop] cancelled at configure; nothing was installed.")
                return BuildOutcome(
                    False, "Cancelled", code, cancelled=True, env_lines=env_result.lines
                )
            if code != 0:
                log(
                    f"[ERROR] configure failed with exit code {code}"
                    f"{explain_code(code)}."
                )
                return BuildOutcome(
                    False, "Configure", code, env_lines=env_result.lines
                )
        else:
            log(
                f"[skip] configure engine ({label}): stamp already names "
                "HEAD and today; configure would rewrite it unchanged."
            )
        log(f"[stage] build engine ({label})")
        code = runner.run(part.build, log, cwd=root, env=env_result.env)
        if _stopped(runner):
            log("[stop] cancelled at build; nothing was installed.")
            return BuildOutcome(
                False, "Cancelled", code, cancelled=True, env_lines=env_result.lines
            )
        if code != 0:
            log(f"[ERROR] build failed with exit code {code}{explain_code(code)}.")
            return BuildOutcome(False, "Build", code, env_lines=env_result.lines)

    warning = ""
    os_name = plan._host_os(host)
    if settings.vision == "1" and os_name == "windows":
        if not (Path(lab.dev_root) / "tools" / "vision").is_dir():
            # A fixture lab has no picture encoder sources.  Say so by name
            # and keep building; a real PC has the folder, so its stage runs.
            pictures_skip = "pictures skipped: tools/vision is not in this lab"
            log(f"[skip] {pictures_skip}.")
            warning = " ".join(
                item for item in (warning, f"{pictures_skip}.") if item
            )
        elif _vision_fresh(Path(lab.dev_root), Path(lab.dev_root) / "build-vision"):
            log("[skip] pictures are up to date (incremental rebuild).")
        elif not _vision_stage(
            current, settings, lab, runner, env_result.env, log, host
        ):
            if _stopped(runner):
                log("[stop] cancelled at pictures; nothing was installed.")
                return BuildOutcome(
                    False, "Cancelled", 1, cancelled=True, env_lines=env_result.lines
                )
            # Vision is part of the engine build (owner order): no pictures,
            # no install.
            log("[ERROR] the picture encoder did not build; nothing was installed.")
            return BuildOutcome(
                False, "Pictures", 1, env_lines=env_result.lines
            )

    copied: tuple[str, ...] = ()
    if _stopped(runner):
        log("[stop] cancelled before install; nothing was installed.")
        return BuildOutcome(
            False, "Cancelled", 1, cancelled=True, env_lines=env_result.lines
        )
    if os_name == "windows" and current.exe_path and not current.bundle:
        exe = built_exe(lab, current)
        dest = exe.parent if exe is not None else Path(current.exe_path).parent
        copied = copy_side_dlls(dll_source(current, host), dest, os_name)
        for name in copied:
            log(f"[install] copied {name} beside {Path(current.exe_path).name}")
        if not copied:
            log("[install] no CUDA runtime DLL found to copy.")

    if current.bundle:
        install = install_bundle(lab, current, log)
    else:
        install = install_built_engine(lab, current, log)
    if install.ok and install.found and os_name == "windows" and install.path:
        extra = copy_side_dlls(
            dll_source(current, host), Path(install.path).parent, os_name
        )
        if extra:
            log(
                f"[install] copied {', '.join(extra)} beside {Path(install.path).name}"
            )
    if not install.ok:
        return BuildOutcome(
            False,
            "Install",
            1,
            copied=copied,
            warning=warning,
            env_lines=env_result.lines,
        )
    if not install.found:
        warning = " ".join(item for item in (warning, install.message) if item)

    return BuildOutcome(
        True,
        "Build",
        0,
        copied=copied,
        warning=warning,
        env_lines=env_result.lines,
        installed=install.path,
    )


__all__ = [
    "BuildOutcome",
    "DLL_PATTERNS_POSIX",
    "DLL_PATTERNS_WINDOWS",
    "EnvResult",
    "FolderReport",
    "InstallResult",
    "build_folder",
    "build_log_path",
    "built_exe",
    "capture_vcvars",
    "configure_needed",
    "copy_side_dlls",
    "dll_source",
    "environment",
    "execute_build",
    "folder_report",
    "install_built_engine",
    "needs_confirm",
    "pc_jobs",
    "plan_sentence",
    "remove_folder",
    "side_dll_patterns",
    "tuned_settings",
    "tuned_generator",
    "venv_tools",
    "vision_path",
]
