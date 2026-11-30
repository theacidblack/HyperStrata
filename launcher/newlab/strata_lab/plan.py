"""Build-plan logic for the new lab.

This is a pure port of the legacy lab's build planner:

* ``Get-BuildPlan``, ``Get-BuildMissing``, ``Get-ArchToolkitRule`` and
  ``Get-IsaChoices`` in ``launcher/legacy/lab/buildenv.ps1``;
* the lane table, ``Get-LabCpuIsa`` and ``Test-LabX86Host`` in
  ``launcher/legacy/lab/platform.ps1``;
* the arch table in ``launcher/legacy/lab/engines.ps1``;
* the run-config shape in ``launcher/legacy/lab/runconfig.ps1``.

Nothing here starts a process except the optional probes in ``detect_host()``:
``nvidia-smi``, ``nvcc --list-gpu-arch``, ``platform`` and the Windows registry.
Every probe is wrapped and leaves an empty field on failure, so detection never
raises.

There are two deliberate divergences from ``buildenv.ps1``:

* the toolkit note for the Blackwell lanes (100/103/120/121).  The supported
  build floor is CUDA 13.0 for every lane >= 100, because a 12.8 build of 120
  crashed on long prompts.  The engine's lane table starts at 12.8 for 100 and
  120, and 12.9 for 103 and 121; that is the compile floor, not the supported
  build floor.  The engine value is kept in ``Plan.notes`` (see
  ``_engine_toolkit_notes``), and the 13.0 gate is a blocker;
* a typed single lane is canonicalized to ``<lane>-real``, the form the lab's
  ``auto`` path already uses and ``dev/AGENTS.md`` step 2 documents.  Legacy
  passes a typed value through verbatim.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# --------------------------------------------------------------------------
# Constants copied from the legacy lab
# --------------------------------------------------------------------------

# platform.ps1: GpuLaneTable.  The 12 lanes the engine builds for; 72 and 110
# are deliberately absent, as in the legacy lab.
LANES: tuple[int, ...] = (60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120, 121)

# engines.ps1: Get-EngineArchTable.
ARCH_NAMES: Mapping[int, str] = {
    60: "P100 (experimental)",
    61: "GTX 10 (experimental)",
    70: "V100 (experimental)",
    75: "GTX 16, RTX 20, T4",
    80: "A100, A30",
    86: "RTX 30, A10, A40",
    89: "RTX 40, L4, L40",
    90: "H100, H200",
    100: "B100, B200",
    103: "B300, GB300",
    120: "RTX 50",
    121: "GB10, DGX Spark (aarch64)",
}

# platform.ps1: the engine lane table's first toolkit per lane (EngineCuda).
# Only the lanes where the engine's compile window starts before the supported
# CUDA 13.0 build floor.  These values are context for Plan.notes, not the gate.
ENGINE_TOOLKIT_MIN: Mapping[int, tuple[int, int]] = {
    100: (12, 8),
    103: (12, 9),
    120: (12, 8),
    121: (12, 9),
}
ENGINE_TOOLKIT_MIN_TEXT: Mapping[int, str] = {
    100: "12.8",
    103: "12.9",
    120: "12.8",
    121: "12.9",
}

# buildenv.ps1: the rank in the CPU-floor block.
ISA_RANK: Mapping[str, int] = {"none": 0, "avx": 1, "avx2": 2, "avx512": 3}
ISA_LABEL: Mapping[str, str] = {
    "avx512": "AVX-512",
    "avx2": "AVX2",
    "avx": "AVX",
    "none": "SSE4.2",
}

# Lanes that need an x86-64 host program; the ARM host can only build 90 and
# 121 (buildenv.ps1: Get-BuildBlockers).
X86_ONLY_LANES: frozenset[int] = frozenset({60, 61, 70, 75, 80, 86, 89, 120})

_DEFAULT_DIR_RE = re.compile(r"^build-hyper(-ninja(-\d+\.\d+)?)?$")
_VERSION_RE = re.compile(r"(\d+)\.(\d+)")


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Toolkit:
    """One installed CUDA toolkit, as the legacy lab stores it."""

    version: str
    path: str
    nvcc: str
    arches: tuple[int, ...] = ()


@dataclass(frozen=True)
class Host:
    """What the lab knows about this PC.  Every field is optional."""

    os: str = ""
    arch: str = ""
    cpu_isa: str = "avx"
    cpu_name: str = ""
    gpu_cc: str = ""
    gpu_name: str = ""
    driver_cuda: str = ""
    toolkits: tuple[Toolkit, ...] = ()
    # Facts the legacy plan reads from Visual Studio / PATH.  Defaults describe
    # a normal, complete host so a test can build a fake Host in one line.
    vs_cuda_targets: tuple[str, ...] = ()
    has_ninja: bool = True
    has_vcvars: bool = True
    has_cmake: bool = True
    # Build-page facts.  Zero means the probe did not answer, never a guess.
    cores: int = 0
    threads: int = 0
    ram_gib: float = 0.0


@dataclass(frozen=True)
class BuildRequest:
    """One build page's choice.  Mirrors the legacy build.json fields."""

    arch: str | Sequence[str] | None = None  # "auto", "86", ["75", "86"]
    toolkit: str | None = None  # "auto", "12.9", or a toolkit path
    floor: str | Sequence[str] | None = None  # "auto", "avx2", "avx2;avx"
    dir: str | None = None
    jobs: int | str | None = None
    os: str | None = None  # overrides the host's OS for this plan
    generator: str | None = None  # "auto", "vs", "ninja"
    extra: str | Sequence[str] | None = None
    root: str | None = None
    src_cache: str | None = None


@dataclass(frozen=True)
class Plan:
    command: list[str]
    blockers: list[str]
    notes: list[str]
    build_dir: str
    exe_path: str
    needs_vcvars: bool
    build: list[str] = field(default_factory=list)
    arch: str = ""
    generator: str = ""
    toolkit: str = ""
    floor: str = ""
    isa: str = ""


@dataclass(frozen=True)
class FloorResult:
    floor: str
    isa: str
    is_auto: bool
    warning: str = ""
    picked: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _version(value: Any) -> tuple[int, int] | None:
    match = _VERSION_RE.search(_text(value))
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _host_is_x86(host: Host) -> bool:
    arch = _text(host.arch).lower()
    if not arch:
        return True  # the legacy lab assumes x86 unless the CPU says ARM
    if "arm" in arch or arch.startswith("aarch"):
        return False
    return True


def _host_os(host: Host, override: str | None = None) -> str:
    value = _text(override or host.os).lower()
    if value in ("win", "windows", "nt"):
        return "windows"
    if value:
        return "linux"
    return "windows" if os.name == "nt" else "linux"


def _is_windows(os_name: str) -> bool:
    return os_name == "windows"


def _lane_from_cc(cc: Any) -> str:
    """'8.6' -> '86', '12.0' -> '120'.  An unknown value gives ''."""
    match = re.search(r"(\d+)\D+(\d+)", _text(cc))
    if match:
        major, minor = match.group(1), match.group(2)
        return f"{major}{minor}"
    digits = re.sub(r"[^0-9]", "", _text(cc))
    return digits if digits in {str(lane) for lane in LANES} else ""


def arch_bases(text: Any) -> list[int]:
    """The arch numbers in '86-real' or '75;86;89;120' (buildenv.ps1)."""
    out: list[int] = []
    for piece in _text(text).split(";"):
        item = piece.strip()
        if not item:
            continue
        base = re.sub(r"-.*$", "", item)
        try:
            out.append(int(base))
        except ValueError:
            continue
    return out


def split_arg_text(text: Any) -> list[str]:
    """Split free text like a command line; double quotes group one argument."""
    value = _text(text)
    if not value.strip():
        return []
    out: list[str] = []
    current = ""
    in_quote = False
    has = False
    for char in value:
        if char == '"':
            in_quote = not in_quote
            has = True
            continue
        if not in_quote and char.isspace():
            if has:
                out.append(current)
                current = ""
                has = False
            continue
        current += char
        has = True
    if has:
        out.append(current)
    return out


def _extra_tokens(extra: Any) -> list[str]:
    if extra is None:
        return []
    if isinstance(extra, str):
        if extra.strip() == "-":
            return []
        return split_arg_text(extra)
    return [str(item) for item in extra if _text(item)]


def _isa_label(value: str) -> str:
    return ISA_LABEL.get(value, value or "native")


def _dir_is_default(name: str) -> bool:
    return not name or bool(_DEFAULT_DIR_RE.match(name))


# --------------------------------------------------------------------------
# Host detection (optional probes only; never raises)
# --------------------------------------------------------------------------
def _run(argv: Sequence[str], timeout: float = 5.0) -> str:
    try:
        result = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception:  # noqa: BLE001 - a probe must never break the lab
        return ""
    return result.stdout or ""


def _detect_os() -> str:
    try:
        return "windows" if os.name == "nt" or platform.system() == "Windows" else "linux"
    except Exception:  # noqa: BLE001
        return "windows" if os.name == "nt" else "linux"


def _detect_arch() -> str:
    try:
        return platform.machine()
    except Exception:  # noqa: BLE001
        return ""


def _detect_cpu_name(os_name: str) -> str:
    if _is_windows(os_name):
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            try:
                value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
            finally:
                winreg.CloseKey(key)
            return str(value).strip()
        except Exception:  # noqa: BLE001
            return ""
    try:
        for line in Path("/proc/cpuinfo").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def _detect_cpu_isa(os_name: str, arch: str) -> str:
    if "arm" in arch.lower() or arch.lower().startswith("aarch"):
        return "native"
    if _is_windows(os_name):
        try:
            kernel32 = ctypes.windll.kernel32
            if kernel32.IsProcessorFeaturePresent(41):
                return "avx512"
            if kernel32.IsProcessorFeaturePresent(40):
                return "avx2"
            if kernel32.IsProcessorFeaturePresent(39):
                return "avx"
            return "none"
        except Exception:  # noqa: BLE001
            return "avx"
    try:
        for line in Path("/proc/cpuinfo").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if not line.startswith("flags") or ":" not in line:
                continue
            flags = " " + line.split(":", 1)[1].strip() + " "
            if all(
                token in flags
                for token in (" avx512f ", " avx512bw ", " avx512vl ", " avx512dq ")
            ):
                return "avx512"
            if " avx2 " in flags:
                return "avx2"
            if " avx " in flags:
                return "avx"
            return "none"
    except Exception:  # noqa: BLE001
        pass
    return "avx"


_GPU_NAME_CC: tuple[tuple[str, str], ...] = (
    (r"GB10|DGX\s*Spark", "12.1"),
    (r"RTX\s*PRO|RTX\s*50[0-9]{2}", "12.0"),
    (r"GB300|B300", "10.3"),
    (r"GB200|B200|B100", "10.0"),
    (r"Jetson\s*(T[0-9]{4}|Thor)", "11.0"),
    (r"Orin", "8.7"),
    (r"Xavier", "7.2"),
    (r"H100|H200|H800|H20", "9.0"),
    (r"RTX\s*40|L40|L4", "8.9"),
    (r"A100|A30", "8.0"),
    (r"RTX\s*30|A4000|A5000|A6000|A40|A10|A16", "8.6"),
    (r"GTX\s*16|RTX\s*20|T4", "7.5"),
    (r"V100|Titan\s*V", "7.0"),
    (r"P100", "6.0"),
    (r"GTX\s*10[0-9]{2}|P40|Titan\s*X|Quadro\s*P", "6.1"),
)


def _cc_from_name(name: str) -> str:
    for pattern, cc in _GPU_NAME_CC:
        try:
            if re.search(pattern, name, re.IGNORECASE):
                return cc
        except re.error:
            continue
    return ""


def _detect_gpu() -> tuple[str, str]:
    """(name, compute capability) from nvidia-smi, then from the card name."""
    text = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap",
            "--format=csv,noheader",
        ]
    )
    name = ""
    cc = ""
    for line in text.splitlines():
        line = line.strip()
        if not line or "not supported" in line.lower():
            continue
        parts = [part.strip() for part in line.split(",")]
        if parts and parts[0]:
            name = parts[0]
        if len(parts) > 1 and parts[1]:
            cc = parts[1]
        if name:
            break
    if not name:
        fallback = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        for line in fallback.splitlines():
            if line.strip():
                name = line.strip()
                break
    if not cc and name:
        cc = _cc_from_name(name)
    return name, cc


def _detect_driver_cuda() -> str:
    text = _run(["nvidia-smi"])
    match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", text)
    if match:
        return match.group(1)
    return ""


def _detect_toolkits(os_name: str) -> tuple[Toolkit, ...]:
    roots: list[str] = []
    try:
        if _is_windows(os_name):
            base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / (
                "NVIDIA GPU Computing Toolkit"
            ) / "CUDA"
            if base.is_dir():
                roots.extend(str(child) for child in base.iterdir() if child.is_dir())
        else:
            local = Path("/usr/local")
            if local.is_dir():
                roots.extend(
                    str(child)
                    for child in local.iterdir()
                    if child.is_dir() and child.name.startswith("cuda")
                )
    except Exception:  # noqa: BLE001
        pass
    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        roots.append(cuda_path)

    seen: set[str] = set()
    toolkits: list[Toolkit] = []
    for root in roots:
        if not root:
            continue
        key = root.lower()
        if key in seen:
            continue
        nvcc = str(Path(root) / "bin" / ("nvcc.exe" if _is_windows(os_name) else "nvcc"))
        try:
            if not Path(nvcc).is_file():
                continue
        except OSError:
            continue
        seen.add(key)
        version = re.sub(r"^v", "", Path(root).name)
        if not re.match(r"^\d+\.\d+$", version):
            # Linux names the folder cuda-12.9; Windows names it v12.9.
            match = re.search(r"(\d+\.\d+)$", Path(root).name)
            version = match.group(1) if match else ""
        arches: list[int] = []
        try:
            text = _run([nvcc, "--list-gpu-arch"])
            arches = sorted({int(m) for m in re.findall(r"compute_(\d+)", text)})
        except Exception:  # noqa: BLE001
            arches = []
        toolkits.append(
            Toolkit(
                version=version,
                path=root,
                nvcc=nvcc,
                arches=tuple(arches),
            )
        )
    toolkits.sort(key=lambda item: _version(item.version) or (0, 0), reverse=True)
    return tuple(toolkits)


def _detect_vs_cuda_targets(os_name: str) -> tuple[str, ...]:
    if not _is_windows(os_name):
        return ()
    try:
        program_files_x86 = os.environ.get(
            "ProgramFiles(x86)", r"C:\Program Files (x86)"
        )
        vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / (
            "vswhere.exe"
        )
        if not vswhere.is_file():
            return ()
        text = _run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ]
        )
        seen: list[str] = []
        for line in text.splitlines():
            install = line.strip()
            if not install:
                continue
            vc = Path(install) / "MSBuild" / "Microsoft" / "VC"
            if not vc.is_dir():
                continue
            for version_dir in vc.iterdir():
                custom = version_dir / "BuildCustomizations"
                if not custom.is_dir():
                    continue
                for target in custom.glob("CUDA *.targets"):
                    value = re.sub(r"^CUDA\s+", "", target.stem)
                    if value and value not in seen:
                        seen.append(value)
        return tuple(seen)
    except Exception:  # noqa: BLE001
        return ()


def _detect_has_ninja() -> bool:
    try:
        return shutil.which("ninja") is not None
    except Exception:  # noqa: BLE001
        return False


def _detect_has_vcvars(os_name: str) -> bool:
    if not _is_windows(os_name):
        return False
    try:
        program_files_x86 = os.environ.get(
            "ProgramFiles(x86)", r"C:\Program Files (x86)"
        )
        vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / (
            "vswhere.exe"
        )
        if not vswhere.is_file():
            return False
        text = _run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ]
        )
        for line in text.splitlines():
            install = line.strip()
            if not install:
                continue
            candidate = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if candidate.is_file():
                return True
        return False
    except Exception:  # noqa: BLE001
        return False


def _detect_cores() -> int:
    """Physical core count: /proc/cpuinfo on Linux, Win32_Processor on Windows."""
    if platform.system() == "Windows":
        text = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).NumberOfCores",
            ],
            timeout=8.0,
        )
        for line in text.splitlines():
            value = line.strip()
            if value.isdigit():
                return int(value)
        logical = os.cpu_count() or 0
        return max(1, logical // 2) if logical else 0
    try:
        cores = set()
        physical = 0
        per_core = 0
        for line in Path("/proc/cpuinfo").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("physical id") and ":" in line:
                physical = int(line.split(":", 1)[1])
            elif line.startswith("cpu cores") and ":" in line:
                per_core = int(line.split(":", 1)[1])
            elif not line.strip() and per_core:
                cores.add((physical, per_core))
                per_core = 0
        return len(cores) * max((item[1] for item in cores), default=0) or (
            os.cpu_count() or 0
        )
    except Exception:  # noqa: BLE001
        return os.cpu_count() or 0


def _detect_threads() -> int:
    try:
        return os.cpu_count() or 0
    except Exception:  # noqa: BLE001
        return 0


def _detect_ram_gib() -> float:
    if platform.system() == "Windows":
        try:
            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys / (1024 ** 3)
        except Exception:  # noqa: BLE001
            return 0.0
        return 0.0
    try:
        for line in Path("/proc/meminfo").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024 ** 2)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _detect_has_cmake() -> bool:
    try:
        return shutil.which("cmake") is not None
    except Exception:  # noqa: BLE001
        return False


def detect_host() -> Host:
    """Read this PC.  Every probe is optional; a failure leaves a blank field."""
    os_name = _detect_os()
    arch = _detect_arch()
    try:
        toolkits = _detect_toolkits(os_name)
    except Exception:  # noqa: BLE001
        toolkits = ()
    try:
        gpu_name, gpu_cc = _detect_gpu()
    except Exception:  # noqa: BLE001
        gpu_name, gpu_cc = "", ""
    try:
        driver_cuda = _detect_driver_cuda()
    except Exception:  # noqa: BLE001
        driver_cuda = ""
    try:
        cpu_name = _detect_cpu_name(os_name)
    except Exception:  # noqa: BLE001
        cpu_name = ""
    try:
        cpu_isa = _detect_cpu_isa(os_name, arch)
    except Exception:  # noqa: BLE001
        cpu_isa = "avx"
    return Host(
        os=os_name,
        arch=arch,
        cpu_isa=cpu_isa,
        cpu_name=cpu_name,
        gpu_cc=gpu_cc,
        gpu_name=gpu_name,
        driver_cuda=driver_cuda,
        toolkits=toolkits,
        vs_cuda_targets=_detect_vs_cuda_targets(os_name),
        has_ninja=_detect_has_ninja(),
        has_vcvars=_detect_has_vcvars(os_name),
        has_cmake=_detect_has_cmake(),
        cores=_detect_cores(),
        threads=_detect_threads(),
        ram_gib=_detect_ram_gib(),
    )


# --------------------------------------------------------------------------
# CPU floor
# --------------------------------------------------------------------------
def _parse_floor_picks(value: Any) -> tuple[bool, tuple[str, ...]]:
    auto = False
    picked: list[str] = []
    if value is None:
        return True, ()
    if isinstance(value, str):
        pieces = value.split(";")
    else:
        pieces = [str(item) for item in value]
    for piece in pieces:
        item = piece.strip().lower()
        if not item:
            continue
        if item == "auto":
            auto = True
            continue
        if item == "sse42":
            item = "none"
        if item in ISA_RANK and item not in picked:
            picked.append(item)
    if not picked:
        auto = True
    return auto, tuple(picked)


def resolve_floor(ticks: str | Sequence[str] | None, host: Host) -> FloorResult:
    """Resolve the CPU picker to a builder floor.

    ``auto`` follows this host; several ticks take the oldest by rank; a floor
    above the host is reported in ``warning`` rather than raised, because the
    plan is what turns it into a blocker.
    """
    auto, picked = _parse_floor_picks(ticks)
    if not _host_is_x86(host):
        warning = ""
        if picked:
            warning = (
                "a CPU instruction floor is an x86 setting; this is an ARM host, "
                "so the build is ARM-native. Clear the CPU picker."
            )
        return FloorResult("", "native", True, warning, picked)
    host_isa = _text(host.cpu_isa) or "avx"
    if auto:
        floor = "" if host_isa in ("avx2", "avx512") else host_isa
        if floor == "native":
            floor = ""
        return FloorResult(floor, host_isa, True, "", picked)
    floor = min(picked, key=lambda item: ISA_RANK[item])
    warning = ""
    if (
        host_isa in ISA_RANK
        and floor in ISA_RANK
        and ISA_RANK[floor] > ISA_RANK[host_isa]
    ):
        warning = (
            f"the CPU floor {_isa_label(floor)} is above this PC's own "
            f"{_isa_label(host_isa)}: a binary built that way stops with an "
            f"illegal instruction on this PC. Pick {_isa_label(host_isa)} or auto."
        )
    return FloorResult(floor, host_isa, False, warning, picked)


# --------------------------------------------------------------------------
# Toolkit rules
# --------------------------------------------------------------------------
def toolkit_rule(version: str, bases: Iterable[int]) -> str:
    """The supported build rule on top of nvcc's arch list.

    A lane >= 100 needs CUDA 13.0 or newer for the shipped build.  The engine
    lane table's first toolkit (12.8/12.9) is a compile floor, not the supported
    build floor: a 12.8 build of sm_120 crashed on long prompts.
    """
    parsed = _version(version)
    if parsed is None:
        return "the toolkit version is unknown"
    for base in bases:
        if base < 75 and parsed[0] >= 13:
            return f"sm_{base} needs CUDA 12.x; this toolkit is {version}"
        if base >= 100 and parsed < (13, 0):
            return f"sm_{base} needs CUDA 13.0 or newer; this toolkit is {version}"
    return ""


def _toolkit_fit(toolkit: Toolkit | None, bases: Iterable[int]) -> str:
    """'' when the toolkit lists every base, else the legacy reason."""
    if toolkit is None:
        return "no toolkit"
    if not toolkit.nvcc:
        return f"no nvcc in {toolkit.path}"
    if not toolkit.arches:
        return "nvcc --list-gpu-arch printed no arch"
    for base in bases:
        if base not in toolkit.arches:
            return f"its nvcc has no sm_{base}"
    return ""


def _sorted_toolkits(toolkits: Sequence[Toolkit]) -> list[Toolkit]:
    return sorted(
        toolkits, key=lambda item: _version(item.version) or (0, 0), reverse=True
    )


def _find_toolkit(want: str, toolkits: Sequence[Toolkit]) -> Toolkit | None:
    target = want.lower()
    for toolkit in toolkits:
        if toolkit.path.lower() == target:
            return toolkit
    for toolkit in toolkits:
        version = toolkit.version
        if version and (want == version or want == version.split(".")[0]):
            return toolkit
    return None


def _toolkit_names(toolkits: Sequence[Toolkit]) -> str:
    versions = [item.version for item in toolkits if item.version]
    return "CUDA " + ", CUDA ".join(versions) if versions else "none installed"


def _engine_toolkit_notes(bases: Sequence[int]) -> list[str]:
    """The engine's compile window, kept as context next to the build floor."""
    lanes = [base for base in bases if base in ENGINE_TOOLKIT_MIN]
    if not lanes:
        return []
    listed = ", ".join(
        f"sm_{base} from CUDA {ENGINE_TOOLKIT_MIN_TEXT[base]}" for base in lanes
    )
    return [
        f"the engine lane table compiles {listed}, but the supported build "
        f"floor is CUDA 13.0 for every lane >= 100."
    ]


# --------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------
def _resolve_arch_text(
    arch: str | Sequence[str] | None, host: Host
) -> str:
    if arch is None:
        auto = True
    elif isinstance(arch, str):
        auto = arch.strip().lower() in ("", "auto")
    else:
        auto = len([item for item in arch if _text(item).strip()]) == 0
    if auto:
        lane = _lane_from_cc(host.gpu_cc)
        return f"{lane}-real" if lane else ""
    if isinstance(arch, str):
        items = [item.strip() for item in arch.split(";") if item.strip()]
    else:
        items = [item.strip() for item in arch if _text(item).strip()]
    text = ";".join(items)
    # The lab adds -real to the value (dev/AGENTS.md step 2).  A multi-lane list
    # keeps the plain numbers; the Pascal lane strips it back off below.
    if len(items) == 1 and not re.search(r"-(real|virtual)$", items[0]):
        text = items[0] + "-real"
    return text


def _pick_toolkit(
    want: str,
    bases: Sequence[int],
    host: Host,
    needs_sm60: bool,
    blockers: list[str],
    arch_text: str,
) -> Toolkit | None:
    ordered = _sorted_toolkits(host.toolkits)
    pick: Toolkit | None = None
    if not bases:
        return None
    if not want or want.lower() == "auto":
        rule_reason = ""
        for toolkit in ordered:
            if _toolkit_fit(toolkit, bases):
                continue
            rule = toolkit_rule(toolkit.version, bases)
            if rule:
                rule_reason = rule
                continue
            pick = toolkit
            break
        if pick is None:
            if rule_reason:
                blockers.append(
                    f"arch {arch_text} needs a newer CUDA toolkit ({rule_reason}); "
                    f"found {_toolkit_names(ordered)}. Install it, or tick a lane "
                    f"the installed toolkit can build."
                )
            elif needs_sm60:
                blockers.append(
                    f"no installed CUDA toolkit can build arch {arch_text}; "
                    f"install CUDA 12.9, the last 12.x that lists sm_60, sm_61 "
                    f"and sm_70"
                )
            elif bases:
                minimum = min(bases)
                blockers.append(
                    f"no installed CUDA toolkit can build arch {arch_text}; "
                    f"install a CUDA toolkit that lists sm_{minimum}"
                )
        return pick

    pick = _find_toolkit(want, ordered)
    if pick is None:
        if re.search(r"[\\/]", want):
            blockers.append(
                f"the selected CUDA toolkit does not exist: {want}; pick an "
                f"installed one"
            )
        else:
            blockers.append(
                f"CUDA {want} is not installed (found: {_toolkit_names(ordered)}); "
                f"pick one"
            )
        return None
    fit = _toolkit_fit(pick, bases)
    if fit:
        blockers.append(
            f"CUDA {pick.version} cannot build arch {arch_text}: {fit}; pick a "
            f"toolkit that can"
        )
        return pick
    rule = toolkit_rule(pick.version, bases)
    if rule:
        blockers.append(
            f"CUDA {pick.version} cannot build arch {arch_text}: {rule}; pick "
            f"another toolkit"
        )
    return pick


def _choose_generator(
    want: str, needs_sm60: bool, host: Host, pick: Toolkit | None
) -> str:
    if want not in ("auto", "vs", "ninja"):
        want = "auto"
    if want == "ninja":
        return "ninja"
    if want == "vs":
        return "vs"
    if needs_sm60:
        return "ninja"
    if not host.vs_cuda_targets:
        return "ninja"
    if pick is not None and pick.version not in host.vs_cuda_targets:
        return "ninja"
    return "vs"


def _check_arch_rules(
    bases: Sequence[int],
    arch_text: str,
    host: Host,
    os_name: str,
    blockers: list[str],
) -> None:
    if any(60 <= base < 75 for base in bases) and any(base >= 100 for base in bases):
        blockers.append(
            "Pascal and Volta (sm_60, 61, 70) need CUDA 12.x and "
            "Blackwell/RTX 50 (sm_100+) need CUDA 13: one build has one "
            "toolkit, so build those cards separately"
        )
    if 121 in bases and len(bases) > 1:
        blockers.append(
            "GB10 (sm_121) is an aarch64 device: build it alone on that device, "
            "never with another card in one binary"
        )
    for base in bases:
        if base < 60:
            blockers.append(
                f"arch {arch_text} is below compute 6.0; this engine needs a "
                f"card at 6.0 or above"
            )
        if base not in LANES:
            blockers.append(
                f"compute capability {base} is not one of the 12 lanes this "
                f"engine builds; use a supported NVIDIA card"
            )
    if 121 in bases:
        if _is_windows(os_name):
            blockers.append(
                "GB10 (sm_121) runs DGX OS on aarch64, not Windows; build and "
                "run it on that machine."
            )
        elif _host_is_x86(host):
            blockers.append(
                "GB10 (sm_121) is an aarch64 device; build and run the lab on "
                "that machine, not on this x86 host."
            )
    if not _host_is_x86(host):
        for base in bases:
            if base in X86_ONLY_LANES:
                blockers.append(
                    f"this ARM host cannot build sm_{base}: the host program "
                    f"would be ARM and that card takes x86-64. Use sm_90 (GH200) "
                    f"or sm_121 (GB10)."
                )


def _build_command(
    *,
    root: str,
    build_dir: str,
    generator: str,
    arch_out: str,
    sm60_on: bool,
    pick: Toolkit | None,
    floor: str,
    extra_text: str,
    extra_tokens: Sequence[str],
    src_cache: str | None,
) -> list[str]:
    command = ["cmake", "-S", root, "-B", build_dir]
    if generator == "vs":
        command += ["-G", "Visual Studio 17 2022", "-A", "x64"]
    else:
        command += ["-G", "Ninja"]
    command += ["-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON"]
    if arch_out:
        command.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch_out}")
    if sm60_on:
        command.append("-DSTRATA_EXPERIMENTAL_SM60=ON")
    if generator == "ninja" and pick is not None:
        command.append(f"-DCMAKE_CUDA_COMPILER={pick.nvcc}")
        command.append("-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler")
    if src_cache:
        command.append(f"-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP={src_cache}")
    if "STRATA_ISA_FLOOR" not in extra_text:
        command.append("-DGGML_NATIVE=OFF" if floor else "-DGGML_NATIVE=ON")
    if floor and "STRATA_ISA_FLOOR" not in extra_text:
        command.append(f"-DSTRATA_ISA_FLOOR={floor}")
    command += list(extra_tokens)
    return command


def plan(request: BuildRequest, host: Host) -> Plan:
    """Resolve one build request into the exact configure command."""
    notes: list[str] = []
    blockers: list[str] = []
    os_name = _host_os(host, request.os)
    windows = _is_windows(os_name)

    if not host.has_cmake:
        blockers.append(
            "CMake is missing; install CMake 3.24 or newer so the build can "
            "configure"
        )

    # Free text may arrive as a string or an already-split list.
    extra_tokens = _extra_tokens(request.extra)
    extra_text = " ".join(extra_tokens)

    arch_text = _resolve_arch_text(request.arch, host)
    bases = arch_bases(arch_text)
    if not bases:
        blockers.append("no CUDA arch is set; press C and type one such as 86-real")
    if bases:
        _check_arch_rules(bases, arch_text, host, os_name, blockers)

    needs_sm60 = any(base < 75 for base in bases)

    want_toolkit = _text(request.toolkit, "auto").strip() or "auto"
    pick = _pick_toolkit(
        want_toolkit, bases, host, needs_sm60, blockers, arch_text
    )

    gen_want = _text(request.generator, "auto").strip().lower() or "auto"
    generator = _choose_generator(gen_want, needs_sm60, host, pick)

    # Visual Studio only carries the CUDA BuildCustomizations already on disk.
    if generator == "vs" and pick is not None:
        if not host.vs_cuda_targets:
            blockers.append(
                "Visual Studio carries no CUDA build customisation; use ninja"
            )
        elif pick.version not in host.vs_cuda_targets:
            blockers.append(
                f"Visual Studio carries CUDA {', '.join(host.vs_cuda_targets)} "
                f"only, not {pick.version}; use ninja or a toolkit Visual Studio "
                f"carries"
            )

    # Linux has no Visual Studio; the legacy lab forces Ninja there.
    if not windows:
        generator = "ninja"

    needs_vcvars = generator == "ninja" and windows
    if generator == "ninja":
        if not host.has_ninja:
            how = (
                "choco install ninja"
                if windows
                else "your package manager, for example sudo apt install ninja-build"
            )
            blockers.append(
                f"Ninja is missing; install it ({how}) or use the Visual Studio "
                f"generator"
            )
        if windows:
            if not host.has_vcvars:
                blockers.append(
                    "vcvars64.bat is missing; install Visual Studio 2022 Build "
                    "Tools with the C++ workload"
                )
            notes.append(
                "Ninja needs the Visual Studio environment, so the task calls "
                "vcvars64.bat first."
            )

    floor_result = resolve_floor(request.floor, host)
    floor = floor_result.floor
    isa = floor_result.isa
    if floor_result.warning:
        blockers.append(floor_result.warning)
    if floor and "STRATA_ISA_FLOOR" not in extra_text:
        label = _isa_label(floor)
        if floor_result.is_auto:
            notes.append(
                f"this CPU has no AVX2, so the build targets {label} "
                f"(STRATA_ISA_FLOOR={floor})."
            )
        elif len(floor_result.picked) > 1:
            names = " and ".join(
                _isa_label(item)
                for item in sorted(floor_result.picked, key=lambda x: ISA_RANK[x])
            )
            notes.append(
                f"{names} are ticked; the build targets the oldest, {label} "
                f"(STRATA_ISA_FLOOR={floor}), so one engine runs on all of them."
            )
        else:
            notes.append(
                f"the build floor is {label} (STRATA_ISA_FLOOR={floor})."
            )

    pick_text = pick.version if pick is not None else ""
    notes.extend(_engine_toolkit_notes(bases))
    if pick is not None:
        base_min = min(bases) if bases else None
        if needs_sm60 and base_min is not None:
            notes.append(
                f"sm_{base_min} is below 7.5, so CUDA 13.x cannot compile it: "
                f"this plan uses CUDA {pick.version}, the newest toolkit that "
                f"lists the arch."
            )
        if generator == "ninja":
            notes.append(f"the CUDA compiler is {pick.nvcc}.")

    # The Pascal lane passes the bare number, as the proven CUDA 12.4 build did.
    arch_out = arch_text
    if needs_sm60:
        pieces = []
        for piece in arch_text.split(";"):
            item = re.sub(r"-(real|virtual)$", "", piece.strip())
            if item:
                pieces.append(item)
        arch_out = ";".join(pieces)
        if arch_out != arch_text:
            notes.insert(
                0,
                f"the Pascal lane passes arch {arch_out}, not {arch_text}: that "
                f"is the exact form the CUDA 12.4 build was proven with.",
            )

    # Folder: follow the lane unless the user named a folder.  A CMake folder
    # keeps its generator, so Pascal must not reuse the Visual Studio folder.
    if generator == "vs":
        lane_dir = "build-hyper"
    elif pick is not None and pick.version:
        lane_dir = f"build-hyper-ninja-{pick.version}"
    else:
        lane_dir = "build-hyper-ninja"
    dir_name = _text(request.dir).strip()
    if _dir_is_default(dir_name):
        dir_name = lane_dir
    root = _text(request.root).strip() or "."
    build_dir = str(Path(root) / dir_name)

    if any("STRATA_ISA_FLOOR" in token for token in extra_tokens):
        notes.append(
            "the Extra field sets STRATA_ISA_FLOOR, so the CPU picker does not "
            "describe this build."
        )
    if any("STRATA_ALLOW_OLD_CUDA_RTX50" in token for token in extra_tokens):
        notes.append(
            "the Extra field overrides the RTX 50 CUDA guard, so the lane advice "
            "does not describe this build."
        )

    command = _build_command(
        root=root,
        build_dir=build_dir,
        generator=generator,
        arch_out=arch_out,
        sm60_on=needs_sm60,
        pick=pick,
        floor=floor,
        extra_text=extra_text,
        extra_tokens=extra_tokens,
        src_cache=_text(request.src_cache).strip() or None,
    )

    exe_name = "hyper.exe" if windows else "hyper"
    if generator == "vs":
        exe_path = str(Path(build_dir) / "Release" / exe_name)
    else:
        exe_path = str(Path(build_dir) / exe_name)

    jobs = _text(request.jobs).strip() or "2"
    build = ["cmake", "--build", build_dir]
    if generator == "vs":
        build += ["--config", "Release"]
    build += ["--target", "hyper", "--parallel", jobs]

    return Plan(
        command=command,
        build=build,
        blockers=blockers,
        notes=notes,
        build_dir=build_dir,
        exe_path=exe_path,
        needs_vcvars=needs_vcvars,
        arch=arch_text,
        generator=generator,
        toolkit=pick_text,
        floor=floor,
        isa=isa,
    )


# --------------------------------------------------------------------------
# Run config and installed engine path
# --------------------------------------------------------------------------
def engine_path(host: Host) -> str:
    """The installed engine path the legacy lab uses (platform.ps1)."""
    return "build\\hyper.exe" if _is_windows(_host_os(host)) else "build/hyper"


def _field(source: Any, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _int_text(value: Any, default: int | None) -> str:
    try:
        return str(int(str(value).strip()))
    except (TypeError, ValueError):
        return str(default) if default is not None else ""


def _float(value: Any, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def run_config(
    model: Any,
    context: Any,
    kv: Any,
    threads: Any,
    batch: Any,
    draft: Any = None,
    mmproj: Any = None,
    extra: Any = None,
) -> dict[str, Any]:
    """The JSON dict the server takes for one run (runconfig.ps1 shape).

    ``model`` is a model row (mapping or object) with ``gguf`` and optionally
    ``id``, ``name``, ``title``, ``arch``, ``exe``, ``cwd``, ``tokenizer``,
    ``log``, ``port`` and the sampling fields.  ``draft`` is a draft KV format
    (``"q4_0"``), ``False`` for ``--no-draft``, or ``None`` for neither.
    """
    gguf = _text(_field(model, "gguf"))
    args: list[str] = [
        "--model",
        gguf,
        "--max-context",
        _int_text(context, 131072),
        "--kv",
        _text(kv, "q4_0") or "q4_0",
        "--threads",
        _int_text(threads, 6) or "6",
        "--prompt-batch",
        _int_text(batch, 1024) or "1024",
    ]
    if mmproj:
        args += ["--mmproj", _text(mmproj)]
    if draft is False:
        args.append("--no-draft")
    elif draft:
        args += ["--draft-kv", _text(draft)]
    for token in _extra_tokens(extra):
        args.append(token)

    name = _text(
        _field(model, "name")
        or _field(model, "title")
        or _field(model, "id")
        or ""
    )
    title = _text(_field(model, "title") or name)
    cfg: dict[str, Any] = {}
    exe = _text(_field(model, "exe"))
    if exe:
        cfg["exe"] = exe
    launcher_id = _text(_field(model, "id"))
    if launcher_id:
        cfg["launcher_id"] = launcher_id
    cfg["args"] = args
    cwd = _text(_field(model, "cwd"))
    if cwd:
        cfg["cwd"] = cwd
    tokenizer = _text(_field(model, "tokenizer"))
    if tokenizer:
        cfg["tokenizer"] = tokenizer
    cfg["model_name"] = name
    cfg["display_name"] = title
    log = _text(_field(model, "log"))
    if log:
        cfg["log"] = log
    cfg["port"] = _int(_field(model, "port"), 8080)
    cfg["open_browser"] = False
    cfg["sampling"] = {
        "temperature": _float(
            _field(model, "temp", _field(model, "temperature")), 0.0
        ),
        "top_p": _float(_field(model, "top_p"), 1.0),
        "top_k": _int(_field(model, "top_k"), 0),
        "min_p": _float(_field(model, "min_p"), 0.0),
        "presence_penalty": _float(
            _field(model, "presence", _field(model, "presence_penalty")), 0.0
        ),
    }
    arch = _text(_field(model, "arch"))
    if arch:
        cfg["arch"] = arch
    return cfg


__all__ = [
    "ARCH_NAMES",
    "BuildRequest",
    "ENGINE_TOOLKIT_MIN",
    "FloorResult",
    "Host",
    "ISA_LABEL",
    "ISA_RANK",
    "LANES",
    "Plan",
    "Toolkit",
    "arch_bases",
    "detect_host",
    "engine_path",
    "plan",
    "resolve_floor",
    "run_config",
    "split_arg_text",
    "toolkit_rule",
]
