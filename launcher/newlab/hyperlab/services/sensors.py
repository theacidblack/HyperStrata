"""Heat sensors: nvidia-smi for the card, OS counters for the CPU and RAM.

No reading is ever guessed.  A missing ``nvidia-smi``, an older driver, a slow
query or an unreadable counter leaves the row empty with one reason sentence,
while every other row keeps drawing.  CPU temperature is not exposed by either
source on Windows, so that row always says why it is empty.

Tests inject ``run``, ``cpu_reader`` and ``mem_reader``; no subprocess and no
hardware is touched.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .. import platform

NVIDIA_TIMEOUT_S = 0.5
SAMPLE_SECONDS = 1.0
HISTORY_LEN = 60

RunResult = tuple[int, str, str]
Runner = Callable[[Sequence[str], float], RunResult]
CpuReader = Callable[[], tuple[float | None, str]]
MemReader = Callable[[], tuple[float | None, float | None, str]]

_NVIDIA_FIELDS = (
    "name",
    "driver_version",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
    "power.limit",
    "temperature.gpu",
)
_NA = {"[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]", "unknown error"}


def _temp_reason() -> str:
    """What this OS was asked for, and why no CPU temperature came back."""
    host = platform.host_os()
    if host == platform.WINDOWS:
        return "not available: Windows performance counters expose no CPU temperature"
    if host == platform.MACOS:
        return "not available: no CPU temperature reader for macOS yet"
    return "not available: no reading from /sys/class/thermal or /sys/class/hwmon"


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class GpuInfo:
    name: str = ""
    driver: str = ""
    busy: float | None = None
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    temp_c: float | None = None
    reason: str = ""

    @property
    def vram_percent(self) -> float | None:
        if self.vram_used_mib is None or not self.vram_total_mib:
            return None
        return max(0.0, min(100.0, self.vram_used_mib / self.vram_total_mib * 100))

    @property
    def power_percent(self) -> float | None:
        if self.power_w is None or not self.power_limit_w:
            return None
        return max(0.0, min(100.0, self.power_w / self.power_limit_w * 100))

    def vram_text(self) -> str:
        if self.vram_used_mib is None or self.vram_total_mib is None:
            return "n/a"
        return f"{self.vram_used_mib / 1024:.1f} / {self.vram_total_mib / 1024:.1f} GB"

    def power_text(self) -> str:
        if self.power_w is None:
            return "n/a"
        limit = f" / {self.power_limit_w:.0f} W" if self.power_limit_w else " W"
        return f"{self.power_w:.0f}{limit}"


@dataclass(frozen=True)
class CpuInfo:
    percent: float | None = None
    cores: int | None = None
    threads: int | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    temp_c: float | None = None
    cores_reason: str = ""
    ram_reason: str = ""
    temp_reason: str = field(default_factory=lambda: _temp_reason())

    @property
    def ram_percent(self) -> float | None:
        if self.ram_used_gb is None or not self.ram_total_gb:
            return None
        return max(0.0, min(100.0, self.ram_used_gb / self.ram_total_gb * 100))

    def ram_text(self) -> str:
        if self.ram_used_gb is None or self.ram_total_gb is None:
            return "n/a"
        return f"{self.ram_used_gb:.1f} / {self.ram_total_gb:.1f} GB"

    def cores_text(self) -> str:
        if self.cores and self.threads:
            return f"{self.cores} cores, {self.threads} threads"
        if self.threads:
            return f"{self.threads} threads"
        return "n/a"


@dataclass(frozen=True)
class HeatSnapshot:
    taken_at: float
    gpu: GpuInfo
    cpu: CpuInfo
    history: tuple[tuple[float | None, float | None], ...] = ()
    reason: str = ""


# --------------------------------------------------------------------------
# nvidia-smi
# --------------------------------------------------------------------------
def parse_nvidia_smi(text: str) -> tuple[GpuInfo, str]:
    """One CSV row per card; the first card is the lab's card."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < len(_NVIDIA_FIELDS):
            continue

        def number(index: int) -> float | None:
            value = cells[index].lower()
            if value in _NA or not value:
                return None
            match = re.search(r"-?\d+(?:\.\d+)?", cells[index])
            return float(match.group(0)) if match else None

        return (
            GpuInfo(
                name=cells[0],
                driver=cells[1] if cells[1].lower() not in _NA else "",
                busy=number(2),
                vram_used_mib=number(3),
                vram_total_mib=number(4),
                power_w=number(5),
                power_limit_w=number(6),
                temp_c=number(7),
            ),
            "",
        )
    return GpuInfo(), "nvidia-smi printed no card"


def query_command() -> list[str]:
    return [
        "nvidia-smi",
        f"--query-gpu={','.join(_NVIDIA_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]


def run_program(argv: Sequence[str], timeout: float) -> RunResult:
    try:
        result = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except OSError as exc:
        return -1, "", str(exc)
    return int(result.returncode or 0), result.stdout or "", result.stderr or ""


def read_gpu(
    run: Runner | None = None,
    which: Callable[[str], str | None] | None = None,
) -> GpuInfo:
    run = run or run_program
    which = which or shutil.which
    if which("nvidia-smi") is None:
        return GpuInfo(reason="nvidia-smi is not on PATH")
    started = time.monotonic()
    code, out, err = run(query_command(), NVIDIA_TIMEOUT_S)
    elapsed = time.monotonic() - started
    if elapsed > NVIDIA_TIMEOUT_S:
        return GpuInfo(reason=f"nvidia-smi did not answer in {NVIDIA_TIMEOUT_S:.1f} s")
    if code == -1 and err == "timeout":
        return GpuInfo(reason=f"nvidia-smi did not answer in {NVIDIA_TIMEOUT_S:.1f} s")
    if code != 0:
        reason = (err or out).strip().splitlines()
        return GpuInfo(reason=f"nvidia-smi failed: {reason[0] if reason else f'code {code}'}")
    info, reason = parse_nvidia_smi(out)
    if reason and not info.reason:
        info = GpuInfo(reason=reason)
    return info


# --------------------------------------------------------------------------
# CPU and RAM, Windows and Linux
# --------------------------------------------------------------------------
_WIN_LAST: dict[str, int] = {}


def _windows_cpu() -> tuple[float | None, str]:
    try:
        import ctypes

        idle = ctypes.c_ulonglong()
        kernel = ctypes.c_ulonglong()
        user = ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None, "GetSystemTimes failed"
        total = kernel.value + user.value
        previous = _WIN_LAST.get("total")
        previous_idle = _WIN_LAST.get("idle")
        _WIN_LAST["total"] = total
        _WIN_LAST["idle"] = idle.value
        if previous is None or previous_idle is None or total <= previous:
            return None, "first counter read"
        busy = (total - previous) - (idle.value - previous_idle)
        return max(0.0, min(100.0, busy * 100.0 / (total - previous))), ""
    except Exception as exc:  # noqa: BLE001 - the row says why it is empty
        return None, f"CPU counter failed ({type(exc).__name__})"


def _linux_cpu() -> tuple[float | None, str]:
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            line = handle.readline()
        parts = [int(part) for part in line.split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        previous = _WIN_LAST.get("total")
        previous_idle = _WIN_LAST.get("idle")
        _WIN_LAST["total"] = total
        _WIN_LAST["idle"] = idle
        if previous is None or previous_idle is None or total <= previous:
            return None, "first counter read"
        return max(0.0, min(100.0, (1 - (idle - previous_idle) / (total - previous)) * 100)), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"CPU counter failed ({type(exc).__name__})"


def _windows_mem() -> tuple[float | None, float | None, str]:
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None, None, "GlobalMemoryStatusEx failed"
        total = status.total_phys / (1024 ** 3)
        used = (status.total_phys - status.avail_phys) / (1024 ** 3)
        return used, total, ""
    except Exception as exc:  # noqa: BLE001
        return None, None, f"memory counter failed ({type(exc).__name__})"


def _linux_mem() -> tuple[float | None, float | None, str]:
    try:
        values: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if rest.strip():
                    values[key] = int(rest.split()[0])
        total = values.get("MemTotal", 0) / (1024 ** 2)
        available = values.get("MemAvailable", 0) / (1024 ** 2)
        if not total:
            return None, None, "/proc/meminfo has no MemTotal"
        return total - available, total, ""
    except Exception as exc:  # noqa: BLE001
        return None, None, f"memory counter failed ({type(exc).__name__})"


def _windows_counts() -> tuple[int | None, int | None]:
    try:
        import ctypes

        count = ctypes.windll.kernel32.GetActiveProcessorCount(-1)
        return None, int(count) if count else None
    except Exception:  # noqa: BLE001
        return None, None


def _linux_counts() -> tuple[int | None, int | None]:
    try:
        cores = 0
        threads = 0
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("processor"):
                threads += 1
            elif line.startswith("cpu cores"):
                cores = max(cores, int(line.split(":", 1)[1].strip()))
        return (cores or None), (threads or None)
    except Exception:  # noqa: BLE001
        return None, None


def read_cpu_ram(
    cpu_reader: CpuReader | None = None,
    mem_reader: MemReader | None = None,
    counts: Callable[[], tuple[int | None, int | None]] | None = None,
) -> CpuInfo:
    windows = platform.is_windows()
    cpu_reader = cpu_reader or (_windows_cpu if windows else _linux_cpu)
    mem_reader = mem_reader or (_windows_mem if windows else _linux_mem)
    counts = counts or (_windows_counts if windows else _linux_counts)
    percent, cpu_reason = cpu_reader()
    used, total, mem_reason = mem_reader()
    cores, threads = counts()
    return CpuInfo(
        percent=percent,
        cores=cores,
        threads=threads,
        ram_used_gb=round(used, 1) if used is not None else None,
        ram_total_gb=round(total, 1) if total is not None else None,
        cores_reason=cpu_reason if cores is None and threads is None else "",
        ram_reason=mem_reason if used is None else "",
    )


# --------------------------------------------------------------------------
# One sampler with a one-minute history
# --------------------------------------------------------------------------
class HeatSampler:
    """Reads the card and the OS once per call and keeps the last minute."""

    def __init__(
        self,
        history_len: int = HISTORY_LEN,
        run: Runner | None = None,
        which: Callable[[str], str | None] | None = None,
        cpu_reader: CpuReader | None = None,
        mem_reader: MemReader | None = None,
        counts: Callable[[], tuple[int | None, int | None]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run = run
        self._which = which
        self._cpu_reader = cpu_reader
        self._mem_reader = mem_reader
        self._counts = counts
        self._clock = clock
        self._history: deque[tuple[float | None, float | None]] = deque(maxlen=history_len)
        self.snapshot = HeatSnapshot(0.0, GpuInfo(), CpuInfo(), (), "no reading yet")

    def sample(self) -> HeatSnapshot:
        gpu = read_gpu(self._run, self._which)
        cpu = read_cpu_ram(self._cpu_reader, self._mem_reader, self._counts)
        now = self._clock()
        self._history.append((gpu.busy, gpu.temp_c))
        reasons = [reason for reason in (gpu.reason, cpu.ram_reason, cpu.cores_reason) if reason]
        self.snapshot = HeatSnapshot(now, gpu, cpu, tuple(self._history), "; ".join(reasons))
        return self.snapshot

    def reset_history(self) -> None:
        self._history.clear()
        self.snapshot = HeatSnapshot(self._clock(), self.snapshot.gpu, self.snapshot.cpu, ())

    def history(self) -> tuple[tuple[float | None, float | None], ...]:
        return tuple(self._history)


# --------------------------------------------------------------------------
# Drawing helpers (plain text, no widget knowledge)
# --------------------------------------------------------------------------
_LEVELS = " .:-=+*#%@"


def sparkline(values: Sequence[float | None], width: int = 40, top: float = 100.0) -> str:
    """One row of glyphs; a gap stays blank and is never drawn as zero."""
    if not values:
        return ""
    recent = list(values)[-width:]
    chars = []
    for value in recent:
        if value is None or top <= 0:
            chars.append(" ")
            continue
        index = int(max(0.0, min(1.0, value / top)) * (len(_LEVELS) - 1))
        chars.append(_LEVELS[index])
    return "".join(chars)


def peaks(history: Sequence[tuple[float | None, float | None]]) -> tuple[float | None, float | None, float | None]:
    busy = [item[0] for item in history if item[0] is not None]
    temp = [item[1] for item in history if item[1] is not None]
    return (
        max(busy) if busy else None,
        max(temp) if temp else None,
        min(temp) if temp else None,
    )


# --------------------------------------------------------------------------
# One sampler for the live app (pages are mounted without arguments)
# --------------------------------------------------------------------------
_SAMPLER: HeatSampler | None = None


def get_sampler() -> HeatSampler:
    global _SAMPLER
    if _SAMPLER is None:
        _SAMPLER = HeatSampler()
    return _SAMPLER


def install_sampler(sampler: HeatSampler | None) -> None:
    global _SAMPLER
    _SAMPLER = sampler


def reset_sampler() -> None:
    install_sampler(None)


__all__ = [
    "HISTORY_LEN",
    "SAMPLE_SECONDS",
    "CpuInfo",
    "GpuInfo",
    "HeatSampler",
    "HeatSnapshot",
    "get_sampler",
    "install_sampler",
    "parse_nvidia_smi",
    "peaks",
    "read_cpu_ram",
    "read_gpu",
    "reset_sampler",
    "sparkline",
]
