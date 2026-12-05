"""CPU topology facts, read once and never guessed.

The legacy lab read one mask per core through the old
``GetLogicalProcessorInformation`` call and refused any machine above 64
logical processors.  This module reads the modern Windows call
(``GetLogicalProcessorInformationEx``) for one entry per physical core with its
efficiency class, SMT flag and every processor-group mask, and on Linux reads
``sysfs``: ``core_id``, ``physical_package_id``, the sibling list and capacity.

Everything here is read-only and never raises.  A failed read returns a
topology with ``pinning_available`` false and one plain sentence saying why.

The pin itself is a logical processor mask, chosen once in Settings and held by
``pin_selection``.  This module only reports the facts that choice is shown
against: the core count, the thread count and the logical processors of each
core.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import platform as host_platform

PINNED_WORD = "pinning is available: one logical processor mask can be set"
UNAVAILABLE_WORD = "pinning stays off: the CPU layout could not be read"
UNKNOWN_KIND = "?"


@dataclass(frozen=True)
class CoreInfo:
    """One physical core: index in order, group, its logical processors, class."""

    index: int
    group: int
    threads: tuple[int, ...]
    kind: str = UNKNOWN_KIND
    efficiency: int = 0

    @property
    def primary(self) -> int:
        return self.threads[0] if self.threads else -1


@dataclass(frozen=True)
class Topology:
    cores: tuple[CoreInfo, ...] = ()
    logical: int = 0
    groups: int = 0
    source: str = "none"
    pinning_available: bool = False
    pinning_reason: str = UNAVAILABLE_WORD
    note: str = ""

    @property
    def core_count(self) -> int:
        return len(self.cores)

    @property
    def thread_count(self) -> int:
        return sum(len(core.threads) for core in self.cores)

    @property
    def hybrid(self) -> bool:
        return len({core.kind for core in self.cores}) > 1

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for core in self.cores:
            counts[core.kind] = counts.get(core.kind, 0) + 1
        return counts

    def threads_of(self, indices: Iterable[int]) -> tuple[int, ...]:
        wanted = set(indices)
        return tuple(core.primary for core in self.cores if core.index in wanted)

    def all_threads(self) -> tuple[int, ...]:
        return tuple(core.primary for core in self.cores)

    def primary_for(self, index: int) -> int:
        if 0 <= index < len(self.cores):
            return self.cores[index].primary
        return -1

    def core_for_thread(self, thread: int) -> int:
        for core in self.cores:
            if thread in core.threads:
                return core.index
        return -1

    def describe_classes(self) -> str:
        counts = self.class_counts()
        parts = [f"{kind} {counts[kind]}" for kind in ("P", "E", UNKNOWN_KIND) if counts.get(kind)]
        return ", ".join(parts) if parts else "no cores"


# --------------------------------------------------------------------------
# Assemble one topology from parsed facts
# --------------------------------------------------------------------------
def _kind_from_efficiency(efficiencies: Sequence[int]) -> list[str]:
    values = list(efficiencies)
    if not values or len(set(values)) <= 1:
        return [UNKNOWN_KIND for _ in values]
    top = max(values)
    return ["P" if value == top else "E" for value in values]


def _assemble(
    raw: Sequence[tuple[int, Sequence[int], str, int]],
    logical: int,
    groups: int,
    source: str,
) -> Topology:
    """Sort cores by their lowest thread, reindex, then decide pinning."""
    cleaned: list[tuple[int, tuple[int, ...], str, int]] = []
    for group, threads, kind, efficiency in raw:
        ordered = tuple(sorted({int(thread) for thread in threads if int(thread) >= 0}))
        if ordered:
            cleaned.append((int(group), ordered, kind, int(efficiency)))
    cleaned.sort(key=lambda item: (item[1][0], item[0]))
    cores = tuple(
        CoreInfo(index=index, group=group, threads=threads, kind=kind, efficiency=efficiency)
        for index, (group, threads, kind, efficiency) in enumerate(cleaned)
    )
    if not cores:
        return Topology(
            logical=max(0, logical),
            groups=max(0, groups),
            source=source,
            pinning_available=False,
            pinning_reason="this CPU did not report a core layout, so pinning stays off",
        )
    groups = max(groups, len({core.group for core in cores}))
    logical = logical or sum(len(core.threads) for core in cores)
    available = True
    reason = ""
    note = PINNED_WORD
    if source == "windows" and (groups > 1 or logical > 64):
        available = False
        reason = (
            "this CPU has more than 64 logical processors, and the engine pins "
            "inside one processor group, so pinning stays off"
        )
        note = "the core map is shown, but the run carries no pin list"
    return Topology(
        cores=cores,
        logical=logical,
        groups=groups,
        source=source,
        pinning_available=available,
        pinning_reason=reason,
        note=note,
    )


def unavailable(reason: str = UNAVAILABLE_WORD) -> Topology:
    return Topology(pinning_available=False, pinning_reason=reason, note="the run still starts")


# --------------------------------------------------------------------------
# Fake-data parsers used by the tests and by both readers
# --------------------------------------------------------------------------
def parse_windows(
    entries: Sequence[dict[str, Any]],
    groups: int = 1,
    logical: int = 0,
) -> Topology:
    """One entry per physical core: efficiency, SMT flag, its logical processors.

    An entry may carry ``threads`` (one group) or ``groups`` as a list of
    ``{"group": int, "threads": [...]}``.
    """
    raw: list[tuple[int, Sequence[int], str, int]] = []
    efficiencies = [int(entry.get("efficiency", 0) or 0) for entry in entries]
    kinds = _kind_from_efficiency(efficiencies)
    for entry, kind in zip(entries, kinds):
        efficiency = int(entry.get("efficiency", 0) or 0)
        masks = entry.get("groups")
        if isinstance(masks, list) and masks:
            for mask in masks:
                group = int(mask.get("group", 0) or 0)
                threads = [int(item) for item in mask.get("threads", [])]
                raw.append((group, threads, kind, efficiency))
        else:
            threads = [int(item) for item in entry.get("threads", [])]
            group = int(entry.get("group", 0) or 0)
            raw.append((group, threads, kind, efficiency))
    return _assemble(raw, logical, groups, "windows")


def parse_linux(
    records: Sequence[dict[str, Any]],
    allowed: Sequence[int] | None = None,
    classes: dict[int, str] | None = None,
) -> Topology:
    """Records of one logical processor each, as sysfs reports them."""
    if allowed is not None:
        allowed_set = {int(item) for item in allowed}
        records = [record for record in records if int(record.get("cpu", -1)) in allowed_set]
    by_core: dict[tuple[int, int], dict[str, Any]] = {}
    for record in records:
        cpu = int(record.get("cpu", -1))
        if cpu < 0:
            continue
        package = int(record.get("package", 0) or 0)
        core_id = record.get("core_id")
        key = (package, int(core_id) if core_id is not None else cpu)
        item = by_core.setdefault(key, {"threads": [], "capacity": None, "kind": ""})
        item["threads"].append(cpu)
        capacity = record.get("capacity")
        if capacity is not None:
            try:
                value = int(capacity)
                item["capacity"] = value if item["capacity"] is None else max(item["capacity"], value)
            except (TypeError, ValueError):
                pass
        if classes and cpu in classes:
            item["kind"] = classes[cpu]
    capacities = [item["capacity"] for item in by_core.values() if item["capacity"] is not None]
    top = max(capacities) if capacities else 0
    same = bool(capacities) and len(set(capacities)) == 1
    raw: list[tuple[int, Sequence[int], str, int]] = []
    for (package, _core_id), item in by_core.items():
        kind = str(item.get("kind") or "")
        capacity = int(item.get("capacity") or 0)
        if not kind:
            if top and not same:
                kind = "E" if capacity and capacity < top * 9 // 10 else "P"
            else:
                kind = UNKNOWN_KIND
        raw.append((package, item["threads"], kind, capacity))
    logical = len({int(record.get("cpu", -1)) for record in records})
    groups = len({int(record.get("package", 0) or 0) for record in records})
    return _assemble(raw, logical, groups, "linux")


# --------------------------------------------------------------------------
# Real readers
# --------------------------------------------------------------------------
def read_topology() -> Topology:
    """Read this PC once; a failure is a sentence, never a traceback."""
    try:
        if host_platform.is_windows():
            return _read_windows()
        return _read_linux()
    except Exception:  # noqa: BLE001 - topology is optional data
        return unavailable()


def _read_windows() -> Topology:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.GetLogicalProcessorInformationEx
    query.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    query.restype = wintypes.BOOL
    size = wintypes.DWORD(0)
    query(0, None, ctypes.byref(size))
    if not size.value:
        return unavailable("this PC did not report its processor layout, so pinning stays off")
    buffer = ctypes.create_string_buffer(size.value)
    if not query(0, buffer, ctypes.byref(size)):
        return unavailable("the processor layout call failed, so pinning stays off")
    data = buffer.raw[: size.value]
    pointer = ctypes.sizeof(ctypes.c_void_p)
    affinity = pointer + 8
    entries: list[dict[str, Any]] = []
    offset = 0
    while offset + 8 <= len(data):
        relationship, length = struct.unpack_from("<II", data, offset)
        if length < 8:
            break
        if relationship == 0:
            payload = data[offset + 8 : offset + length]
            if len(payload) >= 24:
                flags = payload[0]
                efficiency = payload[1]
                group_count = struct.unpack_from("<H", payload, 22)[0]
                masks: list[dict[str, Any]] = []
                for index in range(group_count):
                    base = 24 + index * affinity
                    if base + affinity > len(payload):
                        break
                    mask = int.from_bytes(payload[base : base + pointer], "little")
                    group = struct.unpack_from("<H", payload, base + pointer)[0]
                    threads = [group * 64 + bit for bit in range(64) if (mask >> bit) & 1]
                    if threads:
                        masks.append({"group": group, "threads": threads})
                entries.append(
                    {"efficiency": efficiency, "smt": bool(flags & 1), "groups": masks}
                )
        offset += length
    try:
        groups = int(kernel32.GetActiveProcessorGroupCount())
    except Exception:  # noqa: BLE001
        groups = 1
    logical = 0
    try:
        for group in range(max(1, groups)):
            logical += int(kernel32.GetActiveProcessorCount(group))
    except Exception:  # noqa: BLE001
        logical = 0
    topology = parse_windows(entries, groups, logical)
    if topology.core_count < 1:
        return unavailable("this PC did not report a core layout, so pinning stays off")
    return topology


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def parse_cpu_list(text: str) -> tuple[int, ...]:
    """Parse a Linux cpu list such as ``0-3,8,10-11``."""
    out: list[int] = []
    for part in str(text or "").replace("\n", "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, _, right = part.partition("-")
            try:
                start, end = int(left), int(right)
            except ValueError:
                continue
            out.extend(range(start, end + 1))
        else:
            try:
                out.append(int(part))
            except ValueError:
                continue
    return tuple(sorted(set(out)))


def _read_cpu_classes(base: Path) -> dict[int, str]:
    classes: dict[int, str] = {}
    for folder, kind in (("cpu_core", "P"), ("cpu_atom", "E")):
        for parent in (base / folder, base.parent / folder):
            path = parent / "cpus"
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            for cpu in parse_cpu_list(text):
                classes.setdefault(cpu, kind)
            break
    return classes


def _read_linux() -> Topology:
    try:
        allowed = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        allowed = list(range(os.cpu_count() or 0))
    if not allowed:
        return unavailable("this PC did not report its processor layout, so pinning stays off")
    base = Path("/sys/devices/system/cpu")
    classes = _read_cpu_classes(base)
    records: list[dict[str, Any]] = []
    for cpu in allowed:
        folder = base / f"cpu{cpu}"
        topology_dir = folder / "topology"
        core_id = _read_int(topology_dir / "core_id")
        package = _read_int(topology_dir / "physical_package_id")
        siblings = ()
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                siblings = parse_cpu_list((topology_dir / name).read_text(encoding="utf-8"))
            except OSError:
                continue
            if siblings:
                break
        capacity = _read_int(folder / "cpu_capacity")
        if capacity is None:
            capacity = _read_int(folder / "cpufreq" / "cpuinfo_max_freq")
        records.append(
            {
                "cpu": cpu,
                "core_id": core_id,
                "package": package or 0,
                "capacity": capacity,
                "siblings": siblings or (cpu,),
            }
        )
    topology = parse_linux(records, allowed, classes)
    if topology.core_count < 1:
        return unavailable("this PC did not report a core layout, so pinning stays off")
    return topology


def platform_note() -> str:
    host = host_platform.host_os()
    if host == host_platform.WINDOWS:
        return "Windows"
    if host == host_platform.MACOS:
        return "Darwin"
    return "Linux"


__all__ = [
    "CoreInfo",
    "PINNED_WORD",
    "Topology",
    "UNAVAILABLE_WORD",
    "UNKNOWN_KIND",
    "parse_cpu_list",
    "parse_linux",
    "parse_windows",
    "platform_note",
    "read_topology",
    "unavailable",
]
