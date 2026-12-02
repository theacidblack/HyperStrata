"""CPU topology and the core/thread selection, read once and never guessed.

The legacy lab read one mask per core through the old
``GetLogicalProcessorInformation`` call and refused any machine above 64
logical processors.  This module reads the modern Windows call
(``GetLogicalProcessorInformationEx``) for one entry per physical core with its
efficiency class, SMT flag and every processor-group mask, and on Linux reads
``sysfs``: ``core_id``, ``physical_package_id``, the sibling list and capacity.

Everything here is read-only and never raises.  A failed read returns a
topology with ``pinning_available`` false and one plain sentence saying why.

Caps keep the owner rule from the legacy lab:

* physical cores: at most 80 percent of them, and two cores stay with the
  system, floor 1 so the picker always offers a run;
* logical processors: leave at least four to the system, floor 1.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import platform as host_platform

PINNED_WORD = "pinning is available: one thread per chosen core"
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


@dataclass(frozen=True)
class Selection:
    """What the run config will carry for one mode."""

    mode: str
    cores: tuple[int, ...]
    threads: tuple[int, ...]
    core_cap: int
    thread_cap: int
    flags: tuple[str, ...] = ()
    note: str = ""

    @property
    def flag_text(self) -> str:
        return " ".join(self.flags)

    @property
    def count_text(self) -> str:
        if self.mode == "threads":
            return f"{len(self.threads)} threads"
        return f"{len(self.cores)} cores"


MODES = ("auto", "all", "cores", "threads")
MODE_LABELS = {
    "auto": "auto (the last cores, at most 8)",
    "all": "all allowed cores",
    "cores": "fixed cores",
    "threads": "fixed threads",
}


def core_cap(topology: Topology) -> int:
    """80 percent of the physical cores, two left for the system, floor 1."""
    count = topology.core_count
    if count < 1:
        return 1
    by_share = count * 4 // 5
    by_reserve = count - 2
    cap = max(1, min(by_share, by_reserve))
    return max(1, min(cap, count))


def thread_cap(topology: Topology) -> int:
    """Four logical processors stay with the system, floor 1."""
    return max(1, topology.thread_count - 4)


def default_cores(topology: Topology) -> tuple[int, ...]:
    """The last cores from index 2, capped at 8, exactly as the legacy lab."""
    count = topology.core_count
    if count < 1:
        return ()
    cap = core_cap(topology)
    want = min(cap, 8)
    start = max(2, count - want)
    chosen = tuple(range(start, count))[:want]
    return chosen or (count - 1,)


def default_threads(topology: Topology) -> tuple[int, ...]:
    return topology.threads_of(default_cores(topology))


def system_cores(topology: Topology) -> int:
    """How many of the lowest cores stay with the system: two, on a CPU of three or more."""
    return 2 if topology.core_count > 2 else 0


def takes_system_core(topology: Topology, mode: Any, values: Sequence[int]) -> bool:
    """Whether a saved pin asks for one of the cores the system keeps."""
    chosen = _clean_ints(values)
    reserve = system_cores(topology)
    if not chosen or reserve == 0 or not topology.pinning_available:
        return False
    if normalize_mode(mode) == "threads":
        taken = {topology.core_for_thread(thread) for thread in chosen}
    else:
        taken = set(chosen)
    return any(0 <= core < reserve for core in taken)


def repair_pin(topology: Topology, mode: Any, values: Sequence[int]) -> tuple[tuple[int, ...], str]:
    """A saved pin that takes a system core is replaced by the default cores.

    The lowest cores carry the operating system, the display driver and the
    lab's own window.  An engine pinned there competes with all of it, every
    round measures slower, the guess window closes early and the answer rate
    falls.  The recorded fast run pinned the last six cores with ``--cpu-cores``
    and nothing else.
    """
    chosen_mode = normalize_mode(mode)
    chosen = _clean_ints(values)
    if not takes_system_core(topology, chosen_mode, chosen):
        return chosen, chosen_mode
    return default_cores(topology), "cores"


def normalize_mode(mode: Any) -> str:
    text = str(mode or "").strip().lower()
    return text if text in MODES else "auto"


def _clean_ints(values: Iterable[Any]) -> tuple[int, ...]:
    out: list[int] = []
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number not in out:
            out.append(number)
    return tuple(sorted(out))


def _core_selection(topology: Topology, wanted: Sequence[int]) -> tuple[int, ...]:
    count = topology.core_count
    valid = tuple(index for index in wanted if 0 <= index < count)
    if not valid:
        return default_cores(topology)
    return valid[: core_cap(topology)]


def _thread_selection(topology: Topology, wanted: Sequence[int]) -> tuple[int, ...]:
    known = {core.primary for core in topology.cores}
    known.update(thread for core in topology.cores for thread in core.threads)
    valid = tuple(thread for thread in wanted if thread in known)
    if not valid:
        return default_threads(topology)
    # The core cap still applies: four threads that share two cores take two
    # cores away from the system, not four.
    cores: set[int] = set()
    limited: list[int] = []
    cap = core_cap(topology)
    for thread in valid:
        index = topology.core_for_thread(thread)
        if index < 0:
            continue
        if index not in cores and len(cores) >= cap:
            continue
        cores.add(index)
        limited.append(thread)
    limited = limited[: thread_cap(topology)]
    return tuple(limited) or default_threads(topology)


def resolve_selection(
    topology: Topology,
    mode: Any,
    cores: Sequence[int] = (),
    threads: Sequence[int] = (),
) -> Selection:
    """Mode plus a saved list to the exact core list, thread list and flags."""
    chosen_mode = normalize_mode(mode)
    cap_core = core_cap(topology)
    cap_thread = thread_cap(topology)
    if chosen_mode == "all":
        core_list = tuple(range(cap_core))
        thread_list = topology.threads_of(core_list)
        flags = ("--cpu-cores", ",".join(str(index) for index in core_list))
    elif chosen_mode == "threads":
        thread_list = _thread_selection(topology, _clean_ints(threads))
        core_list = tuple(
            sorted({topology.core_for_thread(t) for t in thread_list if topology.core_for_thread(t) >= 0})
        )
        flags = ("--cpu-threads", ",".join(str(thread) for thread in thread_list))
    else:
        saved = _clean_ints(cores)
        if chosen_mode == "auto" or not saved:
            core_list = default_cores(topology)
        else:
            core_list = _core_selection(topology, saved)
        thread_list = topology.threads_of(core_list)
        flags = ("--cpu-cores", ",".join(str(index) for index in core_list))
    note = (
        f"at most {cap_core} cores: 80% rule, two cores stay with the system"
        if topology.core_count >= 3
        else "few cores: the system reserve cannot be met on this CPU"
    )
    if chosen_mode == "threads":
        note = f"at most {cap_thread} threads: four logical processors stay with the system"
    return Selection(
        mode=chosen_mode,
        cores=core_selection_tuple(core_list),
        threads=thread_list,
        core_cap=cap_core,
        thread_cap=cap_thread,
        flags=flags,
        note=note,
    )


def core_selection_tuple(values: Iterable[int]) -> tuple[int, ...]:
    return tuple(sorted(set(int(value) for value in values)))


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
    "MODES",
    "MODE_LABELS",
    "Selection",
    "Topology",
    "UNKNOWN_KIND",
    "core_cap",
    "core_selection_tuple",
    "default_cores",
    "default_threads",
    "normalize_mode",
    "parse_cpu_list",
    "parse_linux",
    "parse_windows",
    "platform_note",
    "read_topology",
    "resolve_selection",
    "thread_cap",
    "unavailable",
]
