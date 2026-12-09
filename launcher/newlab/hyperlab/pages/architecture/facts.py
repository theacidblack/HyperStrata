"""Architecture facts, read from the file and the tables (read-only).

The page draws the model's stack first: the file's own layer shape, the router
and the head, read from the GGUF header.  The file and launcher facts sit below
it.  A missing value is ``-``; nothing is invented and no value is repeated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from hyperlab import catalog
from hyperlab import platform as host_platform
from hyperlab.services import archs, discovery, lane_advice, models


@dataclass(frozen=True)
class ArchFact:
    label: str
    value: str


@dataclass(frozen=True)
class StackRow:
    """One block of the drawn stack: a name, its measured detail, a repeat."""

    label: str
    detail: str = ""
    repeat: str = ""


@dataclass(frozen=True)
class Architecture:
    title: str
    path: str
    rows: tuple[ArchFact, ...]
    empty_reason: str = ""
    running: str = ""
    stack: tuple[StackRow, ...] = ()
    file_rows: tuple[ArchFact, ...] = ()
    launcher_rows: tuple[ArchFact, ...] = ()
    refused_note: str = ""
    context_rows: tuple[ArchFact, ...] = ()
    legend: str = ""
    refused_action: str = ""
    siblings: tuple[tuple[str, str], ...] = ()
    selected_index: int = 0


LEGEND = (
    "PROVEN = a run was recorded here.   "
    "COMPILE-VERIFIED = it builds, never ran.   "
    "PENDING = not built or not measured.   "
    "REFUSED = the engine will not load it."
)

_STACK_DENSE = "mlp"
_STACK_ROUTER = "router"

_OS_TEXT = {"windows": "Windows", "linux": "Linux", "macos": "macOS"}

_REFUSED_ACTION = {
    "inkling2_loop": (
        "use the official 48-layer Inkling 2 Mini file instead; the lab runs that one."
    )
}

_REFUSED_ACTION_DEFAULT = (
    "use a supported file instead: Qwen3.6, Flint or Inkling 2 Mini."
)


def verification(host: str, lane: str) -> tuple[str, str]:
    """(status word, one line why) for a lane on a host.

    A lane is PROVEN only when it is in ``archs.PROVEN_LANES`` (a recorded run).
    Another Linux lane compiles at most.  Another Windows lane is unmeasured.  A
    lane this tree never made is refused.  Nothing here invents a run.
    """
    host = str(host or host_platform.host_os())
    if host == host_platform.MACOS:
        return (
            "REFUSED",
            "macOS is refused: this tree is CUDA, for Windows x64 and Linux x64.",
        )
    match = re.match(r"^\s*(\d+)", str(lane or ""))
    digits = match.group(1) if match else ""
    if digits in ("72", "110"):
        return (
            "REFUSED",
            "a Jetson module needs a build on the device, and that build was never made.",
        )
    if not digits:
        return (
            "PENDING",
            "no lane recorded yet; the Build page picks one from this card.",
        )
    if digits in archs.PROVEN_LANES:
        return ("PROVEN", f"lane {digits} has a run record on this rig.")
    if host == host_platform.WINDOWS:
        return (
            "PENDING",
            f"lane {digits} builds on Windows x64; no run is recorded on it.",
        )
    if host == host_platform.LINUX:
        return (
            "COMPILE-VERIFIED",
            f"lane {digits} compiles on Linux x64; no run is recorded on it.",
        )
    return ("PENDING", f"lane {digits} is not measured on this system.")


def refused_action(arch: str) -> str:
    """What the user can do about a file the engine refuses."""
    return _REFUSED_ACTION.get(str(arch or ""), _REFUSED_ACTION_DEFAULT)


def context_rows(
    lab: catalog.LabPaths,
    host: str = "",
    build: catalog.BuildInfo | None = None,
) -> tuple[ArchFact, ...]:
    """What this PC is, what this build is, and what its lane can actually do."""
    host = str(host or host_platform.host_os())
    build = build if build is not None else catalog.load_build(lab)
    system = _OS_TEXT.get(host, "this system")
    lane = str(getattr(build, "lane", "") or "")
    version = str(getattr(build, "version", "") or "")
    if not getattr(build, "exists", False) or not (lane or version):
        return (
            ArchFact("this pc", f"{system} -- no build recorded yet"),
            ArchFact(
                "this build",
                "none yet. Build page, Enter builds one for the card in this PC.",
            ),
            ArchFact(
                "this lane",
                "PENDING: nothing runs until that build is made.",
            ),
        )
    word, why = verification(host, lane)
    row = lane_advice.lane(lane)
    lane_text = f"{catalog.lane_text(lane)} {row.family}" if row else lane
    version = version or "engine"
    if version in ("hyper", "engine"):
        version = "engine, version not recorded"
    built = str(getattr(build, "engine_mtime", "") or "time unknown")
    return (
        ArchFact("this pc", system),
        ArchFact("this build", f"{version}, built {built}"),
        ArchFact(
            "this lane",
            f"{lane_text} -- {word}: {why}".strip()
            if lane_text
            else "PENDING: no lane recorded yet; the Build page picks one from this card.",
        ),
    )


def _header(model: Any) -> Any:
    gguf = str(getattr(model, "gguf", "") or "")
    if not gguf:
        return None
    return discovery.header_for(gguf)


def _num(value: Any) -> str:
    try:
        number = int(value or 0)
    except (TypeError, ValueError):
        return "-"
    return str(number) if number > 0 else "-"


def _plain(value: Any) -> str:
    """A count with no thousands separator; zero means unknown."""
    try:
        number = int(value or 0)
    except (TypeError, ValueError):
        return "-"
    return str(number) if number > 0 else "-"


def _quant(name: str, fallback: str = "") -> str:
    return fallback or catalog._quant_from_name(name) or "-"


def _size(path: str) -> str:
    try:
        length = Path(path).stat().st_size
    except OSError:
        return "-"
    if length >= 1024 ** 3:
        return f"{length / (1024 ** 3):.1f} GB"
    return f"{length / (1024 ** 2):.0f} MB"


def _modified(path: str) -> str:
    try:
        stamp = Path(path).stat().st_mtime
    except OSError:
        return "-"
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")


def _stack(header: Any, arch: str) -> tuple[StackRow, ...]:
    """The file's real block shape, one row per stack step.

    Nothing is generic: the layer count, router width and head come from the
    header.  Inkling's loop layout says how many slots the core fills.
    """
    layers = int(getattr(header, "layers", 0) or 0)
    experts = int(getattr(header, "experts", 0) or 0)
    used = int(getattr(header, "used", 0) or 0)
    heads = int(getattr(header, "head", 0) or 0)
    feed = int(getattr(header, "feed", 0) or 0)
    width = int(getattr(header, "width", 0) or 0)
    vocab = int(getattr(header, "vocab", 0) or 0)

    rows: list[StackRow] = [StackRow("tokens")]
    rows.append(StackRow("embed", f"{width} wide" if width else ""))
    if layers <= 0:
        block_detail = ""
        repeat = "?"
    else:
        loop = str(arch or "").startswith("inkling2_loop")
        slots = 48 if loop else layers
        repeat = f"x{slots} slots" if loop else f"x{slots}"
        pieces: list[str] = []
        if loop:
            pieces.append(f"core {layers} layers")
        if heads:
            pieces.append(f"{heads} heads")
        if experts:
            router = f"{_STACK_ROUTER} {experts}"
            if used:
                router += f" -> {used}"
            pieces.append(router)
        elif feed:
            pieces.append(f"{_STACK_DENSE} {feed}")
        elif not experts:
            pieces.append(_STACK_DENSE)
        if experts and feed:
            pieces.append(f"ffn {feed}")
        block_detail = " | ".join(pieces)
    rows.append(StackRow("block", block_detail, repeat))
    rows.append(StackRow("norm"))
    rows.append(StackRow("lm_head", f"{vocab} vocab" if vocab else ""))
    return tuple(rows)


def build_architecture(
    lab: catalog.LabPaths,
    model: Any | None,
    build: catalog.BuildInfo | None = None,
    host: str = "",
    siblings: tuple[tuple[str, str], ...] = (),
    selected_index: int = 0,
) -> Architecture:
    host = str(host or host_platform.host_os())
    context = context_rows(lab, host, build)
    if model is None:
        return Architecture(
            "no model",
            "-",
            (),
            "No model yet. Models, O scans a folder; every runnable file appears here.",
            "",
            context_rows=context,
            legend=LEGEND,
            siblings=siblings,
            selected_index=selected_index,
        )
    header = _header(model)
    path = str(getattr(model, "gguf", "") or "")
    arch = str(getattr(header, "arch", "") or getattr(model, "arch", "") or "")
    family_row = models.family_for_arch(arch) if arch else None
    if family_row is None and not arch:
        family_row = models.family_for_key(str(getattr(model, "family", "") or ""))
    family = family_row.display if family_row is not None else "not supported"
    refused = archs.refused_note(arch) if arch else ""
    title = str(getattr(model, "title", "") or getattr(model, "name", "") or "model")

    if not getattr(header, "readable", False):
        reason = (
            "No file to read."
            if not path
            else f"The file has no readable GGUF header: {header.reason if header else 'not read'}"
        )
        return Architecture(
            title,
            path or "no file",
            (),
            reason,
            refused_note=refused,
            context_rows=context,
            legend=LEGEND,
            refused_action=refused_action(arch) if refused else "",
            siblings=siblings,
            selected_index=selected_index,
        )

    kv_now = str(getattr(model, "kv", "") or "q4_0")
    experts = int(getattr(header, "experts", 0) or 0)
    used = int(getattr(header, "used", 0) or 0)
    if experts:
        routing = f"{experts} per layer, {used} active"
    else:
        routing = "dense: no expert routing"
    rows = (
        ArchFact("family", f"{family} (file arch {arch or '-'})"),
        ArchFact("routing", routing),
        ArchFact("native ctx", _plain(getattr(header, "context", 0))),
        ArchFact(
            "template",
            "in the file (jinja)" if header.chat_template else "not in the file",
        ),
        ArchFact("KV cache", kv_now),
    )

    stack = _stack(header, arch)

    pictures = "off"
    mmproj = str(getattr(model, "mmproj", "") or "")
    if mmproj:
        pictures = Path(mmproj).name
    elif getattr(model, "vision", False):
        pictures = "on, no file"
    draft = "on" if int(getattr(model, "nextn", 0) or 0) else "off"
    file_rows = (
        ArchFact("size", _size(path)),
        ArchFact("modified", _modified(path)),
        ArchFact("quant", _quant(title, str(getattr(model, "quant", "") or ""))),
        ArchFact("pictures", pictures),
    )
    launcher_rows = (
        ArchFact("context", _plain(getattr(model, "context", 0)) or "-"),
        ArchFact("draft", draft),
    )
    return Architecture(
        title,
        path,
        rows,
        "",
        "",
        stack,
        file_rows,
        launcher_rows,
        refused,
        context,
        LEGEND,
        refused_action(arch) if refused else "",
        siblings,
        selected_index,
    )


def refused_note_text() -> str:
    """Every refused architecture, with its one-sentence note."""
    notes = []
    for row in archs.arch_table():
        for name in row.refused:
            note = archs.refused_note(name)
            if note and note not in notes:
                notes.append(f"{name}: {note}")
    return "   ".join(notes)


__all__ = [
    "ArchFact",
    "Architecture",
    "LEGEND",
    "StackRow",
    "build_architecture",
    "refused_note_text",
]
