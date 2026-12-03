"""Architecture facts, read from the file and the tables (read-only).

The order and wording are the old Architecture page: FROM THE FILE, SHAPE,
FILE, LAUNCHER.  A missing value is ``-``; nothing is invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
class Architecture:
    title: str
    path: str
    rows: tuple[ArchFact, ...]
    empty_reason: str = ""
    running: str = ""
    shape: tuple[str, ...] = ()
    file_rows: tuple[ArchFact, ...] = ()
    launcher_rows: tuple[ArchFact, ...] = ()
    refused_note: str = ""
    context_rows: tuple[ArchFact, ...] = ()
    legend: str = ""
    refused_action: str = ""


LEGEND = (
    "PROVEN = a run was recorded here.   "
    "COMPILE-VERIFIED = it builds, never ran.   "
    "PENDING = not built or not measured.   "
    "REFUSED = the engine will not load it."
)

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

    Only lane 86 has a run record, on Windows x64 and Linux x64.  Another
    Linux lane compiles at most.  Another Windows lane is unmeasured.  A lane
    this tree never made is refused.  Nothing here invents a run.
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
    if digits == "86":
        return ("PROVEN", "lane 86 has a run record on this rig.")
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
    return datetime.fromtimestamp(stamp).strftime("%d %b %Y %H:%M")


def build_architecture(
    lab: catalog.LabPaths,
    model: Any | None,
    build: catalog.BuildInfo | None = None,
    host: str = "",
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
        )

    experts = "dense: no expert routing"
    if header.experts > 0:
        experts = f"{header.experts} per layer, {header.used} active"
    kv_now = str(getattr(model, "kv", "") or "q4_0")
    rows = (
        ArchFact("family", family or "not supported"),
        ArchFact("file arch", arch or "-"),
        ArchFact("layers", _num(header.layers)),
        ArchFact("width", _num(header.width)),
        ArchFact("experts", experts),
        ArchFact("ffn", _num(header.feed)),
        ArchFact("heads", _num(header.head)),
        ArchFact("native ctx", f"{header.context:,}" if header.context else "-"),
        ArchFact("vocab", f"{header.vocab:,}" if header.vocab else "-"),
        ArchFact(
            "template",
            "in the file (jinja)" if header.chat_template else "not in the file",
        ),
        ArchFact("KV cache", f"{kv_now}   q4_0 is the standard"),
        ArchFact("extra flags", "none"),
    )

    layers = int(header.layers or 0)
    if header.experts > 0:
        shape_line = (
            f"tokens > embed > {layers} x [ attn | router top-k experts | ffn ] "
            "> norm > lm_head"
        )
    else:
        shape_line = (
            f"tokens > embed > {layers} x [ attn | mlp ] > norm > lm_head"
            "   dense, no router"
        )
    shape = (shape_line,)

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
        ArchFact("context", str(getattr(model, "context", "") or "-")),
        ArchFact("family", str(getattr(model, "family", "") or "-")),
        ArchFact("preset", "none"),
        ArchFact("draft", draft),
        ArchFact("port", "-"),
        ArchFact("batch", "-"),
        ArchFact("window", "-"),
        ArchFact("swaps", "-"),
    )
    return Architecture(
        title,
        path,
        rows,
        "",
        "",
        shape,
        file_rows,
        launcher_rows,
        refused,
        context,
        LEGEND,
        refused_action(arch) if refused else "",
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
    "build_architecture",
    "refused_note_text",
]
