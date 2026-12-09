"""The GGUF file listing: roots, classification and missing launchers.

Split out of :mod:`hyperlab.services.models`; the public names are re-exported
there.  The folder walk that writes a catalog stays in ``models`` (it is one
user action with a cancel); this module only reads and classifies files.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import discovery
from .model_families import (
    _REFUSED,
    _SCAN_ARCHS,
    family_display,
    family_for_arch,
    serve_problem,
)
from .model_rows import header_for, launcher_row, load_rows, size_bytes

GGUF_SKIP_RE = re.compile(r"(?i)(^mmproj|mmproj-|dspark|-(?!00001)\d{5}-of-|\.part$)")
#: The same rule, kept for the folder scan in ``models``.
_SKIP_NAME_RE = GGUF_SKIP_RE


@dataclass(frozen=True)
class GgufFile:
    """One file the picker can offer, with the family gate already applied."""

    path: str
    name: str
    size: int
    family: str
    arch: str
    ok: bool
    reason: str = ""

    @property
    def size_text(self) -> str:
        return f"{self.size / (1024 ** 3):.1f} GB" if self.size else "--"

    @property
    def family_text(self) -> str:
        if self.family:
            return family_display(self.family)
        return self.arch or "?"


def model_roots(lab: Any = None) -> list[str]:
    """Every folder the lab may scan: the environment, folders.txt, the rows."""
    from .model_rows import _lab

    lab = _lab(lab)
    roots: list[str] = []
    env = os.environ.get("HYPER_MODELS", "")
    if env:
        roots.extend(part for part in re.split(r"[;:]", env) if part)
    folders = Path(lab.lab_home) / "folders.txt"
    try:
        for line in folders.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.strip()
            if text:
                roots.append(text)
    except OSError:
        pass
    for row in load_rows(lab).rows:
        gguf = str(row.get("gguf") or "")
        if gguf:
            roots.append(str(Path(gguf).parent))
    out: list[str] = []
    for root in roots:
        text = str(Path(root).expanduser())
        if Path(text).is_dir() and text not in out:
            out.append(text)
    return out


def gguf_file(path: str, launcher: bool = False) -> GgufFile | None:
    """One file with the family gate and the refusal reason, else None.

    ``launcher`` is kept for callers that add a row; every variant of a
    supported family is accepted, so it no longer changes the answer.
    """
    target = Path(str(path or "")).expanduser()
    if not str(path or "") or not target.is_file():
        return None
    header = header_for(str(target))
    size = size_bytes({"gguf": str(target)})
    if not header.readable:
        return GgufFile(
            str(target),
            target.name,
            size,
            "",
            "",
            False,
            header.reason or "the file has no readable GGUF header",
        )
    refused = _REFUSED.get(header.arch)
    family = family_for_arch(header.arch)
    if refused:
        return GgufFile(
            str(target),
            target.name,
            size,
            family.key if family else "",
            header.arch,
            False,
            refused,
        )
    if family is None or header.arch not in _SCAN_ARCHS:
        return GgufFile(
            str(target),
            target.name,
            size,
            "",
            header.arch,
            False,
            f"the {header.arch or 'unknown'} architecture is not one of the four families",
        )
    problem = serve_problem(header, family)
    if problem:
        return GgufFile(
            str(target),
            target.name,
            size,
            family.key,
            header.arch,
            False,
            problem,
        )
    return GgufFile(str(target), target.name, size, family.key, header.arch, True)


def discovered_files(lab: Any = None) -> list[GgufFile]:
    """One row per GGUF file under every known folder, family gate applied."""
    targets: dict[str, Path] = {}
    for root in model_roots(lab):
        for path in discovery.find_ggufs(root):
            targets[str(path).lower()] = path
    out: list[GgufFile] = []
    for path in sorted(targets.values(), key=lambda item: str(item).lower()):
        if GGUF_SKIP_RE.search(path.name):
            continue
        item = gguf_file(str(path), launcher=True)
        if item is not None:
            out.append(item)
    out.sort(key=lambda item: (item.family_text.lower(), item.name.lower()))
    return out


def auto_launchers(
    lab: Any = None, folder: str = ""
) -> tuple[list[dict[str, Any]], list[str]]:
    """A launcher for each GGUF file no row carries yet; existing rows stay."""
    from .model_rows import _lab

    lab = _lab(lab)
    current = load_rows(lab).rows
    known = {str(row.get("gguf") or "").lower() for row in current if row.get("gguf")}
    taken = [str(row.get("id") or "") for row in current]
    scope = str(Path(folder).expanduser()) if folder else ""
    made: list[dict[str, Any]] = []
    skipped: list[str] = []
    for item in discovered_files(lab):
        if scope and str(Path(item.path).parent).lower() != scope.lower():
            continue
        if not item.ok:
            skipped.append(f"{item.name}: {item.reason}")
            continue
        if item.path.lower() in known:
            continue
        header = header_for(item.path)
        row = launcher_row(lab, header, taken)
        taken.append(str(row.get("id") or ""))
        known.add(item.path.lower())
        made.append(row)
    return made, skipped


__all__ = [
    "GGUF_SKIP_RE",
    "GgufFile",
    "_SKIP_NAME_RE",
    "auto_launchers",
    "discovered_files",
    "gguf_file",
    "model_roots",
]
