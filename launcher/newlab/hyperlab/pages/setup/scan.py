"""Setup scan data: folder list, recursive findings and the Save gate (X03).

The page owns this module; the heavy work is the existing readers.  A scan
uses :func:`hyperlab.services.discovery.find_ggufs` and the family gate in
:mod:`hyperlab.services.models`.  A save appends only supported files and
never replaces a row that is already in the catalog.

Ported from ``legacy/lab/screens/setup.ps1`` (the folder list, the scan and
``Finish-Setup``); the background PowerShell job is not needed here because a
header read is already bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Iterable

from hyperlab import catalog, platform
from hyperlab.services import catalog_store, discovery, models


@dataclass(frozen=True)
class Finding:
    path: str
    name: str
    size: int
    family: str
    family_text: str
    arch: str
    ok: bool
    reason: str = ""
    # "model" is a launcher; "projector" and "draft" are auxiliaries that pair
    # with a model and never become a launcher row of their own.
    kind: str = "model"

    @property
    def size_text(self) -> str:
        return f"{self.size / (1024 ** 3):.1f} GB" if self.size else "--"


@dataclass(frozen=True)
class SaveOutcome:
    added: tuple[dict[str, Any], ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()
    path: Path | None = None
    reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.reason

    @property
    def text(self) -> str:
        if not self.ok:
            return self.reason or "nothing was saved"
        count = len(self.added)
        skipped = len(self.skipped)
        if not count and not skipped:
            return "every supported file is already in the catalog"
        return f"added {count} launcher(s); {skipped} file(s) left alone"


# --------------------------------------------------------------------------
# Folder list, kept in <lab home>/folders.txt
# --------------------------------------------------------------------------
def folders_file(lab: catalog.LabPaths) -> Path:
    return Path(lab.lab_home) / "folders.txt"


def list_folders(lab: catalog.LabPaths) -> list[str]:
    """The saved folder list; an empty list falls back to where rows came from."""
    path = folders_file(lab)
    found: list[str] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.strip()
            if text and text not in found:
                found.append(text)
    except OSError:
        pass
    if found:
        return found
    for root in models.model_roots(lab):
        if root not in found:
            found.append(root)
    return found


def save_folders(lab: catalog.LabPaths, folders: Iterable[str]) -> list[str]:
    """Write the folder list atomically; every entry appears once."""
    kept: list[str] = []
    for folder in folders:
        text = str(folder or "").strip()
        if text and text not in kept:
            kept.append(text)
    path = folders_file(lab)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        catalog_store.atomic_write(path, "\n".join(kept))
    except OSError:
        pass
    return kept


def add_folder(lab: catalog.LabPaths, folder: str) -> list[str]:
    text = str(Path(folder).expanduser())
    return save_folders(lab, [*list_folders(lab), text])


def remove_folder(lab: catalog.LabPaths, folder: str) -> list[str]:
    return save_folders(lab, [item for item in list_folders(lab) if item != folder])


# --------------------------------------------------------------------------
# Scan and save
# --------------------------------------------------------------------------
def scan(lab: catalog.LabPaths, folder: str, depth: int = 3) -> list[Finding]:
    """Every GGUF under ``folder``, recursively, with the family gate applied.

    A finetune of a supported arch is a model like any other.  An mmproj and a
    draft head are auxiliaries: they are listed so the user can see them, and
    they pair with a model instead of becoming a launcher row.
    """
    root = Path(str(folder or "")).expanduser()
    if not root.is_dir():
        return []
    out: list[Finding] = []
    for path in discovery.find_ggufs(root, depth=depth):
        name = path.name
        if _PARTIAL_RE.search(name):
            out.append(
                Finding(
                    str(path),
                    name,
                    _size(path),
                    "",
                    "not a model",
                    "",
                    False,
                    "a later partial part of a split model; add the -00001 file instead",
                )
            )
            continue
        kind = classify(name)
        size = _size(path)
        if kind == "draft":
            # A real model can carry MTP or DRAFT in its filename.  Only a
            # small head, or one whose arch is not a family, is a draft head.
            header = discovery.header_for(str(path))
            if models.family_for_arch(header.arch) and (
                size > models.DRAFT_MAX_BYTES or header.nextn > 0
            ):
                kind = "model"
        if kind != "model":
            header = discovery.header_for(str(path))
            label = "mmproj" if kind == "projector" else "draft head"
            out.append(
                Finding(
                    str(path),
                    name,
                    size,
                    "",
                    label,
                    header.arch,
                    True,
                    "",
                    kind,
                )
            )
            continue
        item = models.gguf_file(str(path))
        if item is None:
            continue
        out.append(
            Finding(
                item.path,
                item.name,
                item.size,
                item.family,
                item.family_text,
                item.arch,
                item.ok,
                item.reason,
            )
        )
    out.sort(key=lambda row: (row.kind != "model", not row.ok, row.family_text.lower(), row.name.lower()))
    return out


_PROJECTOR_RE = re.compile(r"(?i)(^mmproj|mmproj-)")
_DRAFT_RE = re.compile(r"(?i)(^|[^a-z])(mtp|draft|dspark|dflash)([^a-z]|$)")
_PARTIAL_RE = re.compile(r"(?i)(-(?!00001)\d{5}-of-\d{5}\.gguf$|\.part$)")


def classify(name: str) -> str:
    """What a GGUF file is: a model, a picture projector, or a draft head."""
    if _PROJECTOR_RE.search(name or ""):
        return "projector"
    if _DRAFT_RE.search(name or ""):
        return "draft"
    return "model"


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def new_count(lab: catalog.LabPaths, findings: Iterable[Finding]) -> int:
    """How many supported findings are not in the catalog yet."""
    known = {
        str(row.get("gguf") or "").lower()
        for row in models.load_rows(lab).rows
        if row.get("gguf")
    }
    return sum(1 for item in findings if item.ok and item.kind == "model" and item.path.lower() not in known)


def save(lab: catalog.LabPaths, findings: Iterable[Finding]) -> SaveOutcome:
    """Append only supported files; an existing row is never overwritten."""
    current = models.load_rows(lab)
    rows = list(current.rows)
    known = {str(row.get("gguf") or "").lower() for row in rows if row.get("gguf")}
    taken = [str(row.get("id") or "") for row in rows]
    added: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []
    for finding in findings:
        if finding.kind != "model":
            what = "projector" if finding.kind == "projector" else "draft head"
            skipped.append((finding.path, f"{what}: pairs with its model, not a launcher"))
            continue
        if not finding.ok:
            skipped.append((finding.path, finding.reason or "not supported"))
            continue
        key = finding.path.lower()
        if key in known:
            skipped.append((finding.path, "already listed"))
            continue
        header = discovery.header_for(finding.path)
        try:
            # The one add path, so a scan and the Models picker produce the
            # same launcher: family preset, file context, KV and args map.
            row = models.launcher_row(lab, header, taken)
        except ValueError as exc:
            skipped.append((finding.path, str(exc)))
            continue
        rows.append(row)
        taken.append(str(row.get("id") or ""))
        known.add(key)
        added.append(row)
    if not added:
        return SaveOutcome((), tuple(skipped))
    try:
        path = models.save_rows(lab, rows)
    except OSError as exc:
        return SaveOutcome((), tuple(skipped), reason=f"the catalog was not saved: {exc}")
    if not isinstance(path, Path):
        return SaveOutcome((), tuple(skipped), reason="the catalog was not saved")
    return SaveOutcome(tuple(added), tuple(skipped), path)


def browse_roots() -> list[tuple[str, str]]:
    """The top of the built-in browser: drives on Windows, home and / elsewhere."""
    if platform.is_windows():
        roots: list[tuple[str, str]] = []
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            path = Path(f"{letter}:/")
            try:
                if path.is_dir():
                    roots.append((f"{letter}:", str(path)))
            except OSError:
                continue
        return roots
    out: list[tuple[str, str]] = []
    home = Path.home()
    if home.is_dir():
        out.append(("home", str(home)))
    out.append(("/", "/"))
    return out


#: A folder listing is a look, not a wait.  On a network or sleeping drive the
#: worker stops after this and shows what it already has.
BROWSE_TIMEOUT_SECONDS = 2.0


def browse_items(path: str) -> list[tuple[str, str]]:
    """The folders inside ``path``, with ``..`` before them.

    The walk stops after ``BROWSE_TIMEOUT_SECONDS`` so a hung drive cannot pin
    the browse worker; the page reads this on a worker, never the UI thread.
    """
    if not path:
        return browse_roots()
    target = Path(path).expanduser()
    if not target.is_dir():
        return browse_roots()
    items: list[tuple[str, str]] = []
    try:
        parent = target.parent
        if str(parent) != str(target):
            items.append(("..", str(parent)))
    except OSError:
        pass
    deadline = time.monotonic() + BROWSE_TIMEOUT_SECONDS
    try:
        for child in sorted(target.iterdir(), key=lambda item: item.name.lower()):
            if time.monotonic() > deadline:
                break
            try:
                if child.is_dir() and child.name not in (
                    "System Volume Information",
                    "$RECYCLE.BIN",
                ):
                    items.append((child.name, str(child)))
            except OSError:
                continue
    except OSError:
        pass
    return items


__all__ = [
    "Finding",
    "SaveOutcome",
    "add_folder",
    "browse_items",
    "browse_roots",
    "folders_file",
    "list_folders",
    "new_count",
    "remove_folder",
    "save",
    "save_folders",
    "scan",
]
