"""File discovery: folders, GGUF headers and the draft / projector candidates.

Ported from ``legacy/lab/discovery.ps1``.  Header reads go through
:mod:`hyperlab.services.gguf`; nothing here loads weights or raises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import archs
from .gguf import GgufHeader, read_header

DRAFT_MAX_BYTES = 200 * 1024 * 1024
DRAFT_MAX_SHARE = 0.25

DRAFT_MARK_RE = re.compile(r"(?i)(^|[^a-z])(mtp|draft|dspark|dflash)([^a-z]|$)")
_MMPROJ_NAME_RE = re.compile(r"(?i)mmproj")
_GGUF_NAME_RE = re.compile(r"(?i)\.gguf$")
_DRAFT_TOKEN_SKIP = re.compile(r"^(gguf|mtp|ud|q[0-9]|of|draft|dflash|dspark)$")
_SKIP_TOKEN_SKIP = re.compile(r"^(gguf|mtp|ud|q[0-9]|of)$")


@dataclass(frozen=True)
class Candidate:
    path: str
    label: str
    where: str
    score: int
    in_use: bool = False
    ok: bool = True
    reason: str = ""


@dataclass(frozen=True)
class ModelCaps:
    known: bool = False
    mtp: bool = False
    nextn: int = 0
    vision_arch: bool = False
    mmproj: str = ""
    vision: bool = False
    mtp_why: str = ""
    vision_why: str = ""
    arch: str = ""
    draft_file: bool = False
    draft_why: str = ""


_HEADERS: dict[tuple[str, int, int], GgufHeader] = {}


def _header_key(target: Path) -> tuple[str, int, int] | None:
    try:
        stat = target.stat()
    except OSError:
        return None
    return (str(target).lower(), stat.st_size, int(stat.st_mtime_ns))


def header_for(path: str | Path) -> GgufHeader:
    """One GGUF header, cached by path, size and write time."""
    target = Path(str(path or ""))
    if not str(path or ""):
        return GgufHeader(reason="no file")
    key = _header_key(target)
    if key is None:
        return GgufHeader(path=str(target), reason="the file is not there")
    cached = _HEADERS.get(key)
    if cached is not None:
        return cached
    header = read_header(target)
    if len(_HEADERS) > 256:
        _HEADERS.clear()
    _HEADERS[key] = header
    return header


def cached_header(path: str | Path) -> GgufHeader | None:
    """The header already read for this exact file, or None; never reads.

    The UI thread uses this so a repaint can never open a file.  A miss is
    filled by a worker that calls :func:`header_for`.
    """
    if not str(path or ""):
        return None
    key = _header_key(Path(str(path)))
    if key is None:
        return None
    return _HEADERS.get(key)


def find_ggufs(folder: str | Path, depth: int = 3) -> list[Path]:
    """Every .gguf under one folder, recursively, newest path order ignored."""
    root = Path(str(folder or ""))
    if not root.is_dir():
        return []
    found: dict[str, Path] = {}
    base_depth = len(root.parts)
    try:
        for item in root.rglob("*.gguf"):
            try:
                if not item.is_file():
                    continue
                if len(item.parts) - base_depth > depth:
                    continue
            except OSError:
                continue
            found[str(item).lower()] = item
    except OSError:
        return []
    return sorted(found.values(), key=lambda item: str(item).lower())


def _row_gguf(row: dict[str, Any] | str) -> str:
    if isinstance(row, str):
        return row
    if isinstance(row, dict):
        return str(row.get("gguf") or "")
    return ""


def _row_field(row: dict[str, Any] | str, name: str, default: Any = "") -> Any:
    if isinstance(row, dict):
        return row.get(name, default)
    return default


def _name_tokens(path: str, skip: re.Pattern[str]) -> list[str]:
    tokens = re.split(r"[^a-z0-9.]+", Path(path).name.lower())
    return [token for token in tokens if len(token) >= 3 and not skip.match(token)]


def _scope(pattern: re.Pattern[str], gguf: str):
    """Yield (file, base score, where) in the legacy scope and order."""
    path = Path(gguf or "")
    folder = path.parent
    if not path.is_file() or not folder.is_dir():
        return
    holder = folder.parent

    def files(directory: Path, depth: int) -> list[Path]:
        try:
            found = [
                item
                for item in directory.rglob("*.gguf")
                if item.is_file() and pattern.search(item.name)
            ]
        except OSError:
            return []
        base = len(directory.parts)
        kept = [item for item in found if len(item.parts) - base <= depth]
        return sorted(kept, key=lambda item: str(item).lower())

    for item in sorted(folder.glob("*.gguf")):
        if item.is_file() and pattern.search(item.name):
            yield item, 1000, "same folder"
    for item in files(folder, 2):
        if item.parent != folder:
            yield item, 300, "in a subfolder"
    if holder.is_dir():
        for item in sorted(holder.glob("*.gguf")):
            if item.is_file() and pattern.search(item.name):
                yield item, 500, "beside the model"
        for sub in sorted(holder.iterdir()):
            if not sub.is_dir() or sub == folder:
                continue
            for item in files(sub, 2):
                yield item, 100, "in a nearby folder"


def _scored(gguf: str, pattern: re.Pattern[str], skip: re.Pattern[str]):
    seen: set[str] = set()
    tokens = _name_tokens(gguf, skip)
    out: list[tuple[Path, int, str]] = []
    for item, base, where in _scope(pattern, gguf):
        key = str(item).lower()
        if key in seen:
            continue
        seen.add(key)
        name = item.name.lower()
        score = base + 50 * sum(1 for token in tokens if token in name)
        out.append((item, score, where))
    out.sort(key=lambda entry: (-entry[1], entry[0].name.lower()))
    return out


def _label(path: str) -> str:
    item = Path(path)
    return f"{item.parent.name}/{item.name}"


def model_caps(row: dict[str, Any] | str) -> ModelCaps:
    """What the model file itself allows: MTP, pictures, a draft head."""
    gguf = _row_gguf(row)
    arch = str(_row_field(row, "arch", "")) or ""
    if not arch:
        arch = archs.arch_flag_name(str(_row_field(row, "family", "")))
    declared = str(_row_field(row, "mmproj", ""))
    caps_arch = arch
    header = header_for(gguf) if gguf else GgufHeader()
    known = bool(gguf and header.readable and header.arch)
    nextn = header.nextn if known else 0
    mtp = nextn > 0
    if mtp:
        unit = "layer" if nextn == 1 else "layers"
        mtp_why = f"MTP: the file carries {nextn} nextn {unit}"
    else:
        mtp_why = "this file carries no MTP block (nextn_predict_layers is absent)"
    vision_arch = archs.test_vision(caps_arch) if caps_arch else False
    if not vision_arch:
        label = archs.display_name(caps_arch) or "this family"
        vision_why = f"the {label} family runs text only"
    else:
        vision_why = ""
    projector = declared
    if not projector and gguf:
        projector = find_mmproj(gguf)
    mmproj = projector if projector and Path(projector).is_file() else ""
    vision = bool(vision_arch and mmproj)
    if vision_arch and not mmproj:
        vision_why = "no picture projector (mmproj) is paired with this file"
    draft_file = archs.test_draft_file(caps_arch) if caps_arch else False
    draft_why = "" if draft_file else archs.draft_why(caps_arch)
    return ModelCaps(
        known=known,
        mtp=mtp,
        nextn=nextn,
        vision_arch=vision_arch,
        mmproj=mmproj,
        vision=vision,
        mtp_why=mtp_why,
        vision_why=vision_why,
        arch=caps_arch or header.arch,
        draft_file=draft_file,
        draft_why=draft_why,
    )


def mmproj_candidates(row: dict[str, Any] | str) -> list[Candidate]:
    """Every projector this model could use, best first."""
    gguf = _row_gguf(row)
    if not gguf:
        return []
    arch = str(_row_field(row, "arch", "")) or header_for(gguf).arch
    if not archs.test_vision(arch):
        return []
    in_use = str(_row_field(row, "mmproj", ""))
    out: list[Candidate] = []
    for item, score, where in _scored(gguf, _MMPROJ_NAME_RE, _SKIP_TOKEN_SKIP):
        out.append(
            Candidate(
                path=str(item),
                label=_label(str(item)),
                where=where,
                score=score,
                in_use=bool(in_use) and str(item).lower() == in_use.lower(),
            )
        )
    return out


def find_mmproj(gguf: str) -> str:
    """The one projector a model gets: the highest score, else ""."""
    candidates = mmproj_candidates(gguf)
    return candidates[0].path if candidates else ""


def draft_problem(row: dict[str, Any] | str, draft: str) -> str:
    """Why a draft file cannot be used with this model, else ""."""
    if not draft:
        return "no file"
    if not Path(draft).is_file():
        return f"that file is gone: {draft}"
    model = header_for(_row_gguf(row))
    head = header_for(draft)
    if not head.readable:
        return "the drafter has no readable GGUF header"
    if not model.readable:
        return "the model has no readable GGUF header"
    arch = str(_row_field(row, "arch", "")) or model.arch
    family = archs.arch_row(arch)
    if family is None or "file" not in family.draft:
        return archs.draft_why(arch) or "this family does not take a separate draft file"
    if "dflash" in head.arch.lower():
        fam = archs.family_for_arch(model.arch)
        if fam != "inkling2":
            return "a dflash drafter belongs to Inkling 2, not to this model"
    elif head.arch != model.arch:
        return (
            f"the drafter is {head.arch}, not {model.arch}: "
            "a drafter must be the same model family"
        )
    if head.vocab > 0 and model.vocab > 0 and head.vocab != model.vocab:
        return (
            f"the drafter's vocabulary is {head.vocab} tokens, "
            f"the model's is {model.vocab}"
        )
    if model.nextn > 0:
        return "this model has its own MTP block"
    if archs.family_for_arch(model.arch) == "inkling2" and str(_row_field(row, "kv", "q4_0")) != "q4_0":
        return "Inkling 2 drafts only with q4_0; set the KV cache to q4_0 first"
    if archs.family_for_arch(model.arch) == "inkling2" and "dflash" not in head.arch.lower():
        return "Inkling 2 drafts only from a dflash file"
    return ""


def draft_candidates(
    row: dict[str, Any] | str,
    catalog_paths: Iterable[str] = (),
) -> list[Candidate]:
    """Every draft file near this model, best first, with its refusal."""
    gguf = _row_gguf(row)
    if not gguf:
        return []
    arch = str(_row_field(row, "arch", "")) or header_for(gguf).arch
    if not archs.test_draft_file(arch):
        return []
    model_header = header_for(gguf)
    if model_header.readable and model_header.nextn > 0:
        return []
    try:
        model_size = Path(gguf).stat().st_size
    except OSError:
        model_size = 0
    catalog = {str(item).lower() for item in catalog_paths if item}
    in_use = str(_row_field(row, "draft_model", ""))
    out: list[Candidate] = []
    for item, score, where in _scored(gguf, _GGUF_NAME_RE, _DRAFT_TOKEN_SKIP):
        key = str(item).lower()
        if key == gguf.lower() or key in catalog:
            continue
        if not DRAFT_MARK_RE.search(item.name):
            continue
        try:
            length = item.stat().st_size
        except OSError:
            continue
        if length <= 0:
            continue
        if length > DRAFT_MAX_BYTES:
            continue
        if model_size > 0 and length > model_size * DRAFT_MAX_SHARE:
            continue
        reason = draft_problem(row, str(item))
        out.append(
            Candidate(
                path=str(item),
                label=_label(str(item)),
                where=where,
                score=score,
                in_use=bool(in_use) and key == in_use.lower(),
                ok=not reason,
                reason=reason,
            )
        )
    return out


def find_draft(row: dict[str, Any] | str, catalog_paths: Iterable[str] = ()) -> str:
    """The best candidate whose family and vocabulary fit, else ""."""
    for candidate in draft_candidates(row, catalog_paths):
        if candidate.ok and not candidate.in_use:
            return candidate.path
    return ""


__all__ = [
    "Candidate",
    "DRAFT_MAX_BYTES",
    "DRAFT_MAX_SHARE",
    "ModelCaps",
    "cached_header",
    "draft_candidates",
    "draft_problem",
    "find_draft",
    "find_ggufs",
    "find_mmproj",
    "header_for",
    "mmproj_candidates",
    "model_caps",
]
