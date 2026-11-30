"""Model catalog, scan, editor values and the draft / projector pickers.

Every write stays inside the lab data folder: ``models.json`` and the run
config under ``run/``.  No engine is started and no weight is read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .gguf import GgufHeader, quant_from_name, read_header

CTX_MIN = 1024
CTX_MAX = 262144
DRAFT_MAX_BYTES = 200 * 1024 * 1024
DRAFT_MAX_SHARE = 0.25

# --------------------------------------------------------------------------
# Family table.  One row per family; this is the only registry here.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Family:
    key: str
    display: str
    archs: tuple[str, ...]
    scan_archs: tuple[str, ...]
    kv_formats: tuple[str, ...]
    vision: bool
    preserve_thinking: bool
    draft: tuple[str, ...]
    refused: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    guess: tuple[tuple[str, str], ...] = ()


FAMILIES: tuple[Family, ...] = (
    Family(
        key="qwen36",
        display="Qwen3.6",
        archs=("qwen35moe", "clover_moe"),
        scan_archs=("qwen35moe", "clover_moe"),
        kv_formats=("q4_0", "q8_0", "fp16"),
        vision=True,
        preserve_thinking=True,
        draft=("mtp", "file"),
        defaults={
            "ctx": 131072,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 8,
            "tail_skip": 2,
            "swaps": 64,
            "lookup": 2,
            "kv": "q4_0",
            "ram_experts": "-1",
        },
        guess=(
            (r"(?i)tiel", "qwen36"),
            (r"(?i)qwen3\.6|qwen36|kat-coder|kat-agent", "qwen36"),
        ),
    ),
    Family(
        key="flint",
        display="Flint",
        archs=("flint",),
        scan_archs=("flint",),
        kv_formats=("q4_0", "q8_0", "fp16"),
        vision=False,
        preserve_thinking=False,
        draft=(),
        defaults={
            "ctx": 131072,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 1,
            "tail_skip": 2,
            "swaps": 64,
            "lookup": 0,
            "kv": "q4_0",
            "ram_experts": "-1",
        },
        guess=((r"(?i)flint", "flint"),),
    ),
    Family(
        key="inkling2",
        display="Inkling 2",
        archs=("inkling2",),
        scan_archs=("inkling2",),
        # q4_0 only until the q8_0 and fp16 lanes land.
        kv_formats=("q4_0",),
        vision=True,
        preserve_thinking=False,
        draft=("file",),
        refused={
            "inkling2_loop": (
                "Inkling 2 Mini runs the 48-layer official file; "
                "the 24-layer loop file is a different model"
            )
        },
        defaults={
            "ctx": 131072,
            "temp": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 1,
            "tail_skip": 2,
            "swaps": 64,
            "lookup": 2,
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)inkling", "inkling2"),),
    ),
)

_BY_ARCH = {arch: family for family in FAMILIES for arch in family.archs}
_BY_KEY = {family.key: family for family in FAMILIES}
NO_VISION_ARCHS = ("clover_moe",)
_SCAN_ARCHS = {arch for family in FAMILIES for arch in family.scan_archs}
_REFUSED = {arch: why for family in FAMILIES for arch, why in family.refused.items()}

_SKIP_NAME_RE = re.compile(
    r"(?i)(^mmproj|mmproj-|dspark|-0000[0-9]-of-|\.part$)"
)
_DRAFT_MARK_RE = re.compile(r"(?i)(^|[^a-z])(mtp|draft|dspark|dflash)([^a-z]|$)")
_DRAFT_TOKEN_SKIP = re.compile(r"^(gguf|mtp|ud|q[0-9]|of|draft|dflash|dspark)$")


def family_for_arch(arch: str) -> Family | None:
    return _BY_ARCH.get((arch or "").strip())


def family_for_key(key: str) -> Family | None:
    return _BY_KEY.get((key or "").strip())


def family_display(key: str) -> str:
    family = family_for_key(key) or family_for_arch(key)
    return family.display if family else (key or "")


def family_for_name(name: str) -> str:
    for family in FAMILIES:
        for pattern, key in family.guess:
            if re.search(pattern, name or ""):
                return key
    return ""


# --------------------------------------------------------------------------
# Paths, JSON and atomic writes (lab folder only)
# --------------------------------------------------------------------------
def _lab(lab: Any) -> Any:
    if lab is not None:
        return lab
    from strata_lab import catalog

    return catalog.paths()


def _models_path(lab: Any) -> Path:
    return Path(lab.runtime_models_file)


def _run_dir(lab: Any) -> Path:
    return Path(lab.run_dir)


def _atomic_write(path: Path, text: str) -> None:
    """Write <path>.tmp, keep the old file as <path>.bak, then replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    if path.is_file():
        try:
            shutil.copyfile(path, path.with_name(path.name + ".bak"))
        except OSError:
            pass
    os.replace(tmp, path)


def _read_json(path: Path) -> tuple[Any, str]:
    if not path.is_file():
        return None, "missing"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), ""
    except (OSError, ValueError) as exc:
        return None, f"unreadable ({type(exc).__name__})"


@dataclass(frozen=True)
class LoadResult:
    rows: list[dict[str, Any]]
    notes: list[str]
    status: str
    path: Path


def load_rows(lab: Any = None) -> LoadResult:
    """Read the lab catalog.  A damaged file is kept aside, .bak is opened."""
    lab = _lab(lab)
    path = _models_path(lab)
    notes: list[str] = []
    raw, error = _read_json(path)
    if not error:
        rows = _rows_of(raw)
        if rows or isinstance(raw, dict):
            return LoadResult(rows, notes, f"{len(rows)} model(s) from {path.name}", path)
    if error != "missing":
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        bad = path.with_name(path.name + f".bad-{stamp}")
        try:
            os.replace(path, bad)
            notes.append(
                f"the model list was damaged; the lab opened the last good copy ({bad.name})"
            )
        except OSError:
            notes.append("the model list was damaged and could not be moved aside")
    backup, backup_error = _read_json(path.with_name(path.name + ".bak"))
    if not backup_error:
        rows = _rows_of(backup)
        return LoadResult(rows, notes, f"{len(rows)} model(s) from {path.name}.bak", path)
    repo, repo_error = _read_json(Path(lab.models_file))
    if not repo_error and Path(lab.models_file) != path:
        rows = _rows_of(repo)
        return LoadResult(rows, notes, f"{len(rows)} model(s) from {Path(lab.models_file).name}", path)
    if error != "missing":
        return LoadResult([], notes, error, path)
    return LoadResult([], notes, f"missing: {path}", path)


def _rows_of(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        raw = raw.get("models", [])
    if not isinstance(raw, list):
        return []
    return [row for row in raw if isinstance(row, dict)]


def save_rows(lab: Any, rows: Iterable[dict[str, Any]]) -> Path:
    lab = _lab(lab)
    path = _models_path(lab)
    payload = {"models": list(rows)}
    _atomic_write(path, json.dumps(payload, indent=2) + "\n")
    return path


# --------------------------------------------------------------------------
# Row state, size, id
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelState:
    word: str
    reason: str = ""


_HEADER_CACHE: dict[tuple[str, int, int], GgufHeader] = {}


def header_for(gguf: str) -> GgufHeader:
    if not gguf:
        return GgufHeader(reason="no file")
    path = Path(gguf)
    try:
        stat = path.stat()
    except OSError:
        return GgufHeader(path=gguf, reason="the file is not there")
    key = (str(path).lower(), stat.st_size, int(stat.st_mtime))
    cached = _HEADER_CACHE.get(key)
    if cached is not None:
        return cached
    header = read_header(path)
    if len(_HEADER_CACHE) > 256:
        _HEADER_CACHE.clear()
    _HEADER_CACHE[key] = header
    return header


def model_state(row: dict[str, Any], header: GgufHeader | None = None) -> ModelState:
    gguf = str(row.get("gguf") or "")
    if not gguf:
        return ModelState("no file")
    if not Path(gguf).is_file():
        return ModelState("missing", "the file is not there")
    header = header or header_for(gguf)
    if not header.readable:
        return ModelState("not ready", header.reason or "the file has no readable GGUF header")
    if header.arch in _REFUSED:
        return ModelState("not ready", _REFUSED[header.arch])
    family = family_for_arch(header.arch)
    if family is None or header.arch not in _SCAN_ARCHS:
        return ModelState(
            "not ready",
            f"the {header.arch or 'unknown'} architecture is not one of the three families",
        )
    return ModelState("ready")


def size_bytes(row: dict[str, Any]) -> int:
    try:
        return Path(str(row.get("gguf") or "")).stat().st_size
    except OSError:
        return 0


def size_text(row: dict[str, Any]) -> str:
    size = size_bytes(row)
    return f"{size / (1024 ** 3):.1f} GB" if size else "--"


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return cleaned or "model"


def unique_id(base: str, gguf: str, taken: Iterable[str] = ()) -> str:
    digest = hashlib.sha1((gguf or "").lower().encode("utf-8")).hexdigest()[:8]
    candidate = f"{_slug(base)}-{digest}"
    names = {str(item).lower() for item in taken}
    if candidate.lower() not in names:
        return candidate
    index = 2
    while f"{candidate}-{index}".lower() in names:
        index += 1
    return f"{candidate}-{index}"


# --------------------------------------------------------------------------
# Rows: new, scan, add, remove
# --------------------------------------------------------------------------
def family_defaults(family: Family) -> dict[str, Any]:
    return {
        "ctx": family.defaults.get("ctx", 131072),
        "temp": family.defaults.get("temp", 0.6),
        "top_p": family.defaults.get("top_p", 0.95),
        "top_k": family.defaults.get("top_k", 20),
        "min_p": family.defaults.get("min_p", 0.0),
        "presence": family.defaults.get("presence", 0.0),
        "batch": family.defaults.get("batch", 1024),
        "window": family.defaults.get("window", 1),
        "tail_skip": family.defaults.get("tail_skip", 2),
        "swaps": family.defaults.get("swaps", 64),
        "lookup": family.defaults.get("lookup", 0),
        "kv": family.defaults.get("kv", "q4_0"),
        "ram_experts": family.defaults.get("ram_experts", ""),
        "threads": "auto",
        "stage_read_mib": 2048,
        "stage_mib": 128,
        "phase_prefill": 0,
        "phase_decode": 0,
        "kv_whole": False,
        "kv_rotate": False,
        "draft": bool(family.draft),
        "draft_model": "",
        "draft_vocab": 131072,
        "batch_mtp": False,
        "preserve_thinking": False,
        "vram_reserve": "",
        "port": 8080,
        "extra": "",
        "vision": False,
        "mmproj": "",
    }


def new_row(lab: Any = None, family_key: str = "qwen36") -> dict[str, Any]:
    lab = _lab(lab)
    family = family_for_key(family_key) or FAMILIES[0]
    taken = [str(row.get("id") or "") for row in load_rows(lab).rows]
    row = {
        "id": unique_id(family.key, f"new:{datetime.now().isoformat()}", taken),
        "name": "New model",
        "title": "New model",
        "family": family.key,
        "arch": "",
        "source": "",
        "gguf": "",
        "quant": "",
        "nextn": 0,
    }
    row.update(family_defaults(family))
    return row


def row_from_header(header: GgufHeader, taken: Iterable[str] = ()) -> dict[str, Any]:
    family = family_for_arch(header.arch)
    if family is None:
        raise ValueError(f"the {header.arch} architecture is not supported")
    stem = Path(header.path).stem
    row = {
        "id": unique_id(family.key, header.path, taken),
        "name": stem,
        "title": header.name or stem,
        "family": family.key,
        "arch": header.arch,
        "source": "",
        "gguf": header.path,
        "quant": header.quant_name,
        "nextn": header.nextn,
        "size": size_bytes({"gguf": header.path}),
    }
    row.update(family_defaults(family))
    if family.vision and header.arch not in NO_VISION_ARCHS:
        projector = find_projector(header.path)
        if projector:
            row["mmproj"] = projector
            row["vision"] = True
    if family.draft and "mtp" in family.draft and header.nextn <= 0:
        row["draft"] = False
    elif header.nextn > 0:
        row["draft"] = True
    elif "file" in family.draft:
        row["draft"] = False
    return row


@dataclass(frozen=True)
class ScanResult:
    folder: str
    found: int = 0
    added: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    unreadable: int = 0
    status: str = ""

    @property
    def text(self) -> str:
        if not self.folder:
            return self.status or "no folder"
        if not Path(self.folder).is_dir():
            return f"the folder is not there: {self.folder}"
        if self.found == 0:
            return f"no model files in {self.folder}"
        return (
            f"found {self.found} model file(s) in {Path(self.folder).name}: "
            f"{len(self.added)} added, {len(self.skipped)} skipped"
        )


def scan_folder(lab: Any, folder: str, add: bool = True) -> ScanResult:
    lab = _lab(lab)
    root = Path(folder or "").expanduser()
    if not root.is_dir():
        return ScanResult(folder=str(root), status=f"the folder is not there: {root}")
    current = load_rows(lab)
    rows = list(current.rows)
    known = {str(row.get("gguf") or "").lower() for row in rows if row.get("gguf")}
    taken = [str(row.get("id") or "") for row in rows]
    added: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []
    unreadable = 0
    found = 0
    try:
        files = sorted(root.rglob("*.gguf"))
    except OSError:
        return ScanResult(folder=str(root), status="the folder cannot be read")
    for path in files:
        if not path.is_file():
            continue
        found += 1
        if _SKIP_NAME_RE.search(path.name):
            skipped.append((str(path), "a projector or a partial file"))
            continue
        header = read_header(path)
        if not header.readable:
            unreadable += 1
            skipped.append((str(path), header.reason or "no GGUF header"))
            continue
        if header.arch in _REFUSED:
            skipped.append((str(path), _REFUSED[header.arch]))
            continue
        if header.arch not in _SCAN_ARCHS:
            skipped.append(
                (str(path), f"the {header.arch} architecture is not one of the three families")
            )
            continue
        key = str(path).lower()
        if key in known:
            skipped.append((str(path), "already listed"))
            continue
        row = row_from_header(header, taken)
        taken.append(row["id"])
        rows.append(row)
        added.append(row)
        known.add(key)
    if add and added:
        save_rows(lab, rows)
    return ScanResult(
        folder=str(root),
        found=found,
        added=added,
        skipped=skipped,
        unreadable=unreadable,
        status=f"found {found} model file(s) in {root.name}",
    )


def add_row(lab: Any, row: dict[str, Any]) -> Path:
    lab = _lab(lab)
    rows = load_rows(lab).rows
    rows.append(row)
    return save_rows(lab, rows)


def remove_row(lab: Any, model_id: str) -> bool:
    lab = _lab(lab)
    rows = load_rows(lab).rows
    kept = [row for row in rows if str(row.get("id") or "") != model_id]
    if len(kept) == len(rows):
        return False
    save_rows(lab, kept)
    return True


def find_row(lab: Any, model_id: str) -> dict[str, Any] | None:
    for row in load_rows(lab).rows:
        if str(row.get("id") or "") == model_id:
            return row
    return None


def store_row(lab: Any, row: dict[str, Any]) -> Path:
    """Replace one row by id, or append it; save the catalog."""
    lab = _lab(lab)
    rows = load_rows(lab).rows
    model_id = str(row.get("id") or "")
    replaced = False
    for index, current in enumerate(rows):
        if str(current.get("id") or "") == model_id:
            rows[index] = row
            replaced = True
            break
    if not replaced:
        rows.append(row)
    return save_rows(lab, rows)


def row_summary(row: dict[str, Any]) -> str:
    parts = [
        f"preset {row.get('family') or '--'}",
        "pictures" if row.get("vision") else "text only",
        f"{row.get('ctx') or '--'} ctx",
        f"KV {row.get('kv') or '--'}",
        f"{row.get('threads') or 'auto'} threads",
    ]
    return " | ".join(parts)


# --------------------------------------------------------------------------
# Editor fields: exact order and groups from the UX spec
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Field:
    key: str
    label: str
    group: str
    kind: str = "text"
    step: float = 0
    minimum: float | None = None
    maximum: float | None = None


EDITOR_FIELDS: tuple[Field, ...] = (
    Field("name", "name", "MODEL"),
    Field("gguf", "GGUF file", "MODEL", "path"),
    Field("family", "family", "", "choice"),
    Field("vision", "pictures", "", "switch"),
    Field("mmproj", "mmproj file", "", "path"),
    Field("ctx", "context", "CONTEXT", "int", 4096, CTX_MIN, CTX_MAX),
    Field("threads", "threads", "", "int", 1, 1, 64),
    Field("batch", "prefill batch (tokens)", "", "int", 128, 128, 4096),
    Field("window", "window", "", "int", 1, 1, 4096),
    Field("tail_skip", "tail skip", "", "int", 1, 0, 64),
    Field("swaps", "decode expert swaps", "", "int", 8, 0, 1024),
    Field("stage_read_mib", "prefill stage MiB", "", "int", 128, 0, 65536),
    Field("stage_mib", "decode stage MiB", "", "int", 32, 0, 65536),
    Field("phase_prefill", "swap: prefill free MiB", "", "int", 128, 0, 65536),
    Field("phase_decode", "swap: decode free MiB", "", "int", 128, 0, 65536),
    Field("kv", "KV cache", "", "choice"),
    Field("kv_whole", "KV whole", "", "switch"),
    Field("kv_rotate", "KV rotate", "", "switch"),
    Field("draft", "MTP on", "MTP", "switch"),
    Field("lookup", "lookup", "", "int", 1, 0, 8),
    Field("draft_vocab", "draft vocab", "", "int", 4096, 0, 262144),
    Field("draft_model", "draft file", "DRAFT HEAD", "path"),
    Field("batch_mtp", "batch MTP", "", "switch"),
    Field("temp", "temperature", "SAMPLING", "float", 0.05, 0, 2),
    Field("top_p", "top_p", "", "float", 0.05, 0, 1),
    Field("top_k", "top_k", "", "int", 1, 0, 1000),
    Field("min_p", "min_p", "", "float", 0.01, 0, 1),
    Field("presence", "presence", "", "float", 0.1, -2, 2),
    Field("preserve_thinking", "preserve thinking", "", "switch"),
    Field("ram_experts", "RAM experts (-1 = all)", "", "text"),
    Field("vram_reserve", "VRAM reserve MiB", "", "text"),
    Field("port", "port", "", "int", 1, 1024, 65535),
)

FIELD_HELP = {
    "name": "the launcher's name in both lists; save renames it",
    "gguf": "the model file this launcher runs",
    "family": "sets the preset, the KV list and the draft policy",
    "vision": "on adds the picture encoder; needs an mmproj file",
    "mmproj": "the picture encoder file; needed when pictures are on",
    "ctx": "tokens the model can hold; step 4096",
    "threads": "CPU threads for the expert work; auto fits the card",
    "batch": "prompt batch size; 1024 is the tested value",
    "window": "the most tokens that go through the model at once",
    "tail_skip": "experts a window ranks past N are left out",
    "swaps": "experts on their way into VRAM during an answer",
    "stage_read_mib": "VRAM a prompt read's staging buffer may grow to",
    "stage_mib": "VRAM an answer's staging buffer holds",
    "phase_prefill": "free VRAM the cache gives up during a read",
    "phase_decode": "free VRAM left when the cache fills back",
    "kv": "q4_0 is the standard; q8_0 and fp16 use more VRAM",
    "kv_whole": "load the whole KV cache at start; off grows it",
    "kv_rotate": "rotate KV heads so q4_0 keeps more of them",
    "draft": "the model's own MTP block, or the separate draft head",
    "lookup": "guess what followed a repeat of the last N tokens",
    "draft_vocab": "the block guesses among the first N ids",
    "draft_model": "a separate small model that proposes tokens",
    "batch_mtp": "with a batch: each answer checks its own guess",
    "temp": "sampling temperature",
    "top_p": "nucleus cut",
    "top_k": "top-k cut",
    "min_p": "minimum probability",
    "presence": "presence penalty",
    "preserve_thinking": "keep an earlier turn's thinking in the prompt",
    "ram_experts": "expert memory kept in RAM; -1 keeps all",
    "vram_reserve": "VRAM left free for the desktop, in MiB",
    "port": "the server port; 8080 is the lab port",
}


def _flag(row: dict[str, Any], key: str) -> bool:
    value = row.get(key)
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("on", "true", "1", "yes")


def is_on(row: dict[str, Any], key: str) -> bool:
    """Public switch reading for the pages."""
    return _flag(row, key)


def field_label(row: dict[str, Any], spec: Field) -> str:
    family = family_for_key(str(row.get("family") or "")) or family_for_arch(
        str(row.get("arch") or "")
    )
    if spec.key == "draft" and family and family.key == "inkling2":
        return "draft on"
    return spec.label


def field_value(row: dict[str, Any], spec: Field) -> str:
    key = spec.key
    if spec.kind == "switch":
        return "on" if _flag(row, key) else "off"
    value = row.get(key, "")
    if value in (None, ""):
        return "-"
    if spec.kind == "int":
        return str(int(float(value))) if _is_number(value) else str(value)
    if spec.kind == "float":
        return f"{float(value):g}" if _is_number(value) else str(value)
    return str(value)


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def family_of_row(row: dict[str, Any]) -> Family | None:
    return family_for_key(str(row.get("family") or "")) or family_for_arch(
        str(row.get("arch") or "")
    )


def field_availability(row: dict[str, Any], key: str) -> tuple[bool, str]:
    """Why one editor row is n/a for this model, else (True, "")."""
    family = family_of_row(row)
    header = header_for(str(row.get("gguf") or ""))
    nextn = header.nextn if header.readable else int(row.get("nextn") or 0)
    draft_file = str(row.get("draft_model") or "")
    arch = str(row.get("arch") or header.arch or "")
    vision_arch = bool(family and family.vision and arch not in NO_VISION_ARCHS)
    if key in ("vision", "mmproj") and not vision_arch:
        if family and not family.vision:
            return False, f"the {family.display} family runs text only"
        return False, "the clover_moe architecture runs text only"
    if key == "vision" and not str(row.get("mmproj") or ""):
        return False, "no picture projector (mmproj) is paired with this file"
    if key == "draft":
        if family is None:
            return False, "this file's family is unknown, so no drafter is offered"
        if not family.draft:
            return False, f"this family has no draft: {family.display} runs no drafter"
        if "mtp" in family.draft and nextn > 0:
            return True, ""
        if "file" in family.draft and draft_file:
            return True, ""
        if "file" not in family.draft:
            return False, "this family drafts only from its own MTP block"
        if family.key == "inkling2":
            return False, "set a draft file first; Inkling 2 drafts from a dflash file"
        return False, "this file carries no MTP block"
    if key == "draft_model":
        if family is None or "file" not in family.draft:
            if family is None:
                return False, "this file's family is unknown, so no drafter is offered"
            if family.key == "flint":
                return False, "the Flint family has no draft"
            return False, "this family drafts only from its own MTP block; a separate file is not used"
        if nextn > 0:
            return False, "this model has its own MTP block; a separate draft head is used only when it has none"
        if family.key == "inkling2" and str(row.get("kv") or "q4_0") != "q4_0":
            return False, "Inkling 2 drafts only with q4_0; set the KV cache to q4_0 first"
        return True, ""
    if key == "draft_vocab":
        if family is None:
            return False, "no family is set"
        if family.key == "flint":
            return False, "the Flint family has no draft"
        if "mtp" in family.draft and nextn > 0:
            return True, ""
        if "file" in family.draft and draft_file:
            return True, ""
        return False, "no MTP block and no draft file is set"
    if key == "batch_mtp":
        if family is None:
            return False, "no family is set"
        if family.key == "inkling2":
            return False, "the Inkling 2 engine takes one answer at a time; batch MTP stays off"
        if family.key == "flint":
            return False, "the Flint family has no draft"
        if nextn <= 0:
            return False, "this file carries no MTP block; batch MTP needs the block"
        return True, ""
    if key == "preserve_thinking" and not (family and family.preserve_thinking):
        return False, "only the Qwen3.6 template has this switch"
    if key == "kv" and family and str(row.get("kv") or "q4_0") not in family.kv_formats:
        return False, f"the {family.display} engine accepts {', '.join(family.kv_formats)}"
    return True, ""


@dataclass(frozen=True)
class EditorRow:
    group: str
    key: str
    label: str
    value: str
    kind: str
    ok: bool
    reason: str
    help: str


def editor_rows(row: dict[str, Any]) -> list[EditorRow]:
    out: list[EditorRow] = []
    last_group = None
    for spec in EDITOR_FIELDS:
        group = spec.group if spec.group != last_group else ""
        last_group = spec.group or last_group
        ok, reason = field_availability(row, spec.key)
        out.append(
            EditorRow(
                group=group,
                key=spec.key,
                label=field_label(row, spec),
                value=field_value(row, spec),
                kind=spec.kind,
                ok=ok,
                reason=reason,
                help=FIELD_HELP.get(spec.key, ""),
            )
        )
    return out


def field_spec(key: str) -> Field | None:
    for spec in EDITOR_FIELDS:
        if spec.key == key:
            return spec
    return None


def set_field(row: dict[str, Any], key: str, value: Any) -> tuple[bool, str]:
    """Set one editor field.  Refuses an n/a row and a bad value."""
    spec = field_spec(key)
    if spec is None:
        return False, f"unknown field {key}"
    ok, reason = field_availability(row, key)
    if not ok and key not in ("kv",):
        return False, reason
    if spec.kind == "switch":
        row[key] = str(value).strip().lower() in ("on", "true", "1", "yes")
        return True, ""
    if spec.kind in ("int", "float"):
        if key == "threads" and str(value).strip().lower() == "auto":
            row[key] = "auto"
            return True, ""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False, f"{spec.label} must be a number"
        if spec.kind == "int":
            if number != int(number):
                return False, f"{spec.label} must be a whole number"
            number = int(number)
        if spec.minimum is not None and number < spec.minimum:
            return False, f"{spec.label} is at least {spec.minimum:g}"
        if spec.maximum is not None and number > spec.maximum:
            return False, f"{spec.label} is at most {spec.maximum:g}"
        row[key] = number
        return True, ""
    if key == "family":
        family = family_for_key(str(value))
        if family is None:
            return False, f"unknown family {value}"
        row["family"] = family.key
        if str(row.get("kv") or "q4_0") not in family.kv_formats:
            row["kv"] = family.kv_formats[0]
        return True, ""
    if key == "kv":
        family = family_of_row(row)
        if family is None:
            return False, "no family is set"
        if str(value) not in family.kv_formats:
            return False, f"the {family.display} engine accepts {', '.join(family.kv_formats)}"
        row[key] = str(value)
        return True, ""
    if key == "gguf":
        text = str(value or "").strip()
        if not text:
            row["gguf"] = ""
            row["arch"] = ""
            row["quant"] = ""
            row["nextn"] = 0
            return True, ""
        header = read_header(text)
        if not header.readable:
            return False, header.reason or "the file has no readable GGUF header"
        family = family_for_arch(header.arch)
        if family is None:
            return False, f"the {header.arch} architecture is not one of the three families"
        row["gguf"] = header.path
        row["arch"] = header.arch
        row["quant"] = header.quant_name
        row["nextn"] = header.nextn
        if not str(row.get("family") or ""):
            row["family"] = family.key
        elif str(row.get("family")) != family.key:
            return False, (
                f"the file is {family.display}, not {family_display(str(row.get('family')))}"
            )
        return True, ""
    if key == "mmproj":
        text = str(value or "").strip()
        row["mmproj"] = text
        if not text:
            row["vision"] = False
            return True, ""
        if not Path(text).is_file():
            return False, "the projector file is not there"
        return True, ""
    if key == "draft_model":
        text = str(value or "").strip()
        if not text:
            row["draft_model"] = ""
            return True, ""
        problem = draft_problem(row, text)
        if problem:
            return False, problem
        row["draft_model"] = text
        return True, ""
    row[key] = str(value)
    return True, ""


def adjust_field(row: dict[str, Any], key: str, delta: int) -> tuple[bool, str]:
    spec = field_spec(key)
    if spec is None or spec.kind not in ("int", "float"):
        return False, "this row does not step"
    ok, reason = field_availability(row, key)
    if not ok:
        return False, reason
    current = row.get(key)
    if key == "threads" and str(current or "").lower() == "auto":
        current = 6
    try:
        number = float(current)
    except (TypeError, ValueError):
        number = float(spec.minimum or 0)
    result = number + spec.step * delta
    if spec.kind == "int":
        result = int(round(result))
    else:
        result = round(result, 2)
    return set_field(row, key, result)


def _int_value(value: Any, default: int) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def _float_value(value: Any, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def validate_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not str(row.get("name") or "").strip():
        errors.append("name is empty")
    header = header_for(str(row.get("gguf") or ""))
    state = model_state(row, header)
    if state.word != "ready":
        errors.append(f"the model is {state.word}: {state.reason or 'no file'}")
    checks = (
        ("ctx", CTX_MIN, CTX_MAX, "context"),
        ("batch", 128, 4096, "prefill batch"),
        ("window", 1, 4096, "window"),
        ("tail_skip", 0, 64, "tail skip"),
        ("lookup", 0, 8, "lookup"),
        ("draft_vocab", 0, 262144, "draft vocab"),
        ("port", 1024, 65535, "port"),
    )
    for key, low, high, label in checks:
        value = row.get(key)
        if value in (None, ""):
            continue
        try:
            number = int(float(str(value)))
        except (TypeError, ValueError):
            errors.append(f"{label} must be a whole number")
            continue
        if not low <= number <= high:
            errors.append(f"{label} is outside {low}..{high}")
    threads = str(row.get("threads") or "auto")
    if threads.lower() != "auto":
        if not threads.isdigit() or not 1 <= int(threads) <= 64:
            errors.append("threads is 1..64 or auto")
    for key, label in (("temp", "temperature"), ("top_p", "top_p"), ("min_p", "min_p")):
        try:
            number = float(str(row.get(key) if row.get(key) not in (None, "") else 0))
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number")
            continue
        if number < 0 or (key == "top_p" and number > 1) or (key == "min_p" and number > 1):
            errors.append(f"{label} is out of range")
    family = family_of_row(row)
    if family is None:
        errors.append("family is not set")
    else:
        if str(row.get("kv") or "q4_0") not in family.kv_formats:
            errors.append(f"the KV format must be {', '.join(family.kv_formats)}")
    if _flag(row, "vision"):
        if family is None or not family.vision or str(row.get("arch")) in NO_VISION_ARCHS:
            errors.append("pictures are not available for this family")
        mmproj = str(row.get("mmproj") or "")
        if not mmproj:
            errors.append("pictures are on but no projector is set")
        elif not Path(mmproj).is_file():
            errors.append("the projector file is not there")
    draft = str(row.get("draft_model") or "")
    if draft:
        problem = draft_problem(row, draft)
        if problem:
            errors.append(problem)
    return errors


# --------------------------------------------------------------------------
# Run config
# --------------------------------------------------------------------------
def run_config_for(row: dict[str, Any], lab: Any = None) -> dict[str, Any]:
    lab = _lab(lab) if lab is not None else None
    threads = row.get("threads")
    threads_text = "auto" if str(threads or "auto").lower() == "auto" else str(_int_value(threads, 6))
    args = [
        "--model",
        str(row.get("gguf") or ""),
        "--max-context",
        str(_int_value(row.get("ctx"), 131072)),
        "--kv",
        str(row.get("kv") or "q4_0"),
        "--threads",
        threads_text,
        "--prompt-batch",
        str(_int_value(row.get("batch"), 1024)),
    ]
    optional = (
        ("window", "--window"),
        ("tail_skip", "--tail-skip"),
        ("swaps", "--expert-swaps"),
        ("stage_read_mib", "--stage-read-mib"),
        ("stage_mib", "--stage-mib"),
        ("lookup", "--lookup"),
        ("draft_vocab", "--draft-vocab"),
        ("ram_experts", "--ram-experts-mib"),
        ("vram_reserve", "--vram-reserve-mib"),
    )
    for key, flag in optional:
        value = row.get(key)
        if value in (None, ""):
            continue
        if flag == "--lookup" and _int_value(value, 0) <= 0:
            continue
        if flag == "--draft-vocab":
            family = family_of_row(row)
            if family is None:
                continue
            if "mtp" not in family.draft and not str(row.get("draft_model") or ""):
                continue
        args += [flag, str(_int_value(value, 0)) if str(value).isdigit() else str(value)]
    if _flag(row, "kv_whole"):
        args.append("--kv-whole")
    if _flag(row, "kv_rotate"):
        args.append("--kv-rotate")
    phase_pre = _int_value(row.get("phase_prefill"), 0)
    phase_dec = _int_value(row.get("phase_decode"), 0)
    if phase_pre or phase_dec:
        args += ["--phase-swap", f"{phase_pre},{phase_dec}"]
    draft_file = str(row.get("draft_model") or "")
    if draft_file:
        args += ["--draft-model", draft_file]
    if not _flag(row, "draft"):
        args.append("--no-draft")
    if _flag(row, "batch_mtp"):
        args.append("--batch-mtp")
    mmproj = str(row.get("mmproj") or "")
    if _flag(row, "vision") and mmproj:
        args += ["--mmproj", mmproj]

    cfg: dict[str, Any] = {
        "launcher_id": str(row.get("id") or ""),
        "args": args,
        "model_name": str(row.get("name") or ""),
        "display_name": str(row.get("title") or row.get("name") or ""),
        "port": _int_value(row.get("port"), 8080),
        "open_browser": False,
        "sampling": {
            "temperature": _float_value(row.get("temp"), 0.0),
            "top_p": _float_value(row.get("top_p"), 1.0),
            "top_k": _int_value(row.get("top_k"), 0),
            "min_p": _float_value(row.get("min_p"), 0.0),
            "presence_penalty": _float_value(row.get("presence"), 0.0),
        },
        "arch": str(row.get("arch") or ""),
    }
    if lab is not None:
        engine = Path(lab.engine_file)
        if engine.is_file():
            cfg["exe"] = str(engine)
        cfg["cwd"] = str(lab.dev_root)
    family = family_of_row(row)
    if family and family.key == "qwen36":
        cfg["env"] = {"STRATA_GDN_MMA": "1"}
    if family and family.preserve_thinking and _flag(row, "preserve_thinking"):
        cfg["preserve_thinking"] = True
    if _flag(row, "vision") and mmproj:
        cfg["vision"] = {"mmproj": mmproj, "model": str(row.get("gguf") or "")}
    return cfg


def run_config_path(lab: Any, row: dict[str, Any]) -> Path:
    lab = _lab(lab)
    name = _slug(str(row.get("id") or "model"))
    return Path(lab.run_dir) / f"{name}.json"


def write_run_config(lab: Any, row: dict[str, Any]) -> Path:
    lab = _lab(lab)
    path = run_config_path(lab, row)
    _atomic_write(path, json.dumps(run_config_for(row, lab), indent=2) + "\n")
    return path


@dataclass(frozen=True)
class SaveResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    models_path: Path | None = None
    run_path: Path | None = None
    message: str = ""


def save_editor(lab: Any, row: dict[str, Any]) -> SaveResult:
    lab = _lab(lab)
    errors = validate_row(row)
    if errors:
        return SaveResult(False, errors, message=errors[0])
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row["saved"] = now
    models_path = store_row(lab, row)
    run_path = write_run_config(lab, row)
    return SaveResult(
        True,
        [],
        models_path,
        run_path,
        f"saved {now} to {models_path.name} and {run_path.name}",
    )


# --------------------------------------------------------------------------
# Draft and projector candidates
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    path: str
    label: str
    where: str
    score: int
    in_use: bool = False
    ok: bool = True
    reason: str = ""


def _name_tokens(path: str) -> list[str]:
    tokens = re.split(r"[^a-z0-9.]+", Path(path).name.lower())
    return [
        token
        for token in tokens
        if len(token) >= 3 and not _DRAFT_TOKEN_SKIP.match(token)
    ]


def _scope(pattern: re.Pattern[str], gguf: str):
    """Yield (file, base score, where) in the legacy order and scope."""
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
        return sorted(
            (item for item in found if len(item.relative_to(directory).parts) <= depth),
            key=lambda item: str(item).lower(),
        )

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


def _candidates(gguf: str, pattern: re.Pattern[str]) -> list[tuple[Path, int, str]]:
    seen: set[str] = set()
    out: list[tuple[Path, int, str]] = []
    tokens = _name_tokens(gguf)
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


def draft_candidates(lab: Any, row: dict[str, Any]) -> list[Candidate]:
    """Every draft file near this model, with its refusal reason."""
    gguf = str(row.get("gguf") or "")
    family = family_of_row(row)
    if not gguf or family is None or "file" not in family.draft:
        return []
    header = header_for(gguf)
    if header.readable and header.nextn > 0:
        return []
    model_size = size_bytes(row)
    catalog_paths = {
        str(item.get("gguf") or "").lower() for item in load_rows(lab).rows if item.get("gguf")
    }
    in_use = str(row.get("draft_model") or "")
    out: list[Candidate] = []
    for item, score, where in _candidates(gguf, re.compile(r"(?i)\.gguf$")):
        key = str(item).lower()
        if key == gguf.lower() or key in catalog_paths:
            continue
        reason = ""
        try:
            length = item.stat().st_size
        except OSError:
            continue
        if not _DRAFT_MARK_RE.search(item.name):
            continue
        if length <= 0:
            reason = "the file is empty"
        elif length > DRAFT_MAX_BYTES:
            reason = "the file is larger than 200 MB"
        elif model_size and length > model_size * DRAFT_MAX_SHARE:
            reason = "the file is larger than a quarter of the model"
        if not reason:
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


def find_draft(lab: Any, row: dict[str, Any]) -> str:
    for candidate in draft_candidates(lab, row):
        if candidate.ok and not candidate.in_use:
            return candidate.path
    return ""


def draft_problem(row: dict[str, Any], draft: str) -> str:
    """Why one file cannot be this model's draft head, else ""."""
    if not draft:
        return "no file"
    if not Path(draft).is_file():
        return "that file is gone"
    model = header_for(str(row.get("gguf") or ""))
    head = read_header(draft)
    if not head.readable:
        return "the drafter has no readable GGUF header"
    if not model.readable:
        return "the model has no readable GGUF header"
    family = family_of_row(row)
    if family is None or "file" not in family.draft:
        if family is not None and family.key == "flint":
            return "the Flint family has no draft"
        return "this family does not take a separate draft file"
    if "dflash" in head.arch.lower():
        if model.arch != "inkling2":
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
    if model.arch == "inkling2" and str(row.get("kv") or "q4_0") != "q4_0":
        return "Inkling 2 drafts only with q4_0; set the KV cache to q4_0 first"
    if model.arch == "inkling2" and "dflash" not in head.arch.lower():
        return "Inkling 2 drafts only from a dflash file"
    return ""


def projector_candidates(lab: Any, row: dict[str, Any]) -> list[Candidate]:
    gguf = str(row.get("gguf") or "")
    if not gguf:
        return []
    family = family_of_row(row)
    arch = str(row.get("arch") or "")
    if family is None or not family.vision or arch in NO_VISION_ARCHS:
        return []
    in_use = str(row.get("mmproj") or "")
    out: list[Candidate] = []
    for item, score, where in _candidates(gguf, re.compile(r"(?i)mmproj")):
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


def find_projector(gguf: str) -> str:
    header = header_for(gguf)
    family = family_for_arch(header.arch)
    if family is None or not family.vision or header.arch in NO_VISION_ARCHS:
        return ""
    candidates = projector_candidates_for_path(gguf)
    return candidates[0].path if candidates else ""


def projector_candidates_for_path(gguf: str) -> list[Candidate]:
    out: list[Candidate] = []
    for item, score, where in _candidates(gguf, re.compile(r"(?i)mmproj")):
        out.append(Candidate(str(item), _label(str(item)), where, score))
    return out


def use_draft(row: dict[str, Any], path: str) -> tuple[bool, str]:
    if not path:
        row["draft_model"] = ""
        return True, ""
    problem = draft_problem(row, path)
    if problem:
        return False, problem
    row["draft_model"] = path
    row["draft"] = True
    if _int_value(row.get("window"), 1) < 2:
        row["window"] = 8
    if _int_value(row.get("lookup"), 0) < 1:
        row["lookup"] = 2
    return True, ""


def use_projector(row: dict[str, Any], path: str) -> tuple[bool, str]:
    family = family_of_row(row)
    arch = str(row.get("arch") or "")
    if family is None or not family.vision or arch in NO_VISION_ARCHS:
        return False, "this family runs text only"
    if not path:
        row["mmproj"] = ""
        row["vision"] = False
        return True, ""
    if not Path(path).is_file():
        return False, "the projector file is not there"
    row["mmproj"] = path
    row["vision"] = True
    return True, ""


def apply_family(row: dict[str, Any], family_key: str) -> tuple[bool, str]:
    return set_field(row, "family", family_key)


__all__ = [
    "Candidate",
    "CTX_MAX",
    "CTX_MIN",
    "EDITOR_FIELDS",
    "EditorRow",
    "FAMILIES",
    "FIELD_HELP",
    "Family",
    "LoadResult",
    "ModelState",
    "SaveResult",
    "ScanResult",
    "add_row",
    "adjust_field",
    "apply_family",
    "draft_candidates",
    "draft_problem",
    "editor_rows",
    "family_defaults",
    "family_display",
    "family_for_arch",
    "family_for_key",
    "family_for_name",
    "family_of_row",
    "field_availability",
    "field_label",
    "field_spec",
    "field_value",
    "find_draft",
    "find_projector",
    "find_row",
    "header_for",
    "load_rows",
    "model_state",
    "new_row",
    "projector_candidates",
    "projector_candidates_for_path",
    "quant_from_name",
    "remove_row",
    "row_from_header",
    "row_summary",
    "run_config_for",
    "run_config_path",
    "save_editor",
    "save_rows",
    "scan_folder",
    "set_field",
    "size_bytes",
    "size_text",
    "store_row",
    "unique_id",
    "use_draft",
    "use_projector",
    "validate_row",
    "write_run_config",
]
