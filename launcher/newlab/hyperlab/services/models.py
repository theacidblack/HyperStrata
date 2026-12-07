"""Model catalog, scan, editor values and the draft / projector pickers.

Every write stays inside the lab data folder: ``models.json`` and the run
config under ``run/``.  No engine is started and no weight is read.
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from . import discovery
from .gguf import GgufHeader, quant_from_name, read_header

DRAFT_MAX_BYTES = 200 * 1024 * 1024
DRAFT_MAX_SHARE = 0.25

# The context presets this engine ships with.  131072 is the floor (owner
# order 2026-11-26): no screen may offer or write a lower value.
CONTEXT_PRESETS: tuple[tuple[int, str], ...] = (
    (131072, "128K"),
    (163840, "160K"),
    (196608, "192K"),
    (262144, "256K"),
)
CONTEXT_VALUES: tuple[int, ...] = tuple(value for value, _label in CONTEXT_PRESETS)
GGUF_SKIP_RE = re.compile(r"(?i)(^mmproj|mmproj-|dspark|-(?!00001)\d{5}-of-|\.part$)")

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
    # True when the server refuses a start without the family's own chat
    # template: the bundled Qwen template never stands in for Flint or Inkling.
    native_template: bool = False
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
            "draft": False,
            "mtp": True,
            "mtp_guesses": "3",
            "ngram": True,
            "ngram_guesses": "7",
            "ngram_match": "2",
            "kv": "q4_0",
            "ram_experts": "",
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
        native_template=True,
        defaults={
            "ctx": 131072,
            "temp": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 1,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": False,
            "mtp_guesses": "3",
            "ngram": True,
            "ngram_guesses": "7",
            "ngram_match": "0",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)flint", "flint"),),
    ),
    Family(
        key="inkling2",
        display="Inkling 2",
        archs=("inkling2", "inkling2_loop"),
        scan_archs=("inkling2", "inkling2_loop"),
        # q4_0 only until the q8_0 and fp16 lanes land.
        kv_formats=("q4_0",),
        vision=True,
        preserve_thinking=False,
        draft=("file",),
        native_template=True,
        defaults={
            "ctx": 131072,
            "temp": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 1,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": False,
            "mtp_guesses": "3",
            "ngram": True,
            "ngram_guesses": "7",
            "ngram_match": "2",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)inkling", "inkling2"),),
    ),
    Family(
        key="qwen4",
        display="Qwen4",
        archs=("qwen4exp",),
        scan_archs=("qwen4exp",),
        kv_formats=("q4_0", "q8_0", "fp16"),
        vision=True,
        preserve_thinking=True,
        draft=("mtp",),
        native_template=False,
        defaults={
            "ctx": 131072,
            "temp": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence": 0.0,
            "batch": 1024,
            "window": 8,
            "tail_skip": 2,
            "swaps": 64,
            "draft": False,
            "mtp": True,
            "mtp_guesses": "2",
            "ngram": False,
            "ngram_guesses": "7",
            "ngram_match": "2",
            "kv": "q4_0",
            "ram_experts": "",
        },
        guess=((r"(?i)qwen4", "qwen4"),),
    ),
)

_BY_ARCH = {arch: family for family in FAMILIES for arch in family.archs}
_BY_KEY = {family.key: family for family in FAMILIES}
NO_VISION_ARCHS = ("clover_moe",)
_SCAN_ARCHS = {arch for family in FAMILIES for arch in family.scan_archs}
_REFUSED = {arch: why for family in FAMILIES for arch, why in family.refused.items()}

_SKIP_NAME_RE = re.compile(
    r"(?i)(^mmproj|mmproj-|dspark|-(?!00001)\d{5}-of-|\.part$)"
)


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


LOOP_ARCH = "inkling2_loop"


def loop_problem(header: GgufHeader) -> str:
    """Why the 24-layer loop file is not a launcher, else "".

    It is the same family for a file listing, but a launcher made from it
    would run a different model than the Inkling 2 row it claims.
    """
    if str(header.arch or "") == LOOP_ARCH and int(header.layers or 0) == 24:
        return (
            "the 24-layer loop file is a different model; pair the Inkling 2 "
            "file that carries its own loop layout"
        )
    return ""


def serve_problem(header: GgufHeader, family: Family | None) -> str:
    """Why the lab cannot serve this file yet, in one sentence; '' when it can.

    A launcher that would fail on its first start is not a launcher: the
    tokenizer pack needs the file's own vocabulary, and Flint and Inkling 2
    need their own chat template.  The check reads the header only.
    """
    if family is None:
        return ""
    if (header.quant_name or "").upper().startswith("IQ"):
        return (
            "this stack ships no IQ quants; add a Q4, Q5, Q6 or Q8 file"
        )
    if header.vocab <= 0:
        return (
            "the file carries no tokenizer vocabulary, so the lab cannot build "
            "its tokenizer pack"
        )
    if family.native_template and not header.chat_template:
        return (
            f"the file has no chat template, and the {family.display} family "
            "needs its own; use a file that carries tokenizer.chat_template"
        )
    return ""


# --------------------------------------------------------------------------
# Paths, JSON and atomic writes (lab folder only)
# --------------------------------------------------------------------------
def _lab(lab: Any) -> Any:
    if lab is not None:
        return lab
    from hyperlab import catalog

    return catalog.paths()


@dataclass(frozen=True)
class LoadResult:
    rows: list[dict[str, Any]]
    notes: list[str]
    status: str
    path: Path
    first_run: bool = False
    load_failed: bool = False


def load_rows(lab: Any = None) -> LoadResult:
    """Read the lab catalog through the store: merge, repair, quarantine."""
    from . import catalog_store

    state = catalog_store.load_catalog(_lab(lab))
    return LoadResult(
        state.rows,
        state.notes,
        state.status,
        state.path,
        state.first_run,
        state.load_failed,
    )


def save_rows(lab: Any, rows: Iterable[dict[str, Any]]) -> Path:
    from . import catalog_store

    lab = _lab(lab)
    return catalog_store.save_catalog(lab, rows)


# --------------------------------------------------------------------------
# Row state, size, id
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelState:
    word: str
    reason: str = ""


def model_state(row: dict[str, Any], header: GgufHeader | None = None) -> ModelState:
    gguf = str(row.get("gguf") or "")
    if not gguf:
        return ModelState("no file", "no model file is set")
    if not Path(gguf).is_file():
        return ModelState("missing", "the file is not there")
    header = header or header_for(gguf)
    if not header.readable:
        return ModelState("not ready", header.reason or "the file has no readable GGUF header")
    # The 24-layer loop file is refused when it would become a launcher (see
    # launcher_row, launcher_from_file, scan_folder and gguf_file).  A row that
    # already exists is the same Inkling 2 family in its loop layout, so it is
    # ready and runnable; readiness never re-applies the import gate.
    if header.arch in _REFUSED:
        return ModelState("not ready", _REFUSED[header.arch])
    family = family_for_arch(header.arch)
    if family is None or header.arch not in _SCAN_ARCHS:
        return ModelState(
            "not ready",
            f"the {header.arch or 'unknown'} architecture is not one of the four families",
        )
    problem = serve_problem(header, family)
    if problem:
        return ModelState("not ready", problem)
    return ModelState("ready")


def quick_state(row: dict[str, Any]) -> ModelState | None:
    """The state a row already proves without reading its GGUF header.

    A missing file, an empty file field and an architecture the row itself
    names as refused are known from a cheap stat and the row.  None means the
    answer needs the header, so a worker must read it.
    """
    gguf = str(row.get("gguf") or "")
    if not gguf or not Path(gguf).is_file():
        return model_state(row)
    arch = str(row.get("arch") or "").strip()
    if arch:
        if arch in _REFUSED:
            return ModelState("not ready", _REFUSED[arch])
        family = family_for_arch(arch)
        if family is None or arch not in _SCAN_ARCHS:
            return ModelState(
                "not ready",
                f"the {arch or 'unknown'} architecture is not one of the four families",
            )
    return None


_SHARD_RE = re.compile(
    r"^(?P<prefix>.*)-\d{5}-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)


def _shard_group(path: Path) -> list[Path]:
    """Every shard of the same model, or just ``path`` for a single file.

    A shard group is one prefix and one ``-of-NNNNN`` total; a sibling with a
    different total or a different prefix is a different model, never summed.
    """
    match = _SHARD_RE.match(path.name)
    if not match:
        return [path]
    group = re.compile(
        r"^"
        + re.escape(match.group("prefix"))
        + r"-\d{5}-of-"
        + re.escape(match.group("total"))
        + r"\.gguf$",
        re.IGNORECASE,
    )
    try:
        siblings = [
            item
            for item in path.parent.iterdir()
            if item.is_file() and group.match(item.name)
        ]
    except OSError:
        return [path]
    return sorted(siblings, key=lambda item: item.name) or [path]


def size_bytes(row: dict[str, Any]) -> int:
    total = 0
    for item in _shard_group(Path(str(row.get("gguf") or ""))):
        try:
            total += item.stat().st_size
        except OSError:
            pass
    return total


def size_text(row: dict[str, Any]) -> str:
    size = size_bytes(row)
    return f"{size / (1024 ** 3):.1f} GB" if size else "--"


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return cleaned or "model"


def unique_id(base: str, gguf: str, taken: Iterable[str] = ()) -> str:
    from . import catalog_store

    return catalog_store.unique_model_id(_slug(base), gguf, taken)


def header_for(gguf: str) -> GgufHeader:
    from . import discovery

    return discovery.header_for(gguf)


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
        "kv": family.defaults.get("kv", "q4_0"),
        "ram_experts": family.defaults.get("ram_experts", ""),
        "threads": "auto",
        "pin": "auto",
        "stage_read_mib": "",
        "stage_mib": "",
        "phase_prefill": 0,
        "phase_decode": 0,
        "kv_whole": False,
        "kv_rotate": True,
        "draft": family.defaults.get("draft", bool(family.draft)),
        "mtp": family.defaults.get("mtp", False),
        "mtp_guesses": str(family.defaults.get("mtp_guesses", "0")),
        "ngram": family.defaults.get("ngram", False),
        "ngram_guesses": str(family.defaults.get("ngram_guesses", "0")),
        "ngram_match": str(family.defaults.get("ngram_match", "0")),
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
    row["draft"] = False
    row["mtp"] = bool(header.nextn > 0 and "mtp" in family.draft)
    return row


def launcher_row(
    lab: Any, header: GgufHeader, taken: Iterable[str] = ()
) -> dict[str, Any]:
    """One complete launcher row from a readable GGUF header.

    This is the only add path.  The family defaults, the arch's default preset,
    the file's own context limit and the args map all land here, so a scan and
    the interactive picker produce the same ready-to-run launcher.
    """
    family = family_for_arch(header.arch)
    if family is None:
        raise ValueError(f"the {header.arch} architecture is not supported")
    loop = loop_problem(header)
    if loop:
        raise ValueError(loop)
    problem = serve_problem(header, family)
    if problem:
        raise ValueError(problem)
    row = row_from_header(header, taken)
    from . import presets as preset_service

    preset = preset_service.default_preset(lab, family.key)
    if preset:
        preset_service.apply_preset(row, preset)
    # The preset is the working context; a file's own stated limit may only
    # lower it.  A file below the floor still starts at 131072.
    if header.context:
        stated = max(CTX_MIN, min(int(header.context), CTX_MAX))
        row["ctx"] = min(int(row.get("ctx") or CTX_MIN), stated)
    row["port"] = family_defaults(family).get("port", 8080)
    from . import args as args_service

    args_service.sync_fields_to_args(row)
    # A separate draft head beside the model is paired here, so the launcher is
    # ready to run without the user hunting for it.  The model's own MTP block
    # wins; a draft file is only for a family that takes one.
    if "file" in family.draft and not row.get("mtp") and not row.get("draft_model"):
        try:
            head = find_draft(lab, row)
        except Exception:  # noqa: BLE001 - a missing head is not a failed add
            head = ""
        if head:
            row["draft_model"] = head
    return row


def launcher_from_file(lab: Any, path: str) -> tuple[dict[str, Any] | None, str]:
    """One complete launcher from one GGUF file, with the owner defaults.

    Family, context, KV, batch, pictures and port are filled from the file and
    the family default preset, so Enter is the only step the user needs.
    """
    lab = _lab(lab)
    header = read_header(path)
    if not header.readable:
        return None, header.reason or "the file has no readable GGUF header"
    if header.arch in _REFUSED:
        return None, _REFUSED[header.arch]
    family = family_for_arch(header.arch)
    if family is None or header.arch not in _SCAN_ARCHS:
        return None, f"the {header.arch or 'unknown'} architecture is not one of the four families"
    loop = loop_problem(header)
    if loop:
        return None, loop
    problem = serve_problem(header, family)
    if problem:
        return None, problem
    taken = [str(row.get("id") or "") for row in load_rows(lab).rows]
    return launcher_row(lab, header, taken), ""


@dataclass(frozen=True)
class ScanResult:
    folder: str
    found: int = 0
    added: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    unreadable: int = 0
    status: str = ""
    error: str = ""
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def text(self) -> str:
        if self.error:
            return self.error
        if not self.folder:
            return self.status or "no folder"
        if not Path(self.folder).is_dir():
            return f"the folder is not there: {self.folder}"
        if self.cancelled:
            return f"scan cancelled in {Path(self.folder).name}; nothing new was saved"
        if self.found == 0:
            return f"no model files in {self.folder}"
        return (
            f"found {self.found} model file(s) in {Path(self.folder).name}: "
            f"{len(self.added)} added, {len(self.skipped)} skipped"
        )


def write_failed(result: Any) -> str:
    """'' when a catalog write landed, else the one sentence that says why."""
    if isinstance(result, Path):
        return ""
    return str(getattr(result, "message", "") or "the model list was not written")


def scan_folder(
    lab: Any, folder: str, add: bool = True, cancel: Any = None
) -> ScanResult:
    """Add every supported file in one folder; ``cancel`` stops between files.

    ``cancel`` is anything with ``is_set()`` (a ``threading.Event``).  A
    cancelled scan writes nothing: the rows it had read stay out of the
    catalog so a stop never leaves a half scan saved.
    """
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
    cancelled = False
    try:
        files = sorted(root.rglob("*.gguf"))
    except OSError:
        return ScanResult(folder=str(root), status="the folder cannot be read")
    for path in files:
        if cancel is not None and cancel.is_set():
            cancelled = True
            break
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
        loop = loop_problem(header)
        if loop:
            skipped.append((str(path), loop))
            continue
        if header.arch in _REFUSED:
            skipped.append((str(path), _REFUSED[header.arch]))
            continue
        if header.arch not in _SCAN_ARCHS:
            skipped.append(
                (str(path), f"the {header.arch} architecture is not one of the four families")
            )
            continue
        family = family_for_arch(header.arch)
        problem = serve_problem(header, family)
        if problem:
            skipped.append((str(path), problem))
            continue
        key = str(path).lower()
        if key in known:
            skipped.append((str(path), "already listed"))
            continue
        row = launcher_row(lab, header, taken)
        taken.append(row["id"])
        rows.append(row)
        added.append(row)
        known.add(key)
    error = ""
    if add and added and not cancelled:
        try:
            saved = save_rows(lab, rows)
        except Exception as exc:  # noqa: BLE001 - one sentence, never a traceback
            error = str(exc)
        else:
            error = write_failed(saved)
        if error:
            # Nothing reached the catalog: do not claim a single row.
            added = []
    if cancelled:
        added = []
    return ScanResult(
        folder=str(root),
        found=found,
        added=added,
        skipped=skipped,
        unreadable=unreadable,
        status=(
            f"scan cancelled in {root.name}"
            if cancelled
            else f"found {found} model file(s) in {root.name}"
        ),
        error=error,
        cancelled=cancelled,
    )


def add_row(lab: Any, row: dict[str, Any]) -> Path:
    lab = _lab(lab)
    rows = load_rows(lab).rows
    rows.append(row)
    return save_rows(lab, rows)


def _paired_ids(rows: list[dict[str, Any]], model_id: str) -> list[str]:
    """The row and the pictures launcher made from it, in legacy order."""
    ids = [model_id]
    if not model_id.endswith("-vision"):
        vision_id = f"{model_id}-vision"
        if any(str(row.get("id") or "") == vision_id for row in rows):
            ids.append(vision_id)
    return ids


def remove_row(lab: Any, model_id: str) -> bool:
    """Remove one launcher, its pictures pair and both run configs."""
    return remove_row_result(lab, model_id)[0]


def remove_row_result(lab: Any, model_id: str) -> tuple[bool, str]:
    """Remove a launcher; the backup message says why when it did not land."""
    lab = _lab(lab)
    rows = load_rows(lab).rows
    ids = _paired_ids(rows, model_id)
    kept = [row for row in rows if str(row.get("id") or "") not in ids]
    if len(kept) == len(rows):
        return False, ""
    try:
        saved = save_rows(lab, kept)
    except Exception as exc:  # noqa: BLE001 - one sentence, no traceback
        return False, str(exc)
    error = write_failed(saved)
    if error:
        return False, error
    for ident in ids:
        config = Path(lab.run_dir) / f"{_slug(ident)}.json"
        try:
            config.unlink()
        except OSError:
            pass
    return True, ""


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


def pictures_text(row: dict[str, Any]) -> str:
    """The pictures switch and, when it cannot be used, the family rule."""
    family = family_of_row(row)
    arch = str(row.get("arch") or "")
    if family is None or not family.vision or arch in NO_VISION_ARCHS:
        if family is not None and not family.vision:
            return f"pictures n/a: the {family.display} family runs text only"
        return "pictures n/a: the clover_moe architecture runs text only"
    if not _flag(row, "vision"):
        return "pictures off"
    if not str(row.get("mmproj") or ""):
        return "pictures n/a: no picture projector (mmproj) is paired with this file"
    return "pictures on"


def context_label(value: Any) -> str:
    """The short name of a context value: 128K, 160K, else the number."""
    for number, label in CONTEXT_PRESETS:
        if _int_value(value, -1) == number:
            return label
    return str(value or "--")


def next_context(current: Any) -> int:
    """The next preset in the cycle; an off-cycle value goes to the next above."""
    values = list(CONTEXT_VALUES)
    now = _int_value(current, CONTEXT_VALUES[0])
    if now in values:
        return values[(values.index(now) + 1) % len(values)]
    above = [value for value in values if value > now]
    return above[0] if above else values[0]


# --------------------------------------------------------------------------
# Copy a launcher; discover GGUF files; build the missing launchers
# --------------------------------------------------------------------------
def unique_name(name: str, taken: Iterable[str] = ()) -> str:
    """One name that no row in the catalog carries, in plain words."""
    base = " ".join(str(name or "").split()) or "Model"
    names = {str(item).strip().lower() for item in taken if str(item).strip()}
    if base.lower() not in names:
        return base
    index = 2
    while f"{base} {index}".lower() in names:
        index += 1
    return f"{base} {index}"


def copy_row(row: dict[str, Any], name: str, taken: Iterable[str] = ()) -> dict[str, Any]:
    """A full launcher copy: every field and the args map, a new id and name."""
    names = list(taken)
    item = deepcopy(row)
    item["name"] = unique_name(name, names)
    item["title"] = item["name"]
    item.pop("saved", None)
    item["id"] = unique_id(
        "copy", f"{row.get('gguf') or ''}:{item['name']}:{len(names)}", names
    )
    return item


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

    ``launcher=True`` applies the rules that only matter when the file will
    become a launcher row (the 24-layer loop file); a file listing keeps
    showing it as the same family.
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
    loop = loop_problem(header) if launcher else ""
    if loop:
        return GgufFile(
            str(target),
            target.name,
            size,
            family_for_arch(header.arch).key if family_for_arch(header.arch) else "",
            header.arch,
            False,
            loop,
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
    from . import discovery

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


# --------------------------------------------------------------------------
# Editor fields (implemented in editor_fields, re-exported here)
# --------------------------------------------------------------------------
from .editor_fields import (  # noqa: F401 - the public names stay on models
    CTX_MAX,
    CTX_MIN,
    EDITOR_FIELDS,
    FIELD_HELP,
    EditorRow,
    Field,
    _flag,
    _float_value,
    _int_value,
    adjust_field,
    editor_rows,
    family_of_row,
    field_availability,
    field_label,
    field_spec,
    field_value,
    is_on,
    set_field,
)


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
    family = family_of_row(row) or family_for_arch(header.arch)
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
# Run config (implemented in run_config_writer, re-exported here)
# --------------------------------------------------------------------------
from .run_config_writer import (  # noqa: F401 - the public names stay on models
    SaveResult,
    run_config_for,
    run_config_path,
    save_editor,
    write_run_config,
)


# --------------------------------------------------------------------------
# Draft and projector candidates
# --------------------------------------------------------------------------
#: One file candidate.  Discovery owns the type; this name is re-exported so
#: pages that import ``models.Candidate`` keep working.
Candidate = discovery.Candidate


def _catalog_paths(lab: Any) -> list[str]:
    """The GGUF files already in the catalog, for the draft scope."""
    return [
        str(item.get("gguf") or "")
        for item in load_rows(lab).rows
        if item.get("gguf")
    ]


def draft_candidates(lab: Any, row: dict[str, Any]) -> list[Candidate]:
    """Every draft file near this model, with its refusal reason."""
    return discovery.draft_candidates(row, _catalog_paths(lab))


def find_draft(lab: Any, row: dict[str, Any]) -> str:
    return discovery.find_draft(row, _catalog_paths(lab))


def draft_problem(row: dict[str, Any], draft: str) -> str:
    """Why one file cannot be this model's draft head, else ""."""
    return discovery.draft_problem(row, draft)


def projector_candidates(lab: Any, row: dict[str, Any]) -> list[Candidate]:
    return list(discovery.mmproj_candidates(row))


def find_projector(gguf: str) -> str:
    return discovery.find_mmproj(gguf)


def projector_candidates_for_path(gguf: str) -> list[Candidate]:
    return list(discovery.mmproj_candidates(gguf))


def use_draft(row: dict[str, Any], path: str) -> tuple[bool, str]:
    if not path:
        row["draft_model"] = ""
        return True, ""
    problem = draft_problem(row, path)
    if problem:
        return False, problem
    row["draft_model"] = path
    row["draft"] = True
    row["mtp"] = False
    if _int_value(row.get("window"), 1) < 2:
        row["window"] = 8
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
    "CONTEXT_PRESETS",
    "CONTEXT_VALUES",
    "Candidate",
    "CTX_MAX",
    "CTX_MIN",
    "EDITOR_FIELDS",
    "EditorRow",
    "FAMILIES",
    "FIELD_HELP",
    "Family",
    "GgufFile",
    "LoadResult",
    "ModelState",
    "SaveResult",
    "ScanResult",
    "add_row",
    "adjust_field",
    "apply_family",
    "auto_launchers",
    "context_label",
    "copy_row",
    "discovered_files",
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
    "gguf_file",
    "header_for",
    "launcher_from_file",
    "launcher_row",
    "load_rows",
    "model_roots",
    "model_state",
    "new_row",
    "next_context",
    "projector_candidates",
    "projector_candidates_for_path",
    "quant_from_name",
    "quick_state",
    "remove_row",
    "row_from_header",
    "row_summary",
    "run_config_for",
    "run_config_path",
    "save_editor",
    "save_rows",
    "scan_folder",
    "serve_problem",
    "set_field",
    "size_bytes",
    "size_text",
    "store_row",
    "unique_id",
    "unique_name",
    "use_draft",
    "use_projector",
    "validate_row",
    "write_run_config",
]
