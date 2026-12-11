"""Model rows: state, size, creation, copy, validation and the catalog read.

Split out of :mod:`hyperlab.services.models`; the public names are re-exported
there.  This module owns the row value and the one add path, never the folder
walk (``model_scan``) or the editor's field table (``editor_fields``).
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from . import catalog_store, discovery
from .editor_fields import (
    CTX_MAX,
    CTX_MIN,
    _flag,
    _int_value,
    family_of_row,
)
from .gguf import GgufHeader, read_header
from .model_families import (
    CONTEXT_PRESETS,
    CONTEXT_VALUES,
    FAMILIES,
    Family,
    NO_VISION_ARCHS,
    _REFUSED,
    _SCAN_ARCHS,
    family_for_arch,
    family_for_key,
    serve_problem,
)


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


def _mark_updated_once(rows: list[dict[str, Any]], lab: Any) -> None:
    """Flag launchers an engine update auto-resolved, exactly once each.

    A row whose saved flags the current engine would drop or complete
    (resolution notes) gets ``_updated_once`` for this load and a
    ``_resolved_seen`` stamp; the stamp persists with the next catalog
    save, so the marker shows once per distinct resolution and never again
    until the engine changes the answer.
    """
    try:
        from . import runconfig

        base = _lab(lab)
        engine = runconfig.resolve_engine(base)
        if not engine or not Path(str(engine)).is_file():
            return
        # Cache only: probing spawns the binary, and a marker must never
        # stall the load that paints the table.  Once any start/update has
        # probed this engine the marker works; before that it stays silent.
        if not runconfig.engine_probe_ready(engine):
            return
        allowed = runconfig.probe_engine_options(engine)
        if allowed is None:
            return
        defaults = runconfig.probe_engine_defaults(engine) or {}
        present_core = {
            f"--{name}" for name in defaults
            if f"--{name}" in runconfig.CORE_PRESET_FLAGS and f"--{name}" in allowed
        }
    except Exception:  # noqa: BLE001 - a marker never breaks a load
        return
    import hashlib

    for row in rows:
        try:
            from . import args as args_service

            mapping = args_service.convert_args_to_map(row) or {}
            notes = [
                f"dropped {k} (this engine does not list it)"
                for k in mapping
                if str(k).startswith("--") and str(k) not in allowed
            ]
            notes += [
                f"added {flag} {defaults[flag.lstrip('-')]} (new engine default)"
                for flag in sorted(present_core)
                if flag not in mapping
            ]
        except Exception:  # noqa: BLE001 - one bad row keeps no marker
            continue
        if not notes:
            continue
        stamp = hashlib.sha1(
            f"{engine}|{'|'.join(sorted(notes))}".encode()
        ).hexdigest()[:12]
        if str(row.get("_resolved_seen") or "") != stamp:
            row["_updated_once"] = True
            row["_resolved_seen"] = stamp
            row["_resolved_notes"] = sorted(notes)


def load_rows(lab: Any = None) -> LoadResult:
    """Read the lab catalog through the store: merge, repair, quarantine."""
    base = _lab(lab)
    state = catalog_store.load_catalog(base)
    _mark_updated_once(state.rows, base)
    return LoadResult(
        state.rows,
        state.notes,
        state.status,
        state.path,
        state.first_run,
        state.load_failed,
    )


def save_rows(lab: Any, rows: Iterable[dict[str, Any]]) -> Path:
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
    # Every variant of a supported family is accepted; readiness applies the
    # family gate and the serve rules, never an import-only gate.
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
    return catalog_store.unique_model_id(_slug(base), gguf, taken)


def header_for(gguf: str) -> GgufHeader:
    return discovery.header_for(gguf)


def catalog_paths(lab: Any, loaded: LoadResult | None = None) -> list[str]:
    """The GGUF files already in the catalog, for the draft scope.

    ``loaded`` is one catalog object an action already read; passing it keeps
    the action to a single load.
    """
    rows = loaded.rows if loaded is not None else load_rows(lab).rows
    return [str(item.get("gguf") or "") for item in rows if item.get("gguf")]


# --------------------------------------------------------------------------
# Rows: new, add, remove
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
        # Empty is the engine's own default (the cache is left as it is).  An
        # int zero would read as "0,0": arg_value turns 0 into the string "0",
        # which is truthy, so a blank launcher would emit --phase-swap 0,0 and
        # pin the cache instead of leaving it free.
        "phase_prefill": "",
        "phase_decode": "",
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
        projector = discovery.find_mmproj(header.path)
        if projector:
            row["mmproj"] = projector
            row["vision"] = True
    row["draft"] = False
    row["mtp"] = bool(header.nextn > 0 and "mtp" in family.draft)
    return row


def launcher_row(
    lab: Any,
    header: GgufHeader,
    taken: Iterable[str] = (),
    draft_scope: list[str] | None = None,
) -> dict[str, Any]:
    """One complete launcher row from a readable GGUF header.

    This is the only add path.  The family defaults, the arch's default preset,
    the file's own context limit and the args map all land here, so a scan and
    the interactive picker produce the same ready-to-run launcher.
    """
    family = family_for_arch(header.arch)
    if family is None:
        raise ValueError(f"the {header.arch} architecture is not supported")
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
            scope = draft_scope if draft_scope is not None else catalog_paths(lab)
            head = discovery.find_draft(row, scope)
        except Exception:  # noqa: BLE001 - a missing head is not a failed add
            head = ""
        if head:
            row["draft_model"] = head
    return row


def launcher_from_file(
    lab: Any, path: str, loaded: LoadResult | None = None
) -> tuple[dict[str, Any] | None, str]:
    """One complete launcher from one GGUF file, with the owner defaults.

    Family, context, KV, batch, pictures and port are filled from the file and
    the family default preset, so Enter is the only step the user needs.
    ``loaded`` is the catalog the caller already read, so one action loads it
    once.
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
    problem = serve_problem(header, family)
    if problem:
        return None, problem
    loaded = loaded or load_rows(lab)
    taken = [str(row.get("id") or "") for row in loaded.rows]
    return launcher_row(lab, header, taken, catalog_paths(lab, loaded)), ""


def add_row(
    lab: Any, row: dict[str, Any], loaded: LoadResult | None = None
) -> Path:
    lab = _lab(lab)
    rows = list((loaded or load_rows(lab)).rows)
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


def remove_row_result(
    lab: Any, model_id: str, loaded: LoadResult | None = None
) -> tuple[bool, str]:
    """Remove a launcher; the backup message says why when it did not land."""
    lab = _lab(lab)
    rows = (loaded or load_rows(lab)).rows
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


def write_failed(result: Any) -> str:
    """'' when a catalog write landed, else the one sentence that says why."""
    if isinstance(result, Path):
        return ""
    return str(getattr(result, "message", "") or "the model list was not written")


def find_row(
    lab: Any, model_id: str, loaded: LoadResult | None = None
) -> dict[str, Any] | None:
    for row in (loaded or load_rows(lab)).rows:
        if str(row.get("id") or "") == model_id:
            return row
    return None


def store_row(
    lab: Any, row: dict[str, Any], loaded: LoadResult | None = None
) -> Path:
    """Replace one row by id, or append it; save the catalog."""
    lab = _lab(lab)
    rows = list((loaded or load_rows(lab)).rows)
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
        problem = discovery.draft_problem(row, draft)
        if problem:
            errors.append(problem)
    return errors


__all__ = [
    "LoadResult",
    "_lab",
    "add_row",
    "catalog_paths",
    "context_label",
    "copy_row",
    "family_defaults",
    "find_row",
    "header_for",
    "launcher_from_file",
    "launcher_row",
    "load_rows",
    "model_state",
    "new_row",
    "next_context",
    "pictures_text",
    "quick_state",
    "remove_row",
    "remove_row_result",
    "row_from_header",
    "row_summary",
    "save_rows",
    "size_bytes",
    "size_text",
    "store_row",
    "unique_id",
    "unique_name",
    "validate_row",
    "write_failed",
]
