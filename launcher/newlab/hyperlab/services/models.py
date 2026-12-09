"""Model catalog facade: one public name for the split model services.

The work lives in focused modules and this file keeps the names pages and
tests already import:

* ``model_families`` - the family registry and the gates built on it;
* ``model_rows``     - a row's state, size, creation, copy and validation;
* ``model_scan``     - the GGUF listing and the missing-launcher read;
* ``model_pickers``  - draft, projector and family candidates;
* ``editor_fields``  - the editor's field table;
* ``run_config_writer`` - the one save path and run-config writer.

The folder scan is the one writing workflow kept here: it is one user action
with a cancel, and it calls ``save_rows`` through this module so a test can
replace that write.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gguf import GgufHeader, quant_from_name, read_header
from .model_families import (  # noqa: F401 - the public names stay here
    CONTEXT_PRESETS,
    CONTEXT_VALUES,
    DRAFT_MAX_BYTES,
    DRAFT_MAX_SHARE,
    FAMILIES,
    NO_VISION_ARCHS,
    Family,
    _REFUSED,
    _SCAN_ARCHS,
    family_display,
    family_for_arch,
    family_for_key,
    family_for_name,
    serve_problem,
)
from .model_pickers import (  # noqa: F401 - the public names stay here
    Candidate,
    apply_family,
    draft_candidates,
    draft_problem,
    find_draft,
    find_projector,
    projector_candidates,
    projector_candidates_for_path,
    use_draft,
    use_projector,
)
from .model_rows import (  # noqa: F401 - the public names stay here
    LoadResult,
    ModelState,
    _lab,
    add_row,
    context_label,
    copy_row,
    family_defaults,
    find_row,
    header_for,
    launcher_from_file,
    launcher_row,
    load_rows,
    model_state,
    new_row,
    next_context,
    pictures_text,
    quick_state,
    remove_row,
    remove_row_result,
    row_from_header,
    row_summary,
    save_rows,
    size_bytes,
    size_text,
    store_row,
    unique_id,
    unique_name,
    validate_row,
    write_failed,
)
from .model_scan import (  # noqa: F401 - the public names stay here
    GGUF_SKIP_RE,
    GgufFile,
    _SKIP_NAME_RE,
    auto_launchers,
    discovered_files,
    gguf_file,
    model_roots,
)

# --------------------------------------------------------------------------
# The one folder scan: it adds rows and can be cancelled between files
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Editor fields and the run-config save (their modules own the work)
# --------------------------------------------------------------------------
from .editor_fields import (  # noqa: F401,E402 - the public names stay on models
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
from .run_config_writer import (  # noqa: F401,E402 - the public names stay on models
    SaveResult,
    run_config_for,
    run_config_path,
    save_editor,
    write_run_config,
)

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
