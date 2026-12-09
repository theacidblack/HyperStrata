"""Run config and the editor save: one writer, one save path.

Split out of :mod:`hyperlab.services.models`; the public names are re-exported
there so pages keep importing ``models.save_editor`` and friends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def _lab(lab: Any) -> Any:
    from . import models

    return models._lab(lab)


def run_config_for(row: dict[str, Any], lab: Any = None) -> dict[str, Any]:
    """The one run-config writer: ``runconfig.build_run_config``."""
    from . import runconfig

    return runconfig.build_run_config(row, lab)


def run_config_path(lab: Any, row: dict[str, Any]) -> Path:
    from . import runconfig

    lab = _lab(lab)
    return runconfig.run_config_path(lab, row)


def write_run_config(
    lab: Any,
    row: dict[str, Any],
    notes: list[str] | None = None,
    probe: bool = True,
) -> Path:
    from . import runconfig

    lab = _lab(lab)
    return runconfig.write_run_config(lab, row, notes=notes, probe=probe)


@dataclass(frozen=True)
class SaveResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    models_path: Path | None = None
    run_path: Path | None = None
    message: str = ""


def save_editor(
    lab: Any, row: dict[str, Any], probe: bool = True
) -> SaveResult:
    """Write the row, then its run config.

    ``probe=False`` never starts the engine on this thread: it writes the
    config from the cached help answer (or keeps the flags) and returns, so a
    caller with a UI thread can save first and probe on a worker.
    """
    from . import args as args_service
    from . import models

    lab = _lab(lab)
    errors = models.validate_row(row)
    if errors:
        return SaveResult(False, errors, message=errors[0])

    args_service.sync_fields_to_args(row)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row["saved"] = now
    models_path = models.store_row(lab, row)
    if not isinstance(models_path, Path):
        return SaveResult(False, [models_path.message], message=models_path.message)
    notes: list[str] = []
    run_path = write_run_config(lab, row, notes=notes, probe=probe)
    if not isinstance(run_path, Path):
        return SaveResult(
            False,
            [run_path.message],
            models_path=models_path,
            message=run_path.message,
        )
    message = f"saved {now} to {models_path.name} and {run_path.name}"
    if notes:
        message = f"{message}. " + "; ".join(notes)
    return SaveResult(
        True,
        [],
        models_path,
        run_path,
        message,
    )
