"""One row per launcher: its state word and the reason behind it.

The order is the catalog order.  A running launcher takes its state from the
engine's own phase; every other row is read from the file on disk.  Nothing is
claimed about a model the lab has not looked at.

Ported from ``legacy/lab/screens/dashboard.ps1`` (``Get-DashState``,
``Get-RunStatus``) and ``legacy/lab/serverproc.ps1`` (``Get-ReadyMap``,
``Get-RunBlock``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperlab import catalog
from hyperlab.services import archs
from hyperlab.services import models as models_service

# The engine phase word becomes the row's state word; a loaded model is ready.
RUNNING_STATES = {
    "loading": "loading",
    "prefill": "prefill",
    "answering": "answering",
    "ready": "ready",
    "done": "ready",
    "failed": "failed",
}

STATE_WORDS = (
    "ready",
    "loading",
    "prefill",
    "answering",
    "stopped",
    "failed",
    "missing file",
    "not ready",
)

# How each state paints: a glyph, a word, and the palette role that carries it.
# Accent is a cursor, never a state; only ``failed`` is the red role.
STATE_MARKS: dict[str, tuple[str, str, str]] = {
    "running": ("*", "running", "ok"),
    "ready": ("+", "ready", "ok"),
    "stopped": ("o", "stopped", "muted"),
    "failed": ("x", "failed", "bad"),
    "missing file": ("-", "no file", "warn"),
    "not ready": ("!", "not ready", "warn"),
}


def short_context(value: str) -> str:
    """131072 -> 131k; anything else is left as the user wrote it."""
    try:
        number = int(float(str(value)))
    except (TypeError, ValueError):
        return str(value)
    if number >= 1024 and number % 1024 == 0:
        return f"{number // 1024}k"
    return str(number)


def draft_word(model: dict) -> str:
    """MTP, a draft file, both off, or no drafter for this family."""
    arch = str(model.get("arch") or model.get("family") or "")
    family = archs.arch_row(str(model.get("family") or "")) or archs.arch_row(arch)
    if family is None:
        return "drafter none"
    live = model.get("draft")
    if isinstance(live, str):
        live = live.strip().lower() in ("on", "true", "1", "yes")
    mtp = "mtp" in family.draft
    draft_file = str(model.get("draft_model") or "").strip()
    if mtp and live is not False:
        return "drafter MTP"
    if draft_file:
        return f"drafter {Path(draft_file).stem}"
    if mtp:
        return "drafter MTP off"
    return "drafter none"


def file_name(model: dict) -> str:
    """The GGUF file's own name, for the detail block, never the row identity."""
    raw = str(model.get("gguf") or "").strip()
    if not raw:
        return ""
    return raw.replace("\\", "/").rsplit("/", 1)[-1]


def pictures_word(model: dict) -> str:
    """Pictures on, off, or none when no projector is paired."""
    mmproj = str(model.get("mmproj") or "")
    if not mmproj:
        return "no pictures"
    on = model.get("vision")
    if isinstance(on, str):
        on = on.strip().lower() in ("on", "true", "1", "yes")
    return "pictures on" if on else "pictures off"


@dataclass
class LauncherRow:
    id: str
    title: str
    state: str
    reason: str
    running: bool
    model: dict[str, Any]
    file_ok: bool = True


def _title(model: dict[str, Any]) -> str:
    return str(
        model.get("title") or model.get("name") or model.get("id") or "model"
    )


def state_marks(row: LauncherRow) -> tuple[str, str, str]:
    """The selected row's (glyph, word, palette role) for every painter."""
    key = "running" if row.running else row.state
    return STATE_MARKS.get(key, STATE_MARKS["not ready"])


def _last_run_id(service: Any) -> str:
    run = catalog.newest_run(getattr(service, "lab", None) or catalog.paths())
    return run.stem if run is not None else ""


def build_rows(service: Any, models: list[dict[str, Any]] | None = None) -> list[LauncherRow]:
    """Every launcher with its state and one reason sentence."""
    rows = models if models is not None else service.models()
    snapshot = service.snapshot()
    alive = bool(snapshot.alive)
    running_id = str(service.running_model_id() or "") if alive else ""
    phase = str(service.phase() or "") if alive else ""
    last_id = _last_run_id(service)
    failed = snapshot.state == "failed"
    failure = str(snapshot.detail or "").strip()

    out: list[LauncherRow] = []
    for model in rows:
        ident = str(model.get("id") or "")
        title = _title(model)
        running = bool(ident) and ident == running_id
        reason = ""
        file_ok = True
        if running:
            state = RUNNING_STATES.get(phase, "ready")
            reason = _running_reason(state)
        else:
            state = models_service.model_state(model)
            word = state.word
            if word == "ready":
                state_word = "ready"
                reason = ""
                if ident and ident == last_id:
                    if failed and failure:
                        state_word = "failed"
                        reason = failure
                    elif not alive:
                        state_word = "stopped"
                        reason = "the last run stopped; Enter starts it again"
            elif word in ("missing", "no file"):
                state_word = "missing file"
                file_ok = False
                reason = (
                    f"{state.reason or 'the model file is not there'}; "
                    "press enter to open the editor"
                )
            else:
                state_word = "not ready"
                reason = (
                    f"{state.reason or 'this engine cannot load the file'}; "
                    "press enter to open the editor"
                )
            state = state_word
        out.append(
            LauncherRow(
                id=ident,
                title=title,
                state=state,
                reason=reason or "",
                running=running,
                model=dict(model),
                file_ok=file_ok,
            )
        )
    return out


def _running_reason(state: str) -> str:
    return {
        "loading": "the engine is reading the model",
        "prefill": "the engine is reading the prompt",
        "answering": "the engine is writing tokens",
        "failed": "the engine reported a failure",
        "ready": "the model is loaded and waiting",
    }.get(state, "the server is running")


__all__ = [
    "LauncherRow",
    "RUNNING_STATES",
    "STATE_MARKS",
    "STATE_WORDS",
    "build_rows",
    "draft_word",
    "file_name",
    "pictures_word",
    "short_context",
    "state_marks",
]
