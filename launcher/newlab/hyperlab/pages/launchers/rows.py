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
from typing import Any

from hyperlab import catalog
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
                reason = "the model file is there"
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
                reason=reason or "no reason recorded",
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


__all__ = ["LauncherRow", "RUNNING_STATES", "STATE_WORDS", "build_rows"]
