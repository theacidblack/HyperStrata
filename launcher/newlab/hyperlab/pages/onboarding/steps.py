"""The first-run checklist (X02): Python, engine, model folder.

Three steps in the order the lab needs them.  A step is done or not done, gives
one sentence, and names the key that fixes it.  The screen appears once for a
lab with no ready model, and every navigation key leaves it and does the normal
thing, so the tab bar is never blocked.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ... import catalog, platform

MARK_DONE = "[+]"
MARK_TODO = "[ ]"


@dataclass(frozen=True)
class OnboardStep:
    key: str
    label: str
    done: bool
    sentence: str
    fix: str
    fix_key: str

    @property
    def mark(self) -> str:
        return MARK_DONE if self.done else MARK_TODO

    @property
    def word(self) -> str:
        return "done" if self.done else "not done"

    def line(self, width: int = 78) -> str:
        body = f"{self.mark} {self.label:<9} {self.word}: {self.sentence}"
        fix = "" if self.done else f"  press {self.fix_key} to {self.fix}"
        text = f"{body}{fix}"
        return text if len(text) <= width else text[: max(0, width - 1)] + "\u2026"


Folders = Callable[[catalog.LabPaths], list[str]]


def _read_folders(lab: catalog.LabPaths) -> list[str]:
    path = Path(lab.lab_home) / "folders.txt"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]


def _has_model_file(lab: catalog.LabPaths) -> bool:
    models, _status = catalog.load_models(lab)
    return any(str(model.gguf or "").strip() for model in models)


def python_present(lab: catalog.LabPaths | None = None) -> bool:
    lab = lab or catalog.paths()
    venv = platform.venv_dir()
    if any(
        platform.venv_python(venv, host).is_file()
        for host in (platform.WINDOWS, platform.LINUX, platform.MACOS)
    ):
        return True
    # The lab is running, so this interpreter is a working Python.  A portable
    # install outside the venv path must not make the step falsely say no.
    if sys.executable and Path(sys.executable).is_file():
        return True
    try:
        from ..services import programs

        return bool(programs.Programs(lab).probe("python").ok)
    except Exception:  # noqa: BLE001 - a probe may never stop the screen
        return False


def onboard_steps(
    lab: catalog.LabPaths | None = None,
    *,
    python_check: Callable[[], bool] | None = None,
    engine_check: Callable[[], bool] | None = None,
    folders: Folders | None = None,
) -> list[OnboardStep]:
    lab = lab or catalog.paths()
    has_python = python_check() if python_check is not None else python_present(lab)
    has_engine = (
        engine_check() if engine_check is not None else Path(lab.engine_file).is_file()
    )
    chosen = folders(lab) if folders is not None else _read_folders(lab)
    has_folder = bool(chosen) or _has_model_file(lab)
    return [
        OnboardStep(
            "python",
            "Python",
            has_python,
            "the lab's own Python is ready"
            if has_python
            else "the lab has no Python 3.11 or newer yet",
            "make the lab's own private Python",
            "t",
        ),
        OnboardStep(
            "engine",
            "Engine",
            has_engine,
            "the engine for this card is built"
            if has_engine
            else "the engine for this card is not built yet",
            "open the Engine page, then press Enter on its build row",
            "e",
        ),
        OnboardStep(
            "folder",
            "Models",
            has_folder,
            "a folder with model files is set"
            if has_folder
            else "the lab has no model folder yet",
            "open Setup and add your model folder",
            "s",
        ),
    ]


def all_done(steps: list[OnboardStep]) -> bool:
    return bool(steps) and all(step.done for step in steps)
