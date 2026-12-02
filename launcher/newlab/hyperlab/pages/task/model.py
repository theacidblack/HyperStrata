"""One task model for the venv job, the build and the server start (X05).

A task is a title, an ordered list of stages and the live lines the runner
prints.  The page paints this object; the service that started the work owns
it.  The build and the server start use the same shape, so one screen shows
all three.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

WAITING = "waiting"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

MARK = {
    WAITING: "-",
    RUNNING: ">",
    DONE: "+",
    FAILED: "x",
    CANCELLED: "!",
}


@dataclass
class TaskStage:
    name: str
    state: str = WAITING
    reason: str = ""

    @property
    def mark(self) -> str:
        return MARK.get(self.state, "-")


@dataclass
class TaskModel:
    title: str = "Task"
    stages: list[TaskStage] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    state: str = RUNNING
    cancelled: bool = False
    note: str = ""
    load: dict | None = None
    origin: str = ""

    # --- reading -------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.state in (DONE, FAILED, CANCELLED)

    @property
    def ok(self) -> bool:
        return self.state == DONE

    @property
    def current(self) -> TaskStage | None:
        for stage in self.stages:
            if stage.state == RUNNING:
                return stage
        return None

    @property
    def status_word(self) -> str:
        if self.cancelled:
            return "cancelled"
        if self.state == DONE:
            return "done"
        if self.state == FAILED:
            return "failed"
        return "working"

    def elapsed(self, now: float | None = None) -> float:
        end = self.ended if self.ended is not None else (now or time.monotonic())
        return max(0.0, end - self.started)

    def mark_rows(self) -> list[tuple[str, str, str]]:
        """(name, state word, reason), one row per stage."""
        return [(stage.name, stage.state, stage.reason) for stage in self.stages]

    def stage_text(self) -> str:
        if not self.stages:
            return "--"
        return "  ".join(f"{stage.mark} {stage.name}" for stage in self.stages)

    def last_line(self) -> str:
        for line in reversed(self.lines):
            if line.strip():
                return line.strip()
        return ""

    # --- writing -------------------------------------------------------
    def add_line(self, line: str) -> None:
        text = str(line).rstrip()
        if text.strip():
            self.lines.append(text)
            if len(self.lines) > 500:
                self.lines = self.lines[-500:]

    def begin(self, index: int = 0) -> None:
        if not self.stages:
            return
        for position, stage in enumerate(self.stages):
            if position < index and stage.state != FAILED:
                stage.state = DONE
            elif position == index:
                stage.state = RUNNING
            elif stage.state not in (DONE, FAILED):
                stage.state = WAITING
        self.state = RUNNING

    def set_stage(self, name: str, state: str, reason: str = "") -> bool:
        for stage in self.stages:
            if stage.name == name:
                stage.state = state
                stage.reason = reason
                return True
        return False

    def advance(self) -> None:
        for index, stage in enumerate(self.stages):
            if stage.state == RUNNING:
                stage.state = DONE
                if index + 1 < len(self.stages):
                    self.stages[index + 1].state = RUNNING
                else:
                    self.finish(True)
                return

    def fail(self, reason: str = "", line: str = "") -> None:
        if line:
            self.add_line(line)
        current = self.current
        if current is not None:
            current.state = FAILED
            current.reason = reason
        self.note = reason
        self.state = FAILED
        self.ended = time.monotonic()

    def finish(self, ok: bool = True, reason: str = "") -> None:
        current = self.current
        if current is not None:
            current.state = DONE if ok else FAILED
        if not ok:
            self.note = reason
        self.state = DONE if ok else FAILED
        self.ended = time.monotonic()

    def cancel(self) -> None:
        current = self.current
        if current is not None:
            current.state = CANCELLED
        self.cancelled = True
        self.state = CANCELLED
        self.ended = time.monotonic()

    def restart_last_stage(self) -> bool:
        """Put the last stage back to running; the earlier marks stay done."""
        if not self.stages:
            return False
        stage = self.stages[-1]
        stage.state = RUNNING
        stage.reason = ""
        self.cancelled = False
        self.note = ""
        self.ended = None
        self.state = RUNNING
        self.add_line(f"[stage] restarting {stage.name}")
        return True

    # --- constructors --------------------------------------------------
    @classmethod
    def for_stages(cls, title: str, names: Iterable[str], **kwargs) -> "TaskModel":
        model = cls(title=title, **kwargs)
        model.stages = [TaskStage(name) for name in names]
        model.begin(0)
        return model

    @classmethod
    def for_venv(cls, result) -> "TaskModel":  # noqa: ANN001 - VenvResult without an import
        names = [step.name for step in getattr(result, "steps", ())]
        if not names:
            names = ["venv", "pip", "requirements", "imports"]
        model = cls.for_stages("Making a private Python for the lab", names)
        for step in getattr(result, "steps", ()):
            for line in getattr(step, "lines", ()):
                model.add_line(line)
            model.set_stage(step.name, DONE if step.ok else FAILED)
        if getattr(result, "ok", False):
            for stage in model.stages:
                if stage.state == WAITING:
                    stage.state = DONE
            model.finish(True)
        else:
            model.note = getattr(result, "reason", "") or "the private Python failed"
            model.state = FAILED
            model.ended = time.monotonic()
        return model

    @classmethod
    def for_build(cls, title: str = "Building the engine") -> "TaskModel":
        return cls.for_stages(title, ("configure", "build"))

    @classmethod
    def for_server(cls, title: str, load: dict | None = None) -> "TaskModel":
        model = cls.for_stages(title, ("resolve", "tokenizer", "server"))
        model.load = load
        return model


__all__ = [
    "CANCELLED",
    "DONE",
    "FAILED",
    "MARK",
    "RUNNING",
    "TaskModel",
    "TaskStage",
    "WAITING",
]
