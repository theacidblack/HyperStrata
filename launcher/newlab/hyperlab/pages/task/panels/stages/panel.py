"""Stage marks: one row per stage with a running/done/failed word."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import Panel
from ...model import TaskModel


class StagePanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Stages", "Each step and its state.", **kwargs)
        self.model: TaskModel | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Static("", id="task-stages", classes="form")

    def set_model(self, model: TaskModel | None) -> None:
        self.model = model
        self.render_stages()

    def render_stages(self) -> None:
        try:
            body = self.query_one("#task-stages", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        if self.model is None or not self.model.stages:
            body.update("no stage yet")
            return
        lines = []
        for name, state, reason in self.model.mark_rows():
            line = f"{name:<12} {state}"
            if reason:
                line = f"{line}   {reason}"
            lines.append(line)
        body.update("\n".join(lines))
