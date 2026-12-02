"""Live task lines: every line the runner printed, newest at the end."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import RichLog, Static

from hyperlab.components import Panel
from ...model import TaskModel


class LogPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Output", "The last 500 lines; end follows.", **kwargs)
        self.model: TaskModel | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Static("", id="task-log-head", classes="caption")
        yield RichLog(
            id="task-log",
            highlight=False,
            markup=False,
            wrap=True,
            max_lines=500,
        )

    def set_model(self, model: TaskModel | None) -> None:
        self.model = model
        self.render_log()

    def render_log(self) -> None:
        try:
            log = self.query_one("#task-log", RichLog)
            head = self.query_one("#task-log-head", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        log.clear()
        lines = self.model.lines if self.model is not None else []
        for line in lines[-500:]:
            log.write(line)
        head.update(f"{len(lines)} line(s)")

    def reload(self) -> None:
        self.render_log()
