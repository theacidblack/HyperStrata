"""The load view: model, one busy indicator, and the engine's own lines.

The percentage comes only from the engine's own line.  With no percentage the
indicator is an indeterminate frame and the row names the stage, so the view
never invents progress.  The engine's lines sit below in one fixed value
column, exactly as the engine printed them.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import FormRow, Panel, StatusChip
from ...load import LOAD_LINE_ROWS, LoadState

ROWS = (
    ("MODEL", "load-model"),
    ("FAMILY", "load-family"),
    ("STAGE", "load-stage"),
    ("PROGRESS", "load-progress"),
    ("ELAPSED", "load-elapsed"),
    ("DETAIL", "load-detail"),
)

_CHIP = {"loading": "warn", "ready": "ok", "failed": "error"}


class LoadPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Load", "The engine's own percentage, or the stage.", **kwargs)
        self.state: LoadState | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield StatusChip("LOADING", "warn", id="load-chip")
        for label, row_id in ROWS:
            yield FormRow(label, "--", value_id=row_id)
        # The engine's own lines, one fixed label column and one fixed value
        # column, so every line starts on the same cell.
        for index in range(LOAD_LINE_ROWS):
            yield FormRow(
                "ENGINE" if index == 0 else "",
                "",
                value_id=f"load-line-{index}",
            )

    def set_state(self, state: LoadState) -> None:
        self.state = state
        try:
            self.query_one("#load-chip", StatusChip).set_text(
                state.word.upper(), _CHIP.get(state.word, "neutral")
            )
            self.query_one("#load-model", Static).update(state.title)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        self.query_one("#load-family", Static).update(state.family or "--")
        self.query_one("#load-stage", Static).update(state.phase)
        progress = state.progress
        if state.busy:
            progress = f"{progress}  {state.busy}"
        self.query_one("#load-progress", Static).update(progress)
        self.query_one("#load-elapsed", Static).update(state.elapsed or "--")
        self.query_one("#load-detail", Static).update(state.detail)
        for index in range(LOAD_LINE_ROWS):
            value = state.engine_lines[index] if index < len(state.engine_lines) else ""
            self.query_one(f"#load-line-{index}", Static).update(value)

    def reload(self) -> None:
        if self.state is not None:
            self.set_state(self.state)


__all__ = ["LoadPanel"]
