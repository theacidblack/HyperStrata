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

# Elapsed is not a row here: the view's own subtitle carries the one clock,
# so a task and a load never show the same duration twice.
ROWS = (
    ("MODEL", "load-model"),
    ("FAMILY", "load-family"),
    ("STAGE", "load-stage"),
    ("PROGRESS", "load-progress"),
    ("DETAIL", "load-detail"),
    ("LAST LINE", "load-line-age"),
)

_CHIP = {"loading": "warn", "ready": "ok", "failed": "error"}


def _fit_end(text: str, width: int) -> str:
    """Cut once, with an ellipsis, so a name never ends in a hard cut."""
    text = str(text)
    if width <= 0 or len(text) <= width:
        return text
    return text[: max(0, width - 1)] + "\u2026"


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
            self.query_one("#load-model", Static).update(
                _fit_end(state.title, max(4, (self.size.width or 80) - 26))
            )
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        self.query_one("#load-family", Static).update(state.family or "--")
        self.query_one("#load-stage", Static).update(state.phase)
        progress = state.progress or state.word
        if state.busy:
            progress = f"{progress}  {state.busy}"
        self.query_one("#load-progress", Static).update(progress)
        self.query_one("#load-detail", Static).update(state.detail)
        age = state.line_age_text or "--"
        if state.stalled:
            age = f"{age}   STALLED"
        self.query_one("#load-line-age", Static).update(age)
        for index in range(LOAD_LINE_ROWS):
            value = state.engine_lines[index] if index < len(state.engine_lines) else ""
            self.query_one(f"#load-line-{index}", Static).update(value)

    def reload(self) -> None:
        if self.state is not None:
            self.set_state(self.state)


__all__ = ["LoadPanel"]
