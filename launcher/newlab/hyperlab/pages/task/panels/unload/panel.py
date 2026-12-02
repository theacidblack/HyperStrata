"""The unload view: one state until the port is free."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from hyperlab.components import FormRow, Panel, StatusChip
from ...load import UnloadState

ROWS = (
    ("MODEL", "unload-model"),
    ("PORT", "unload-port"),
    ("STATE", "unload-state"),
    ("ELAPSED", "unload-elapsed"),
)

_CHIP = {"unloading": "warn", "unloaded": "ok"}


class UnloadPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Unload", "The state changes when the port is free.", **kwargs)
        self.state: UnloadState | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield StatusChip("UNLOADING", "warn", id="unload-chip")
        for label, row_id in ROWS:
            yield FormRow(label, "--", value_id=row_id)

    def set_state(self, state: UnloadState) -> None:
        self.state = state
        try:
            self.query_one("#unload-chip", StatusChip).set_text(
                state.word.upper(), _CHIP.get(state.word, "neutral")
            )
            self.query_one("#unload-model", Static).update(state.title)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        self.query_one("#unload-port", Static).update(str(state.port))
        self.query_one("#unload-state", Static).update(state.detail)
        self.query_one("#unload-elapsed", Static).update(f"{state.elapsed:.1f} s")

    def reload(self) -> None:
        if self.state is not None:
            self.set_state(self.state)


__all__ = ["UnloadPanel"]
