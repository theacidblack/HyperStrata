"""Actions as one line of chips with the state on its own line.

No card, no border: a CAPS header, one row of chips, then one state line.
The chips never wrap; the state text always starts the next line.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from hyperlab import plan
from hyperlab.components import ActionChip, Section


class ActionsPanel(Section):
    DEFAULT_CSS = """
    ActionsPanel .action-row {
        height: 1;
        width: 1fr;
    }
    ActionsPanel .action-row ActionChip {
        height: 1;
        width: auto;
        border: none;
        padding: 0 $space-1;
        margin-right: $space-1;
        text-wrap: nowrap;
    }
    ActionsPanel #engine-action-note {
        height: auto;
        width: 1fr;
        color: $on-surface-variant;
    }
    """

    def __init__(self) -> None:
        super().__init__("Actions")
        self._note = ""

    def compose(self) -> ComposeResult:
        yield self.header()
        with Horizontal(classes="action-row"):
            yield ActionChip("Build", "filled", id="engine-build")
            yield ActionChip("Start", "outlined", id="engine-start")
            yield ActionChip("Stop", "outlined", id="engine-stop")
            yield ActionChip("Setup", "outlined", id="engine-open-build")
        yield Static("", id="engine-action-note")

    def set_state(self, current: plan.Plan, running: bool) -> None:
        blocked = bool(current.blockers)
        self.query_one("#engine-build", ActionChip).set_variant(
            "disabled" if blocked else "filled"
        )
        self.query_one("#engine-start", ActionChip).set_variant(
            "disabled" if running else "outlined"
        )
        self.query_one("#engine-stop", ActionChip).set_variant(
            "outlined" if running else "disabled"
        )
        note = "running" if running else ("build blocked" if blocked else "idle")
        self.query_one("#engine-action-note", Static).update(self._note or note)

    def set_note(self, text: str) -> None:
        self._note = text
        try:
            self.query_one("#engine-action-note", Static).update(text)
        except Exception:  # noqa: BLE001 - not mounted yet
            pass


__all__ = ["ActionsPanel"]
