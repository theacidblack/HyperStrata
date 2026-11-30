"""Actions panel: Build, Start, Stop and the Build setup screen."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

from strata_lab import plan
from strata_lab.components import ActionChip, Panel


class ActionsPanel(Panel):
    DEFAULT_CSS = """
    ActionsPanel .action-row {
        height: 1;
    }
    ActionsPanel .action-row ActionChip {
        height: 1;
        border: none;
        padding: 0 $space-1;
        margin-right: $space-1;
    }
    """

    def __init__(self) -> None:
        super().__init__("Actions", "Build, Start, Stop.")
        self._note = ""

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Horizontal(classes="action-row"):
            yield ActionChip("Build", "filled", id="engine-build")
            yield ActionChip("Start", "outlined", id="engine-start")
            yield ActionChip("Stop", "outlined", id="engine-stop")
            yield ActionChip("Setup", "outlined", id="engine-open-build")
        yield Static("", id="engine-action-note", classes="caption")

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
