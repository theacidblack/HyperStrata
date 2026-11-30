"""The selected model: summary, path and repair notes in their own panel."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from strata_lab.components import Panel
from strata_lab import catalog
from strata_lab.services import models as service


class DetailPanel(Panel):
    def __init__(self) -> None:
        super().__init__("Detail", "Selected model.")

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield Static("", id="models-detail")
        yield Static("", id="models-notes")

    def _width(self) -> int:
        return max(20, (self.size.width or 60) - 8)

    def show(self, row: dict | None, state: service.ModelState | None = None) -> None:
        detail = self.query_one("#models-detail", Static)
        detail.styles.text_wrap = "nowrap"
        detail.styles.text_overflow = "ellipsis"
        if row is None:
            detail.update("")
            return
        state = state or service.model_state(row)
        width = self._width()
        name = catalog.shorten_middle(str(row.get("name") or "--"), width)
        summary = catalog.shorten_middle(service.row_summary(row), width)
        path = catalog.shorten_middle(str(row.get("gguf") or "(no file yet)"), width)
        quant = str(row.get("quant") or service.quant_from_name(str(row.get("name") or "")) or "--")
        family = service.family_display(str(row.get("family") or "")) or "--"
        lines = [
            name,
            summary,
            f"family {family}   quant {quant}",
            f"{state.word}   {path}",
        ]
        if state.reason:
            lines.append(f"! {state.reason}")
        detail.update("\n".join(lines))

    def set_notes(self, notes: list[str]) -> None:
        body = self.query_one("#models-notes", Static)
        body.styles.text_wrap = "nowrap"
        body.styles.text_overflow = "ellipsis"
        width = self._width()
        body.update("\n".join(catalog.shorten_middle(note, width) for note in notes[:2]))

    def clear(self) -> None:
        self.show(None)
        self.set_notes([])
