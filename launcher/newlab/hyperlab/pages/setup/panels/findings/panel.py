"""The scan findings: one row per file, family and raw arch, refusal reason."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.widgets import DataTable

from hyperlab.components import EmptyState, Panel
from hyperlab.tokens import palette
from ...scan import Finding


class FindingsPanel(Panel):
    def __init__(self, **kwargs) -> None:
        # The Result column already says supported or why not; a subtitle that
        # repeated it was a second sentence for the same fact.
        super().__init__("Findings", "", **kwargs)
        self.findings: list[Finding] = []
        self.cursor = 0

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield DataTable(id="setup-findings", cursor_type="row", zebra_stripes=False)
        # An empty list is a message, never a row the keys can act on.
        yield EmptyState("", id="setup-findings-empty")

    def on_mount(self) -> None:
        table = self.query_one("#setup-findings", DataTable)
        table.add_columns("FAMILY", "ARCH", "FILE", "RESULT")
        self.render_rows()

    def set_findings(self, findings: list[Finding]) -> None:
        # Keep the cursor on the same file across a background scan: the row
        # key is the path, not the index (V-MOD-18).
        keep = ""
        selected = self.selected()
        if selected is not None:
            keep = selected.path
        self.findings = findings
        self.cursor = next(
            (index for index, item in enumerate(findings) if item.path == keep),
            0,
        )
        self.render_rows()

    def render_rows(self) -> None:
        try:
            table = self.query_one("#setup-findings", DataTable)
        except Exception:  # noqa: BLE001 - a panel composes before it mounts
            return
        table.clear()
        try:
            theme = str(self.app.theme)
        except Exception:  # noqa: BLE001 - a panel may paint before mount
            theme = palette.DEFAULT_THEME
        for item in self.findings:
            if item.ok:
                result = Text(
                    "supported", style=palette.colour(theme, "ok")
                )
            else:
                result = Text(
                    item.reason, style=palette.colour(theme, "bad")
                )
            table.add_row(
                item.family_text or "--",
                item.arch or "--",
                item.name,
                result,
            )
        try:
            empty = self.query_one("#setup-findings-empty", EmptyState)
        except Exception:  # noqa: BLE001 - not composed yet
            empty = None
        table.display = bool(self.findings)
        if empty is not None:
            empty.display = not self.findings
            if not self.findings:
                empty.set_text(
                    "No scan yet. Press enter on a folder to read its model files.",
                    "",
                )
        if self.findings:
            table.move_cursor(row=max(0, min(self.cursor, len(self.findings) - 1)))

    def selected(self) -> Finding | None:
        if not self.findings:
            return None
        return self.findings[max(0, min(self.cursor, len(self.findings) - 1))]

    def move(self, delta: int) -> bool:
        if not self.findings:
            return False
        before = self.cursor
        self.cursor = max(0, min(len(self.findings) - 1, self.cursor + delta))
        if self.cursor != before:
            # The DataTable owns the visible cursor; without this the highlight
            # stays on the old row while the page's selection moves.
            self.render_rows()
            return True
        return False
