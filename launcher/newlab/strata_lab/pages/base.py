"""Base class shared by every lab page: panels, reload, status."""

from __future__ import annotations

from textual.containers import Vertical

from strata_lab.components import Panel


class LabPage(Vertical):
    PAGE_NAME = "Page"

    @property
    def status(self) -> str:
        return self.PAGE_NAME.upper()

    def reload(self) -> None:
        """Reload every panel this page owns. Panels read their own data."""
        for panel in self.query(Panel):
            panel.reload()
