"""Binary panel: the engine file and its modified time, with an ellipsis."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.widgets import Static

from strata_lab import catalog
from strata_lab.components import Panel
from ..facts.panel import FactRow, fit_value


class BinaryPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Binary", "Engine file on disk.", **kwargs)
        self.full_values: dict[str, str] = {}
        self.rendered_values: dict[str, str] = {}
        self._build: catalog.BuildInfo | None = None

    def compose(self) -> ComposeResult:
        yield from self.header()
        yield FactRow("File", "engine-file")
        yield FactRow("Modified", "engine-mtime")
        yield Static("", id="engine-note", classes="caption")

    def on_resize(self, event: events.Resize) -> None:
        self._render_values()

    def _width(self) -> int:
        width = self.content_size.width or self.size.width
        if width <= 0:
            width = 41
        return max(1, width - 16)

    def _row(self, row_id: str) -> Static:
        return self.query_one(f"#{row_id}", Static)

    def reload(self) -> None:
        self._build = catalog.load_build(getattr(self.app, "lab_paths", None))
        self._render_values()

    def _render_values(self) -> None:
        build = self._build
        if build is None:
            return
        if not build.exists:
            values = {"engine-file": "NO BUILD", "engine-mtime": "--"}
            note = ""
        else:
            values = {
                "engine-file": build.engine_path or "--",
                "engine-mtime": build.engine_mtime or "--",
            }
            note = "" if build.engine_exists else "binary missing"
        self.full_values = dict(values)
        width = self._width()
        self.rendered_values = {}
        for row_id, value in values.items():
            shown = fit_value(value, width)
            self.rendered_values[row_id] = shown
            try:
                self._row(row_id).update(shown)
            except Exception:  # noqa: BLE001 - first frame may precede the row
                pass
        try:
            self.query_one("#engine-note", Static).update(note)
        except Exception:  # noqa: BLE001
            pass


__all__ = ["BinaryPanel"]
