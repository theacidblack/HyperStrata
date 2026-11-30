"""Engine page: build facts and action labels.  Nothing runs."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from .. import catalog
from ..theme import tracked


class EnginePage(Vertical):
    PAGE_NAME = "Engine"

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Engine", classes="title")
            yield Static("Build and run status. Read-only.", classes="subtitle")
        with Horizontal(classes="card-grid -fill"):
            with Vertical(classes="card -fill"):
                yield Static(tracked("RUN"), classes="card-title")
                with Horizontal(classes="stat-grid"):
                    yield self._stat("LANE", "stat-lane")
                    yield self._stat("VRAM", "stat-vram")
                    yield self._stat("CONTEXT", "stat-context")
                    yield self._stat("KV", "stat-kv")
            with Vertical(classes="card -fill"):
                yield Static(tracked("BINARY"), classes="card-title")
                with Vertical(classes="rows-one"):
                    yield Static(tracked("FILE"), classes="row-label")
                    yield Static("--", id="engine-file", classes="row-value")
                    yield Static(tracked("MODIFIED"), classes="row-label")
                    yield Static("--", id="engine-mtime", classes="row-value")
                    yield Static("", id="engine-note", classes="caption")
        with Horizontal(classes="action-row"):
            yield Static("Start", classes="action-chip -filled")
            yield Static("Stop", classes="action-chip -outlined")
            yield Static("Build", classes="action-chip -filled")
        yield Static("not wired yet", classes="action-note")

    @staticmethod
    def _stat(label: str, value_id: str) -> Vertical:
        return Vertical(
            Static(tracked(label), classes="stat-label"),
            Static("--", id=value_id, classes="stat-value"),
            classes="stat",
        )

    def reload(self) -> None:
        lab = getattr(self.app, "lab_paths", None)
        build = catalog.load_build(lab)
        models, _ = catalog.load_models(lab)
        model = models[0] if models else None

        lane = catalog.lane_text(build.lane) if build.exists else ""
        self.query_one("#stat-lane", Static).update(lane or "not built")
        self.query_one("#stat-vram", Static).update("--")
        self.query_one("#stat-context", Static).update(model.context if model else "--")
        self.query_one("#stat-kv", Static).update(model.kv if model else "--")

        if not build.exists:
            self.query_one("#engine-file", Static).update("NO BUILD")
            self.query_one("#engine-mtime", Static).update("--")
            self.query_one("#engine-note", Static).update("")
            return

        file_text = catalog.shorten_middle(build.engine_path or "--")
        self.query_one("#engine-file", Static).update(file_text)
        self.query_one("#engine-mtime", Static).update(build.engine_mtime or "--")
        self.query_one("#engine-note", Static).update(
            "" if build.engine_exists else "binary missing"
        )
