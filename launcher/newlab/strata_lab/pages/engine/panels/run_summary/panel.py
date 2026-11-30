"""Run summary panel: lane, VRAM, context, KV."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal

from strata_lab import catalog
from strata_lab.components import Panel, Stat


class RunSummaryPanel(Panel):
    def __init__(self, **kwargs) -> None:
        super().__init__("Run", "Build and run status.", **kwargs)

    def compose(self) -> ComposeResult:
        yield from self.header()
        with Horizontal(classes="stat-grid"):
            yield Stat("Lane", id="stat-lane")
            yield Stat("VRAM", id="stat-vram")
            yield Stat("Context", id="stat-context")
            yield Stat("KV", id="stat-kv")

    def reload(self) -> None:
        lab = getattr(self.app, "lab_paths", None)
        build = catalog.load_build(lab)
        models, _ = catalog.load_models(lab)
        model = models[0] if models else None

        lane = catalog.lane_text(build.lane) if build.exists else ""
        self.query_one("#stat-lane", Stat).set_value(lane or "not built")
        self.query_one("#stat-vram", Stat).set_value("--")
        self.query_one("#stat-context", Stat).set_value(model.context if model else "--")
        self.query_one("#stat-kv", Stat).set_value(model.kv if model else "--")
