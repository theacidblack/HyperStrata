"""Models page: a table because the data is tabular.  No scanning."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Static

from .. import catalog
from ..theme import ON_PRIMARY_CONTAINER, ON_SURFACE_VARIANT, PRIMARY, PRIMARY_CONTAINER, tracked


class ModelsPage(Vertical):
    PAGE_NAME = "Models"

    def compose(self) -> ComposeResult:
        with Horizontal(classes="page-head"):
            yield Static("Models", classes="title")
            yield Static("", id="models-status", classes="subtitle")
        yield DataTable(id="models-table", zebra_stripes=False)
        with Vertical(classes="empty-wrap", id="models-empty"):
            sentence = Text("Add", style=f"bold {PRIMARY}")
            sentence.append(" a model folder to list it here.", style=ON_SURFACE_VARIANT)
            yield Static(sentence, classes="empty-state")

    def reload(self) -> None:
        lab = getattr(self.app, "lab_paths", None)
        models, status = catalog.load_models(lab)
        table = self.query_one("#models-table", DataTable)
        empty = self.query_one("#models-empty", Vertical)
        self.query_one("#models-status", Static).update(status)

        table.clear(columns=True)
        table.show_header = bool(models)
        if not models:
            table.display = False
            empty.display = True
            return

        empty.display = False
        table.display = True
        table.add_column(tracked("NAME"), width=44)
        table.add_column(tracked("FAMILY"), width=11)
        table.add_column(tracked("QUANT"), width=12)
        table.add_column(tracked("SIZE"), width=11)
        for model in models:
            quant = model.quant or "--"
            chip = Text(f" {quant} ", style=f"bold {ON_PRIMARY_CONTAINER} on {PRIMARY_CONTAINER}")
            table.add_row(
                model.name,
                model.family or "--",
                chip,
                Text(model.size or "--", justify="right"),
            )
