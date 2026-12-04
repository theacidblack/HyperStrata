"""One row of a list: lead, title, meta, trailing."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static


class ListRow(Horizontal):
    DEFAULT_CSS = """
    ListRow {
        height: 1;
        width: 1fr;
    }
    ListRow .row-lead {
        width: 2;
        margin-right: 0;
    }
    ListRow .row-title {
        width: 1fr;
        color: $on-surface;
    }
    ListRow .row-meta {
        width: auto;
        margin-left: $space-2;
        color: $on-surface-variant;
    }
    ListRow .row-trailing {
        width: auto;
        margin-left: $space-2;
        text-style: bold;
    }
    ListRow.-selected {
        background: transparent;
        color: $primary;
        border: none;
    }
    ListRow.-selected .row-title,
    ListRow.-selected .row-meta,
    ListRow.-selected .row-trailing {
        color: $primary;
    }
    ListRow.-selected .row-title {
        text-style: bold;
    }
    """

    def __init__(
        self,
        title: str,
        lead: str = "",
        meta: str = "",
        trailing: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._lead = lead
        self._meta = meta
        self._trailing = trailing
        self.add_class("-row")

    def compose(self) -> ComposeResult:
        yield Static(self._lead, classes="row-lead")
        yield Static(self._title, classes="row-title")
        yield Static(self._meta, classes="row-meta")
        yield Static(self._trailing, classes="row-trailing")

    def update(
        self,
        title: str | None = None,
        meta: str | None = None,
        trailing: str | None = None,
    ) -> None:
        if title is not None:
            self.query_one(".row-title", Static).update(title)
        if meta is not None:
            self.query_one(".row-meta", Static).update(meta)
        if trailing is not None:
            self.query_one(".row-trailing", Static).update(trailing)
