"""A CAPS section header for the text report: no border, no box.

One header line, one blank line above it and one blank line below it.  The
rows under it are plain :class:`KvRow` widgets; the header and the rows share
the ``section``, ``section-head``, ``kv``, ``label``, ``value`` and ``note``
class names the pages use.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static


class Section(Vertical):
    """One CAPS header and the rows under it.  Short sections stay short."""

    DEFAULT_CSS = """
    Section {
        height: auto;
        width: 1fr;
        margin-top: $space-1;
        padding: 0;
        background: transparent;
        /* A section is an editorial block, not a second window: one rule above
           the CAPS label, no heavy box around every group of rows. */
        border: none;
        border-top: solid $surface-line-dim;
    }
    Section .section-head {
        height: 1;
        width: 1fr;
        margin-bottom: 0;
        color: $primary;
        text-style: bold;
    }
    """

    def __init__(self, title: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.title = title
        self.add_class("section")

    def header(self) -> Static:
        return Static(str(self.title).upper(), classes="section-head")

    def compose(self) -> ComposeResult:
        yield self.header()


__all__ = ["Section"]
