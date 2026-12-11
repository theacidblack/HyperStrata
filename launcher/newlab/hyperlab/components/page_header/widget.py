"""The one masthead every page wears.

A page used to start flat: a title, a subtitle and content.  This widget gives
the six pages one console identity: a page glyph, a numbered chip, a CAPS name,
a one-line purpose and a right-aligned role mark.  It is chrome, not a second
toolbar; it never holds data or a key.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from ... import keymap

#: glyph, code, one-line purpose and role mark.  The code is the tab number the
#: user already knows; Settings is the permanent last tab.
PAGE_META: dict[str, tuple[str, str, str, str]] = {
    "engine": ("◈", "01", "compile and install the engine", "LOCAL"),
    "models": ("▤", "02", "the model library", "LIBRARY"),
    "launchers": ("▶", "03", "saved runs and presets", "RUNS"),
    "server": ("●", "04", "endpoint and logs", "ENDPOINT"),
    "architecture": ("◇", "05", "model shape and lane", "SPEC"),
    "logs": ("≡", "LOG", "run and build archive", "ARCHIVE"),
    "settings": ("⚙", "06", "lab configuration", "CONFIG"),
}


class PageHeader(Vertical):
    """One masthead: glyph, chip, title, purpose, role mark."""

    DEFAULT_CSS = """
    PageHeader {
        height: 1;
        width: 1fr;
        padding: 0 1;
        margin-bottom: 0;
        background: $surface-raise;
        overflow: hidden;
    }
    PageHeader .masthead-line {
        height: 1;
        width: 1fr;
    }
    PageHeader .masthead-glyph {
        width: 2;
        color: $primary;
        text-style: bold;
    }
    PageHeader .masthead-number {
        width: 4;
        color: $primary;
        background: $surface-raise-2;
        text-style: bold;
    }
    PageHeader .masthead-title {
        width: auto;
        color: $on-surface;
        text-style: bold;
        margin-right: 2;
    }
    PageHeader .masthead-pitch {
        width: 1fr;
        color: $on-surface-variant;
        text-wrap: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    PageHeader .masthead-detail {
        width: auto;
        color: $primary;
        text-style: bold;
    }
    """

    def __init__(self, page_key: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.page_key = page_key
        self._detail_text = PAGE_META.get(page_key, ("", "", "", ""))[3]
        self._detail: Static | None = None
        self.add_class("page-masthead")

    def compose(self) -> ComposeResult:
        glyph, code, pitch, detail = PAGE_META.get(
            self.page_key, ("◆", "SYS", "", "")
        )
        title = keymap.SCREEN_TITLES.get(self.page_key, self.page_key).upper()
        with Horizontal(classes="masthead-line"):
            yield Static(glyph, classes="masthead-glyph")
            yield Static(code, classes="masthead-number")
            yield Static(title, classes="masthead-title")
            yield Static(pitch, classes="masthead-pitch")
            self._detail = Static(detail, classes="masthead-detail")
            yield self._detail

    def set_detail(self, text: str) -> None:
        """Set the right-aligned role mark without rebuilding the masthead."""
        self._detail_text = str(text)
        if self._detail is not None:
            self._detail.update(self._detail_text)


__all__ = ["PAGE_META", "PageHeader"]
