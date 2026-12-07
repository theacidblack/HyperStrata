"""The selected model's block, under the table.

It holds only what the table cannot: the settings this launcher will run with,
the file's own path, and - when there is news - one sentence about a file that
is missing or refused.  It does not repeat the row's name, its family or the
word ``file ok``.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab.components import KvRow
from hyperlab.services import models as service
from hyperlab.tokens import palette

from ...state import state_sentence


class DetailPanel(Vertical):
    DEFAULT_CSS = """
    DetailPanel {
        height: auto;
        width: 1fr;
        min-width: 0;
        margin-top: $space-1;
        padding-left: 1;
        background: transparent;
    }
    DetailPanel #models-summary,
    DetailPanel #models-detail,
    DetailPanel #models-notes {
        height: auto;
        width: 1fr;
        min-width: 0;
    }
    DetailPanel #models-detail,
    DetailPanel #models-notes {
        color: $on-surface-variant;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.add_class("detail")
        self._path_row: KvRow | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="models-summary")
        yield Static("", id="models-detail")
        self._path_row = KvRow("file", "", value_id="models-path")
        yield self._path_row
        yield Static("", id="models-notes")

    def show(self, row: dict | None, state: service.ModelState | None = None) -> None:
        summary = self.query_one("#models-summary", Static)
        detail = self.query_one("#models-detail", Static)
        path_value = self.query_one("#models-path", Static)
        if row is None:
            summary.update("")
            detail.update("")
            detail.display = False
            path_value.update("")
            self._path_row.display = False
            return
        self._path_row.display = True
        state = state or service.model_state(row)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        summary.update(self._facts(row, theme, state))
        sentence = state_sentence(state)
        detail.update(sentence)
        detail.display = bool(sentence)
        path_value.update(str(row.get("gguf") or "no file"))

    def _facts(self, row: dict, theme: str, state: service.ModelState) -> Text:
        """One line of run facts the table does not carry.

        The context is a table column now, so it is not repeated here.
        """
        bits: list[str] = []
        bits.append(f"kv {row.get('kv') or 'q4_0'}")
        draft = _draft_text(row)
        if draft:
            bits.append(draft)
        threads = str(row.get("threads") or "").strip()
        if threads and threads not in ("auto", "-"):
            bits.append(f"threads {threads}")
        # A missing file has no pictures answer; its sentence is the only true
        # fact about it, and it is drawn on the line below.
        if state.word == "ready":
            pictures = service.pictures_text(row)
            if pictures:
                bits.append(pictures)
        return Text("   ".join(bits), style=palette.colour(theme, "on-surface-variant"))

    def set_notes(self, notes: list[str]) -> None:
        body = self.query_one("#models-notes", Static)
        body.update("\n".join(str(note) for note in notes[:2]))

    def clear(self) -> None:
        self.show(None)
        self.set_notes([])


def _draft_text(row: dict) -> str:
    """The drafter this launcher will use, or '' when it uses none."""
    if service.is_on(row, "draft") or service.is_on(row, "mtp"):
        return "draft MTP"
    if service.is_on(row, "ngram"):
        return "draft n-gram"
    if str(row.get("draft_model") or ""):
        return "draft file"
    return ""


__all__ = ["DetailPanel"]
