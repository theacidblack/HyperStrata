"""The selected model's block, under the table, as the old page prints it.

One line of preset facts, then the file state in one sentence, the full path on
its own wrapping row, the action keys, and one legend for the two words the
list uses.  A refused file states the reason and the next key instead of the
path.  Nothing is truncated.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab.components import KvRow
from hyperlab.services import models as service
from hyperlab.tokens import palette

from ...state import file_word, state_sentence

LEGEND = "+pictures reads images; MTP is the model's own built-in draft head."


class DetailPanel(Vertical):
    DEFAULT_CSS = """
    DetailPanel {
        height: auto;
        width: 1fr;
        margin-top: $space-1;
        background: transparent;
    }
    DetailPanel #models-summary,
    DetailPanel #models-detail,
    DetailPanel #models-actions,
    DetailPanel #models-legend,
    DetailPanel #models-notes {
        height: auto;
        width: 1fr;
    }
    DetailPanel #models-detail,
    DetailPanel #models-actions,
    DetailPanel #models-legend,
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
        yield Static("", id="models-actions")
        yield Static(LEGEND, id="models-legend")
        yield Static("", id="models-notes")

    def show(self, row: dict | None, state: service.ModelState | None = None) -> None:
        summary = self.query_one("#models-summary", Static)
        detail = self.query_one("#models-detail", Static)
        actions = self.query_one("#models-actions", Static)
        legend = self.query_one("#models-legend", Static)
        path_value = self.query_one("#models-path", Static)
        if row is None:
            summary.update("")
            detail.update("")
            actions.update("")
            legend.display = False
            path_value.update("")
            self._path_row.display = False
            return
        self._path_row.display = True
        state = state or service.model_state(row)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        title = str(row.get("name") or row.get("title") or row.get("id") or "")
        if str(row.get("variant") or "") == "vision" or str(row.get("id") or "").endswith("-vision"):
            title += " +pictures"
        family = service.family_of_row(row)
        family_text = service.family_display(str(row.get("family") or "")) or ""
        preset = str(row.get("preset") or "").strip()
        bits: list[str] = [family_text or "family unknown"]
        if preset:
            bits.append(f"preset {preset}")
        if state.word == "ready":
            # A missing file has no pictures answer; the state sentence is the
            # only true fact about it.
            bits.append(service.pictures_text(row))
        draft = _draft_text(row, family)
        if draft:
            bits.append(draft)
        context = str(row.get("ctx") or "").strip()
        bits.append(f"{context} ctx" if context else "ctx not set")
        bits.append(f"KV {row.get('kv') or 'q4_0'}")
        bits.append(f"{row.get('threads') or 'auto'} threads")
        line = Text(title)
        line.append("   ")
        line.append(" | ".join(bits), style=palette.colour(theme, "on-surface-variant"))
        summary.update(line)
        detail.update(state_sentence(state))
        if state.word == "ready":
            actions.update("r run   enter edit   p file   d remove")
        else:
            actions.update("p file   d remove")
        legend.display = True
        if self._path_row is not None:
            try:
                self._path_row.query_one(".label", Static).update(file_word(state))
            except Exception:  # noqa: BLE001 - first frame
                pass
        path_value.update(str(row.get("gguf") or "no file"))

    def set_notes(self, notes: list[str]) -> None:
        body = self.query_one("#models-notes", Static)
        body.update("\n".join(str(note) for note in notes[:2]))

    def clear(self) -> None:
        self.show(None)
        self.set_notes([])


def _draft_text(row: dict, family) -> str:  # noqa: ANN001 - a service Family
    """MTP on or off for a family that has a draft head; '' for the others."""
    if family is None or "mtp" not in str(getattr(family, "draft", "") or ""):
        return ""
    try:
        return "MTP on" if int(row.get("nextn") or 0) > 0 else "MTP off"
    except (TypeError, ValueError):
        return ""


__all__ = ["DetailPanel", "LEGEND"]
