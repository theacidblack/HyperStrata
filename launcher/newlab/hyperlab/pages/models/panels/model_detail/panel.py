"""The selected model's block, under the table, as the old page prints it.

One line of preset facts, then ``ready`` and the full path on its own row.  A
refused file states the reason instead of the path.  Nothing is truncated.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from hyperlab.components import KvRow
from hyperlab.services import models as service
from hyperlab.tokens import palette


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
    DetailPanel #models-notes {
        height: auto;
        width: 1fr;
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
        self._path_row = KvRow("ready", "", value_id="models-path")
        yield self._path_row
        yield Static("", id="models-notes")

    def show(self, row: dict | None, state: service.ModelState | None = None) -> None:
        summary = self.query_one("#models-summary", Static)
        detail = self.query_one("#models-detail", Static)
        path_value = self.query_one("#models-path", Static)
        if row is None:
            summary.update("")
            detail.update("")
            path_value.update("")
            return
        state = state or service.model_state(row)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        title = str(row.get("name") or row.get("title") or row.get("id") or "")
        if str(row.get("variant") or "") == "vision" or str(row.get("id") or "").endswith("-vision"):
            title += " +pics"
        family = service.family_display(str(row.get("family") or "")) or ""
        preset = str(row.get("preset") or "").strip()
        bits: list[str] = [family or "family unknown"]
        if preset:
            bits.append(f"preset {preset}")
        pictures = service.pictures_text(row)
        bits.append(pictures)
        context = str(row.get("ctx") or "").strip()
        bits.append(f"{context} ctx" if context else "ctx not set")
        bits.append(f"KV {row.get('kv') or 'q4_0'}")
        bits.append(f"{row.get('threads') or 'auto'} threads")
        line = Text(title)
        line.append("   ")
        line.append(" | ".join(bits), style=palette.colour(theme, "on-surface-variant"))
        summary.update(line)
        if state.word == "ready":
            detail.update("ready")
        else:
            detail.update(f"{state.word}: {state.reason or 'the file is not ready'}")
        if self._path_row is not None:
            try:
                self._path_row.query_one(".label", Static).update(state.word)
            except Exception:  # noqa: BLE001 - first frame
                pass
        path_value.update(str(row.get("gguf") or "no file"))

    def set_notes(self, notes: list[str]) -> None:
        body = self.query_one("#models-notes", Static)
        body.update("\n".join(str(note) for note in notes[:2]))

    def clear(self) -> None:
        self.show(None)
        self.set_notes([])


__all__ = ["DetailPanel"]
