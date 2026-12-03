"""FROM THE FILE / SHAPE / FILE / LAUNCHER, as the old Architecture page.

One text report, two cells of gutter, a 12-cell label column and a value at
cell 16.  Long values wrap under the value column; nothing is truncated.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static
from rich.text import Text

from ...report import Section
from ...facts import Architecture
from hyperlab.tokens import palette

LABELS = (
    "family",
    "file arch",
    "layers",
    "width",
    "experts",
    "ffn",
    "heads",
    "native ctx",
    "vocab",
    "template",
    "KV cache",
    "extra flags",
)

LABEL_WIDTH = 12
VALUE_COLUMN = 16


class ArchFactsPanel(Section):
    DEFAULT_CSS = """
    ArchFactsPanel #arch-body {
        height: auto;
        width: 1fr;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("From the file", **kwargs)
        self.architecture: Architecture | None = None
        self.position = ""

    def compose(self) -> ComposeResult:
        yield Static("", id="arch-body")

    def set_architecture(self, architecture: Architecture, position: str = "") -> None:
        self.architecture = architecture
        self.position = position
        self._paint()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self._paint()

    def _width(self) -> int:
        try:
            width = int(self.content_size.width)
        except Exception:  # noqa: BLE001 - not mounted
            width = 0
        return max(40, width or 80)

    def _theme_name(self) -> str:
        try:
            return str(self.app.theme)
        except Exception:  # noqa: BLE001 - a detached panel still paints
            from hyperlab.tokens import palette

            return palette.DEFAULT_THEME

    def _paint(self) -> None:
        try:
            body = self.query_one("#arch-body", Static)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        body.update(self.build_text())

    def build_text(self, width: int | None = None) -> Text:
        room = max(40, width or self._width())
        arch = self.architecture
        out: list[Text] = []
        if arch is None:
            out.append(Text("  No model yet."))
            out.append(Text("  Models, O scans a folder. Every runnable file appears here.", style="dim"))
            return Text("\n").join(out)

        # The plain lines first: this PC, this build, this lane, then the words.
        for fact in arch.context_rows:
            out.extend(_field(fact.label, fact.value, room))
        if arch.legend:
            out.append(Text(""))
            out.extend(_paragraph("  ", arch.legend, room, style="dim"))
        out.append(Text(""))

        # The one list: the selected model, filled, then its path.
        no_model = (
            not arch.rows
            and not arch.file_rows
            and str(arch.path or "").strip() in ("", "-", "no file")
        )
        if not no_model:
            page = f"  {self.position}" if self.position else ""
            name_room = max(8, room - 6 - len(page))
            line = Text("  > " + _fit(arch.title, name_room).ljust(name_room))
            line.append(page)
            out.append(_fill(line, room, self._theme_name()))
            out.append(Text("  " + _fit_tail(arch.path or "no file", room - 2), style="dim"))
            if arch.running:
                out.extend(_paragraph("  ", arch.running, room))
            out.append(Text(""))
        if arch.empty_reason:
            out.extend(_paragraph("  ", arch.empty_reason, room))
            return Text("\n").join(out)

        # One blank line above a section head, none below it.
        out.append(Text("  FROM THE FILE", style="bold"))
        for fact in arch.rows:
            out.extend(_field(fact.label, fact.value, room))
        if arch.refused_note:
            out.extend(
                _paragraph(
                    "  REFUSED: ",
                    arch.refused_note,
                    room,
                    style=palette.colour(self._theme_name(), "warn"),
                )
            )
        if arch.refused_action:
            out.extend(
                _paragraph(
                    "  do this: ",
                    arch.refused_action,
                    room,
                    style=palette.colour(self._theme_name(), "warn"),
                )
            )
        if arch.shape:
            out.append(Text(""))
            out.append(Text("  SHAPE", style="bold"))
            for shaped in arch.shape:
                out.extend(_wrap("  ", shaped, room))
        if arch.file_rows:
            out.append(Text(""))
            out.append(Text("  FILE", style="bold"))
            for fact in arch.file_rows:
                out.extend(_field(fact.label, fact.value, room))
        if arch.launcher_rows:
            out.append(Text(""))
            out.append(Text("  LAUNCHER", style="bold"))
            for fact in arch.launcher_rows:
                out.extend(_field(fact.label, fact.value, room))
        return Text("\n").join(out)

    def reload(self) -> None:
        self._paint()


def _fit(text: str, width: int) -> str:
    text = str(text)
    if len(text) <= width:
        return text
    return text[: max(0, width - 1)] + "\u2026"


def _fill(line: Text, width: int, theme: str | None = None) -> Text:
    """The selected model row: accent text on the selection fill, no white bar."""
    from hyperlab.tokens import palette

    name = theme or palette.DEFAULT_THEME
    style = (
        f"bold {palette.colour(name, 'accent')} "
        f"on {palette.colour(name, 'sel-bg')}"
    )
    return Text(line.plain.ljust(width), style=style)


def _fit_tail(text: str, width: int) -> str:
    text = str(text)
    if len(text) <= width:
        return text
    if width <= 4:
        return text[-width:]
    return "\u2026" + text[-(width - 1):]


def _pack(value: str, room: int) -> list[str]:
    """Greedy word wrap; a word longer than the column is cut, never run over."""
    room = max(1, int(room))
    lines: list[str] = []
    current = ""
    for word in str(value).split(" "):
        if not word:
            continue
        while len(word) > room:
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:room])
            word = word[room:]
        candidate = word if not current else current + " " + word
        if len(candidate) <= room:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    lines.append(current)
    return lines


def _paragraph(prefix: str, value: str, width: int, style: str = "") -> list[Text]:
    """Wrap a sentence under its first word, with no value-column indent."""
    room = max(1, width - len(prefix))
    out: list[Text] = []
    for index, part in enumerate(_pack(value, room)):
        line = Text(prefix if index == 0 else " " * len(prefix))
        line.append(part.rstrip(), style=style or None)
        out.append(line)
    return out


def _field(label: str, value: str, width: int) -> list[Text]:
    if not str(value or "").strip():
        # A row with no value and no note is hidden, never a blank line.
        return []
    prefix = "  " + _fit(label, LABEL_WIDTH).ljust(LABEL_WIDTH) + "  "
    return _wrap(prefix, value, width)


def _wrap(prefix: str, value: str, width: int, style: str = "") -> list[Text]:
    """Wrap a value at the value column; nothing is cut and nothing runs over."""
    indent = " " * VALUE_COLUMN
    room = max(1, width - VALUE_COLUMN)
    out: list[Text] = []
    for index, part in enumerate(_pack(value, room)):
        line = Text(prefix if index == 0 else indent)
        line.append(part, style=style or None)
        out.append(line)
    return out


__all__ = ["ArchFactsPanel"]
