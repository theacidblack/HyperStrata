"""The Architecture body: PC/build context, the model list, the stack drawing.

The stack is drawn from the GGUF header, one row per step, so the page shows a
model's shape rather than a form of repeated values.  The model list is windowed
and shows its range, so h/l never switches to a model the user cannot see.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static
from rich.text import Text

from ...report import Section
from ...facts import Architecture
from hyperlab.tokens import palette

LIST_ROWS = 5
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
        super().__init__("Architecture", **kwargs)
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
            out.append(
                Text(
                    "  Models, O scans a folder. Every runnable file appears here.",
                    style=_role(self._theme_name(), "muted"),
                )
            )
            return Text("\n").join(out)

        for fact in arch.context_rows:
            out.extend(_field(fact.label, fact.value, room))
        out.append(Text(""))

        total = len(arch.siblings)
        if total:
            start, end = _window(len(arch.siblings), arch.selected_index, LIST_ROWS)
            header = f"MODELS  {start + 1}-{end} of {total}"
            if room >= 44:
                header += "   h/l switch"
            out.append(_heading(header, room, self._theme_name()))
            out.append(Text(""))
            for index in range(start, end):
                out.append(_model_row(arch, index, room, self._theme_name()))
            out.append(Text(""))

        if arch.title == "no model" and not arch.rows and not arch.stack and not arch.file_rows:
            if arch.empty_reason:
                out.extend(_paragraph("  ", arch.empty_reason, room))
            return Text("\n").join(out)

        out.append(Text("  > " + _fit_name(arch.title, room - 4), style=_role(self._theme_name(), "accent")))
        out.append(
            Text(
                "  " + _fit_path(arch.path or "no file", room - 2),
                style=_role(self._theme_name(), "muted"),
            )
        )
        if arch.running:
            out.extend(_paragraph("  ", arch.running, room))
        if arch.empty_reason:
            out.extend(_paragraph("  ", arch.empty_reason, room))
            return Text("\n").join(out)

        if arch.stack:
            out.append(Text(""))
            out.append(_heading("STACK", room, self._theme_name()))
            for step in arch.stack:
                label = step.repeat or step.label
                if step.detail:
                    out.extend(_wrap("  " + _fit(label, LABEL_WIDTH).ljust(LABEL_WIDTH) + "  ", step.detail, room))
                else:
                    out.append(Text("  " + label))

        if arch.rows:
            out.append(Text(""))
            out.append(_heading("MODEL", room, self._theme_name()))
            for fact in arch.rows:
                out.extend(_field(fact.label, fact.value, room))
        if arch.refused_note:
            out.extend(
                _paragraph(
                    "  REFUSED: ",
                    arch.refused_note,
                    room,
                    style=_role(self._theme_name(), "warn"),
                )
            )
        if arch.refused_action:
            out.extend(
                _paragraph(
                    "  do this: ",
                    arch.refused_action,
                    room,
                    style=_role(self._theme_name(), "warn"),
                )
            )
        if arch.file_rows:
            out.append(Text(""))
            out.append(_heading("FILE", room, self._theme_name()))
            for fact in arch.file_rows:
                out.extend(_field(fact.label, fact.value, room))
        if arch.launcher_rows:
            out.append(Text(""))
            out.append(_heading("LAUNCHER", room, self._theme_name()))
            for fact in arch.launcher_rows:
                out.extend(_field(fact.label, fact.value, room))
        return Text("\n").join(out)

    def reload(self) -> None:
        self._paint()


def _heading(label: str, room: int, theme: str) -> Text:
    """A report head: strong CAPS, then a quiet rule to the reading edge."""
    text = Text("  " + label, style="bold " + _role(theme, "text"))
    used = len(text.plain)
    rule = max(0, min(room - used - 2, 52))
    if rule:
        text.append("  " + "\u2500" * rule, style=_role(theme, "dim"))
    return text


def _role(theme: str, name: str) -> str:
    return palette.colour(theme, name)


def _window(total: int, selected: int, rows: int) -> tuple[int, int]:
    """The first and last index of the list window, selection kept inside."""
    rows = max(1, min(rows, total))
    selected = max(0, min(selected, total - 1))
    start = max(0, min(selected - rows // 2, total - rows))
    return start, start + rows


def _model_row(arch: Architecture, index: int, width: int, theme: str) -> Text:
    title, family = arch.siblings[index]
    marker = "  > " if index == arch.selected_index else "    "
    family_room = min(14, max(6, len(family) + 1)) if family else 0
    name_room = max(8, width - 4 - (family_room + 2 if family_room else 0))
    line = Text(marker + _fit_name(title, name_room).ljust(name_room))
    if marker.startswith("  >"):
        line.stylize(_role(theme, "accent"))
    if family_room:
        line.append(
            "  " + family[:family_room].ljust(family_room),
            style=_role(theme, "muted"),
        )
    return line


def _fit_name(text: str, width: int) -> str:
    """Tail ellipsis with a space, never a cut inside a word near the end."""
    text = str(text)
    if len(text) <= width:
        return text
    if width <= 4:
        return text[:width]
    head = width - 2
    cut = text[:head]
    space = cut.rfind(" ")
    if space >= head - 6:
        cut = cut[:space]
    return cut.rstrip() + " \u2026"


def _fit(text: str, width: int) -> str:
    """A label cut to the column: tail ellipsis, never a cut inside a word near the end.

    The field and step rows name their label with this; it is `_fit_name`'s rule, kept under the short
    name those rows read, so one rule fits every label on the page.
    """
    return _fit_name(text, width)


def _fit_path(text: str, width: int) -> str:
    """Middle ellipsis at a separator: keep the drive and the last segments."""
    text = str(text)
    if len(text) <= width:
        return text
    if width <= 6:
        return text[:width]
    keep = width - 3
    head_room = max(2, keep // 2)
    tail_room = keep - head_room
    head = text[:head_room]
    for sep in ("\\", "/"):
        cut = head.rfind(sep)
        if cut >= 2:
            head = head[: cut + 1]
            tail_room = keep - len(head)
            break
    return head + "..." + text[-tail_room:]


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


__all__ = ["ArchFactsPanel", "LABEL_WIDTH"]
