"""The intro canvas both load views paint.

One product mark, one line for what is happening, one indicator and one short
log of the stages the service reported.  The indicator moves because the wait
is alive; a percentage appears only when the engine printed one, so the canvas
never invents progress.

Everything here is pure: a width, a height and the current state go in, one
``rich.text.Text`` comes out.  No timer, no disk and no app reference lives in
this module.
"""

from __future__ import annotations

from typing import Callable, Sequence

from rich.cells import cell_len
from rich.text import Text

from hyperlab import brand
from hyperlab.tokens import spacing
from .load_stages import StageMark

# The intro is the one animated screen.  Twelve frames a second is enough for a
# spinner and a marching bar; the data behind it refreshes far slower.
ANIM_SECONDS = 1.0 / 12.0
# Snapshot and log reads are slower than the animation and never run per frame.
DATA_SECONDS = 0.3

# The moving fill and the idle track; the words around them carry the meaning.
_FILL = "="
_TRACK = "-"
_BAR_MIN = 8

_BLOCK = "\u2588"

# The same five-row marker the boot card draws, duplicated here because one
# page never imports another.  Only the letters of the product name are needed.
_FONT: dict[str, tuple[str, ...]] = {
    "H": ("#   #", "#   #", "#####", "#   #", "#   #"),
    "Y": ("#   #", "#   #", " # # ", "  #  ", "  #  "),
    "P": ("#### ", "#   #", "#### ", "#    ", "#    "),
    "E": ("#####", "#    ", "#### ", "#    ", "#####"),
    "R": ("#### ", "#   #", "#### ", "#  # ", "#   #"),
    "S": ("#####", "#    ", "#####", "    #", "#####"),
    "T": ("#####", "  #  ", "  #  ", "  #  ", "  #  "),
    "A": (" ### ", "#   #", "#####", "#   #", "#   #"),
}

Role = Callable[[str], str]


def block_rows(word: str) -> list[str]:
    rows: list[str] = []
    for row in range(5):
        pieces = [_FONT.get(ch.upper(), ("     ",) * 5)[row] for ch in word]
        rows.append(" ".join(pieces).replace("#", _BLOCK))
    return rows


def fit_end(text: str, width: int) -> str:
    text = str(text)
    if width <= 0 or cell_len(text) <= width:
        return text
    if width == 1:
        return "\u2026"
    out: list[str] = []
    used = 0
    for ch in text:
        step = cell_len(ch)
        if used + step > width - 1:
            break
        out.append(ch)
        used += step
    return "".join(out) + "\u2026"


def fit_middle(text: str, width: int) -> str:
    """Keep both ends of a long name; one ellipsis in the middle."""
    text = str(text)
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    if width == 1:
        return "\u2026"
    left_width = (width - 1) // 2
    right_width = width - 1 - left_width
    head: list[str] = []
    used = 0
    for ch in text:
        step = cell_len(ch)
        if used + step > left_width:
            break
        head.append(ch)
        used += step
    tail: list[str] = []
    used = 0
    for ch in reversed(text):
        step = cell_len(ch)
        if used + step > right_width:
            break
        tail.append(ch)
        used += step
    return "".join(head) + "\u2026" + "".join(reversed(tail))


def rail(width: int, tick: int) -> str:
    """One calm edge: two corner traces walking toward each other."""
    width = max(6, int(width))
    left = ("\u25e2", "\u259a", "\u25e3", "\u259e")[int(tick) % 4]
    right = ("\u25e3", "\u259e", "\u25e2", "\u259a")[int(tick) % 4]
    inner = max(2, width - 2)
    step = int(tick) % max(1, inner)
    cells = ["\u2500"] * inner
    cells[step] = "\u25c6"
    cells[inner - 1 - step] = "\u25c7"
    return left + "".join(cells) + right


def roll_text(text: str, width: int, tick: int) -> str:
    """A long status rolls slowly; a short one is returned untouched."""
    text = str(text)
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    gap = "   \u00b7   "
    tape = text + gap
    offset = (int(tick) // 4) % max(1, cell_len(tape))
    twice = tape + tape
    return twice[offset : offset + width]


def percent_bar(percent: int, width: int) -> str:
    value = max(0, min(100, int(percent)))
    width = max(_BAR_MIN, int(width))
    filled = round(width * value / 100)
    return "[" + _FILL * filled + _TRACK * (width - filled) + "]"


def march(tick: int, width: int) -> str:
    """An indeterminate fill that travels; never a number, never a percentage."""
    width = max(_BAR_MIN, int(width))
    slot = max(2, width // 4)
    span = width + slot
    position = (int(tick) * 2) % span
    cells = [_TRACK] * width
    for offset in range(slot):
        index = position - offset
        if 0 <= index < width:
            cells[index] = _FILL
    return "[" + "".join(cells) + "]"


def _indicator(
    percent: int | None, tick: int, width: int, elapsed: str, role: Role
) -> Text:
    track = percent_bar(percent, width) if percent is not None else march(tick, width)
    line = Text(track, style=f"bold {role('accent')}")
    if percent is not None:
        line.append(f" {percent}%", style=role("text-soft"))
    if elapsed:
        line.append("   " + elapsed, style=role("muted"))
    return line


def _window(width: int) -> int:
    """The usable text width between the screen edge and a calm gutter."""
    return max(1, width - spacing.SPACE_2 * 2)


def hero_text(
    width: int,
    height: int,
    *,
    title: str,
    word: str,
    detail: str,
    percent: int | None,
    tick: int,
    elapsed: str,
    role: Role,
    compact: bool = False,
) -> Text:
    """The top block: mark, one big line, the current detail and the indicator."""
    usable = _window(width)
    heading = f"{word.capitalize()}  {fit_middle(title, max(4, usable - len(word) - 2))}"
    caption = roll_text(detail, usable, tick) if cell_len(detail) > usable else detail
    bar_width = max(_BAR_MIN, min(usable - 1, usable // 2))

    if compact:
        art = [brand.PRODUCT]
    else:
        art = block_rows(brand.PRODUCT)

    body: list[Text] = []
    body.append(Text(rail(usable, tick), style=role("dim")))
    for row in art:
        body.append(Text(row, style=f"bold {role('accent')}"))
    body.append(Text(""))
    body.append(Text(heading, style=f"bold {role('text')}"))
    body.append(Text(caption, style=role("muted")))
    body.append(Text(""))
    body.append(_indicator(percent, tick, bar_width, elapsed, role))
    body.append(Text(rail(usable, tick + 3), style=role("dim")))

    top = max(0, (max(1, height) - len(body)) // 2)
    canvas = Text()
    for _ in range(top):
        canvas.append("\n")
    for index, line in enumerate(body):
        if index:
            canvas.append("\n")
        pad = max(0, (width - cell_len(line.plain)) // 2)
        if pad:
            canvas.append(" " * pad)
        canvas.append_text(line)
    return canvas


def log_text(
    width: int,
    rows: int,
    stages: Sequence[StageMark],
    *,
    role: Role,
    header_label: str = "stages",
    empty: str = "waiting for the first engine line",
    footer_hint: str = "",
) -> Text:
    """The concise stage log: one reached step per row, oldest first.

    The row count is fixed for a terminal height, so the block never changes
    height while a run progresses and the hero above it never jumps.
    """
    rows = max(1, int(rows))
    usable = max(1, _window(width) - spacing.SPACE_2)
    indent = " " * spacing.SPACE_2

    header = Text(indent)
    header.append(" ".join(header_label.upper()), style=role("muted"))

    entries = list(stages)[-(rows - 1):] if rows > 1 else []
    slots: list[Text] = []
    if entries:
        for mark in entries:
            line = Text(indent, style=role("muted"))
            glyph = ">" if mark.current else "+"
            style = f"bold {role('accent')}" if mark.current else role("muted")
            line.append(glyph, style=style)
            stamp = mark.time_text()
            if stamp:
                line.append(f" {stamp:>5}", style=role("muted"))
            line.append("  ")
            line.append(
                fit_end(mark.label, max(1, usable - 8)),
                style=role("text-soft") if mark.current else role("text"),
            )
            slots.append(line)
    else:
        slots.append(Text(indent + fit_end(empty, usable), style=role("muted")))
    if footer_hint and len(slots) < rows - 1:
        slots.append(Text(indent + fit_end(footer_hint, usable), style=role("muted")))
    while len(slots) < rows - 1:
        slots.append(Text(""))

    canvas = Text()
    for index, line in enumerate([header, *slots]):
        if index:
            canvas.append("\n")
        canvas.append_text(line)
    return canvas


def log_rows_height(height: int) -> int:
    """How many log rows a terminal height affords, header included."""
    if height < 30:
        return 3
    if height < 48:
        return 5
    return 7


__all__ = [
    "ANIM_SECONDS",
    "DATA_SECONDS",
    "block_rows",
    "fit_end",
    "fit_middle",
    "hero_text",
    "log_rows_height",
    "log_text",
    "march",
    "percent_bar",
]
