"""The launcher list: one row per launcher, one glyph state, one cursor bar.

The list keeps its own window.  The page owns the keys; this panel only paints
the rows it was given, so a resize or a new set of states never moves the
cursor by itself.  The row is identified by its launcher title; the GGUF file
lives in the detail block, never as a second copy of the name.
"""

from __future__ import annotations

import textwrap

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Static
from rich.text import Text

from hyperlab.components import EmptyState
from hyperlab.tokens import palette

from ...rows import LauncherRow, short_context, state_marks

NO_ROWS = (
    "no launcher yet\n"
    "press n to add a model file as a launcher\n"
    "press o to refresh; ctrl+r restores a shipped default\n"
    "to add a model folder, press o on Models"
)

STATE_WIDTH = 12
CTX_WIDTH = 8
PICS_WIDTH = 6
MARKER_WIDTH = 4
# The context column appears only when the list is genuinely wide.  Below this
# the row keeps its name and state, and the detail block still carries the
# context, so nothing is ever clipped to make room for a duplicate.
CTX_MIN_WIDTH = 72
# The body rows above the first launcher: the CAPS line and the column head.
LEAD_ROWS = 2
SECTION_LABEL = "LAUNCHERS"
COLUMN_LABEL = "LAUNCHER"
EMPTY_MARKER = "    "
CURSOR_MARKER = "\u258c   "
RUNNING_MARKER = "  * "


def _display_state(row: LauncherRow) -> str:
    """The state cell: one glyph and one word, never a bare colour."""
    glyph, word, _role = state_marks(row)
    return f"{glyph} {word}"


def _display_title(row: LauncherRow) -> str:
    """The launcher's own name; the GGUF file belongs to the detail block."""
    return row.title


def _pics_text(row: LauncherRow) -> str:
    """Pictures: on, off, or -- when no projector is paired."""
    model = row.model or {}
    if not str(model.get("mmproj") or ""):
        return "--"
    on = model.get("vision")
    if isinstance(on, str):
        on = on.strip().lower() in ("on", "true", "1", "yes")
    return "on" if on else "off"


def _fit_end(text: str, width: int) -> str:
    """Tail ellipsis, backed up to a word boundary that sits within 6 cells."""
    text = str(text)
    if len(text) <= width:
        return text
    if width <= 1:
        return "\u2026"[: max(0, width)]
    cut = text[: width - 1]
    boundary = max(cut.rfind(" "), cut.rfind("-"), cut.rfind("_"))
    if boundary > 0 and boundary >= len(cut) - 6:
        cut = cut[:boundary]
    return cut + "\u2026"


def _wrap(text: str, width: int) -> list[str]:
    """Wrap one sentence at a cell width; never returns an empty list."""
    return textwrap.wrap(
        str(text),
        width=max(1, int(width)),
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


class LauncherListPanel(Vertical):
    """One list.  A click selects a row; a double click is Enter."""

    class RowPicked(Message):
        """A row was clicked. ``activated`` is true for a double click."""

        def __init__(self, index: int, activated: bool = False) -> None:
            super().__init__()
            self.index = int(index)
            self.activated = bool(activated)

    DEFAULT_CSS = """
    LauncherListPanel {
        height: 1fr;
        min-height: 0;
        width: 1fr;
    }
    LauncherListPanel #launcher-table {
        height: auto;
        width: 1fr;
    }
    LauncherListPanel #launcher-empty {
        height: 1fr;
        min-height: 3;
    }
    LauncherListPanel EmptyState {
        width: 1fr;
        height: auto;
        min-height: 3;
    }
    """

    def __init__(self) -> None:
        super().__init__(classes="launcher-list")
        self.rows: list[LauncherRow] = []
        self.selected = 0
        self.note = ""
        # What the last frame painted.  A one-second tick that changed nothing
        # must not rebuild the whole text block.
        self._painted: tuple | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="empty-wrap", id="launcher-empty"):
            yield EmptyState(NO_ROWS, id="launcher-empty-state")
        yield Static("", id="launcher-table")

    # --- data ----------------------------------------------------------
    def set_rows(
        self, rows: list[LauncherRow], selected: int = 0, note: str = ""
    ) -> None:
        self.rows = list(rows)
        self.selected = max(0, min(int(selected), max(0, len(self.rows) - 1)))
        self.note = str(note or "")
        self.refresh_view()

    def current(self) -> LauncherRow | None:
        if not self.rows or not 0 <= self.selected < len(self.rows):
            return None
        return self.rows[self.selected]

    # --- geometry ------------------------------------------------------
    def geometry(self) -> tuple[int, int]:
        """Content width and the body rows the panel can paint."""
        width = self.size.width or 40
        height = self.size.height or 9
        return max(20, width), max(1, height - 1)

    @property
    def page_size(self) -> int:
        width, body = self.geometry()
        return self._layout(width, body)[0]

    def _needs_reason(self) -> bool:
        """The footer only speaks when the selected row cannot run as it is."""
        row = self.current()
        if row is None:
            return False
        _glyph, word, _role = state_marks(row)
        return word not in ("running", "ready")

    def _layout(self, width: int, body: int) -> tuple[int, list[str]]:
        """Rows the list can show, and the wrapped reason under them.

        The reason sits directly below the last row and wraps instead of being
        cut, so the one sentence that explains a blocked row is never hidden at
        the bottom of a tall panel or clipped at a narrow one.
        """
        reason = self.reason_lines(self.current(), width) if self._needs_reason() else []
        # Keep at least one launcher row; the two head rows are fixed.
        room_for_reason = max(0, body - 3)
        reason = reason[:room_for_reason]
        return max(1, body - 2 - len(reason)), reason

    # --- painting ------------------------------------------------------
    def _longest_label(self) -> int:
        return max((len(_display_title(row)) for row in self.rows), default=0)

    def _show_ctx(self, width: int) -> bool:
        return width >= CTX_MIN_WIDTH

    def _title_width(self, width: int) -> int:
        # The title is the row's identity: it takes every column the fixed
        # fields leave.  It ends in one ellipsis, never a cut inside a word.
        extra = 2 + PICS_WIDTH
        if self._show_ctx(width):
            extra += 2 + CTX_WIDTH
        room = max(8, width - MARKER_WIDTH - 2 - STATE_WIDTH - extra)
        # The state word is the one field that is never cut.  A long title may
        # borrow the PICS (then CTX) columns before it may push STATE off.
        keep_state = max(8, width - MARKER_WIDTH - 2 - STATE_WIDTH)
        wanted = max(8, self._longest_label())
        if wanted <= room:
            return wanted
        return min(wanted, keep_state)

    def _section_line(self, width: int, window: str = "") -> str:
        note = f"  {self.note}" if self.note else ""
        line = f"  {SECTION_LABEL}" + note
        if window:
            trial = f"{line}  {window}"
            if len(trial) <= width:
                return trial
            line = f"  {SECTION_LABEL}  {window}"
        return line[:width]

    def _header(self, width: int) -> str:
        title_width = self._title_width(width)
        line = (
            EMPTY_MARKER
            + COLUMN_LABEL.ljust(title_width)
            + "  "
            + "STATE".ljust(STATE_WIDTH)
        )
        line += "  " + "PICS".ljust(PICS_WIDTH)
        if self._show_ctx(width):
            line += "  " + "CTX".ljust(CTX_WIDTH)
        return line[:width]

    def _ctx_text(self, row: LauncherRow) -> str:
        """The run context, short enough for one cell group (131k)."""
        raw = str((row.model or {}).get("ctx") or "").strip()
        return short_context(raw) if raw else "-"

    def _row_text(self, row: LauncherRow, width: int, selected: bool = False) -> str:
        title_width = self._title_width(width)
        title = _fit_end(_display_title(row), title_width)
        state = _fit_end(_display_state(row), STATE_WIDTH)
        if selected:
            marker = CURSOR_MARKER
        elif row.running:
            marker = RUNNING_MARKER
        else:
            marker = EMPTY_MARKER
        line = marker + title.ljust(title_width) + "  " + state.ljust(STATE_WIDTH)
        line += "  " + _pics_text(row).ljust(PICS_WIDTH)
        if self._show_ctx(width):
            line += "  " + _fit_end(self._ctx_text(row), CTX_WIDTH).ljust(CTX_WIDTH)
        return line[:width]

    # --- the mouse -----------------------------------------------------
    def index_at(self, local_y: int) -> int | None:
        """The launcher row at one panel-local line, or None above the list."""
        if not self.rows:
            return None
        width, body = self.geometry()
        room = self._layout(width, body)[0]
        start = self.window_start(room)
        offset = int(local_y) - LEAD_ROWS
        if offset < 0 or offset >= room:
            return None
        index = start + offset
        if 0 <= index < len(self.rows):
            return index
        return None

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual mouse event
        index = self.index_at(int(event.y))
        if index is None:
            return
        chain = int(getattr(event, "chain", 1) or 1)
        self.post_message(self.RowPicked(index, chain >= 2))
        event.stop()

    def build_lines(self, width: int | None = None, body: int | None = None) -> list[str]:
        if width is None or body is None:
            measured_width, measured_body = self.geometry()
            width = width or measured_width
            body = body or measured_body
        width = max(20, width)
        body = max(1, body)

        if not self.rows:
            return ["No models yet."][:body]

        room, reason_lines = self._layout(width, body)
        start = self.window_start(room)
        shown = self.rows[start : start + room]
        window = (
            f"rows {start + 1}-{start + len(shown)} of {len(self.rows)}"
            if self.rows and len(shown) < len(self.rows)
            else ""
        )

        lines = [self._section_line(width, window), self._header(width)]
        for offset, row in enumerate(shown):
            index = start + offset
            lines.append(self._row_text(row, width, index == self.selected))
        lines.extend(reason_lines)
        while len(lines) < body:
            lines.append("")
        return lines[:body]

    def window_start(self, room: int) -> int:
        if not self.rows:
            return 0
        count = len(self.rows)
        start = max(0, min(self.selected, count - 1))
        if start >= room:
            start = start - room + 1
        start = max(0, min(start, max(0, count - room)))
        return start

    def reason_lines(self, row: LauncherRow | None, width: int) -> list[str]:
        """The selected row's reason, wrapped whole under the list.

        The state word is already in the row, so the note carries only the
        sentence behind it and the key that changes it.  It is wrapped, never
        cut: the reason is the one line a blocked row cannot do without.
        """
        if row is None:
            text = "reason  no launcher is selected"
        else:
            text = f"reason  {row.reason}"
        return _wrap(text, width) or [""]

    def build_rich(self, width: int | None = None, body: int | None = None) -> list[Text]:
        """The same rows; the cursor is one accent bar, not a painted row."""
        if width is None or body is None:
            measured_width, measured_body = self.geometry()
            width = width or measured_width
            body = body or measured_body
        width = max(20, width)
        body = max(1, body)
        lines = self.build_lines(width, body)
        rich: list[Text] = []
        room = self._layout(width, body)[0]
        selected_line = 2 + (self.selected - self.window_start(room))
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        accent = palette.colour(theme, "accent")
        tint = palette.colour(theme, "sel-bg")
        for index, line in enumerate(lines):
            text = Text(line.ljust(width) if index < body else line)
            if self.rows and index == selected_line and 2 <= index < len(lines):
                # The bar is the signal; the tint is only a hint behind the words.
                text.stylize(accent, 0, 1)
                text.stylize(f"on {tint}", 1, width)
            rich.append(text)
        return rich

    def refresh_view(self) -> None:
        if not self.is_mounted:
            return
        try:
            table = self.query_one("#launcher-table", Static)
            empty = self.query_one("#launcher-empty", Vertical)
        except Exception:  # noqa: BLE001 - not composed yet
            return
        has_rows = bool(self.rows)
        if empty.display != (not has_rows):
            empty.display = not has_rows
        if table.display != has_rows:
            table.display = has_rows
        if has_rows:
            width, body = self.geometry()
            theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
            signature = (
                width,
                body,
                self.selected,
                self.note,
                str(theme),
                tuple(
                    (
                        row.id,
                        row.title,
                        row.state,
                        row.running,
                        row.file_ok,
                        row.reason,
                        self._ctx_text(row),
                        _pics_text(row),
                    )
                    for row in self.rows
                ),
            )
            if signature == self._painted:
                return
            self._painted = signature
            table.update(Text("\n").join(self.build_rich(width, body)))
            return
        try:
            state = self.query_one("#launcher-empty-state", EmptyState)
            state.set_text(self.note or NO_ROWS)
        except Exception:  # noqa: BLE001 - not composed yet
            pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        self.refresh_view()


__all__ = ["LauncherListPanel"]
