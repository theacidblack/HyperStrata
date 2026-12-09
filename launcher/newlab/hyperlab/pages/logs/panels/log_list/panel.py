"""The log list, as the old page prints it.

MODEL, KIND, PREFILL, DECODE and WHEN; the peaks are the best the run wrote and
a file that wrote none shows ``-``.  The selected row is one filled bar across
the whole width.  No files says so in two plain sentences.

The peaks are read only for the rows on screen, on a worker: opening Logs with
a folder of 77 big logs used to read 16 MB a file before the first frame.
"""

from __future__ import annotations

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import RichLog, Static

from hyperlab import catalog
from hyperlab.tokens import palette

from ...tail import LogFollower, cached_peaks, format_peak, log_peaks, run_context_text

KIND_WIDTH = 8
PEAK_WIDTH = 8
WHEN_WIDTH = 12
CONTEXT_WIDTH = 9
NAME_MIN = 12
FALLBACK_ROWS = 30


def model_titles() -> dict[str, str]:
    """Model id to title, read lazily so a missing file is not an error."""
    try:
        models, _status = catalog.load_models()
    except Exception:  # noqa: BLE001 - the list still works without titles
        return {}
    return {model.id: model.title for model in models if model.id}


def _name_width(width: int) -> int:
    """The model column, leaving the four-cell selection marker its room.

    The header and every row share this width, so the CTX value is never the
    cell a narrow window cuts off.
    """
    return max(
        NAME_MIN,
        width - KIND_WIDTH - PEAK_WIDTH * 2 - WHEN_WIDTH - CONTEXT_WIDTH - 11,
    )


def list_header(width: int = 96) -> str:
    name = _name_width(width)
    return (
        f"    {'MODEL':<{name}} {'KIND':<{KIND_WIDTH}} "
        f"{'PREFILL':>{PEAK_WIDTH}} {'DECODE':>{PEAK_WIDTH}}  {'WHEN':<{WHEN_WIDTH}}"
        f" {'CTX':<{CONTEXT_WIDTH}}"
    )


def title_for(entry, titles: dict[str, str]) -> tuple[str, str]:
    """(title, kind) exactly as the old page names a file."""
    kind = "run"
    title = ""
    if entry.name.endswith(".engine.log"):
        kind = "engine"
        log_id = entry.name[: -len(".engine.log")]
    elif entry.name.endswith(".previous.log"):
        kind = "previous"
        log_id = entry.name[: -len(".previous.log")]
    elif entry.name.startswith("build-"):
        kind = "build"
        log_id = ""
    else:
        log_id = entry.log_id
    if kind == "build":
        return entry.name, kind
    title = titles.get(log_id, "") or log_id or entry.name
    if kind == "engine":
        title += "  engine"
    elif kind == "previous":
        title += "  previous"
    return title, kind


def kind_role(entry, failed: bool = False) -> str:
    """The one role that colours a row's kind: no other cell is tinted."""
    if failed and not entry.name.endswith((".engine.log", ".previous.log")):
        return "bad"
    if entry.name.endswith(".previous.log"):
        return "warn"
    if entry.name.startswith("build-"):
        return "accent"
    return "muted"


def coloured_row(
    text: str, theme: str, name: int, role: str, selected: bool = False
) -> Text:
    """A plain row with its KIND cell in the role that names it.

    The columns are fixed, so the tint lands on the kind word and nowhere
    else.  A selected row keeps the one accent bar and is left whole.
    """
    line = Text(text, no_wrap=True)
    if selected or not role:
        return line
    start = 4 + int(name) + 1
    line.stylize(palette.colour(theme, role), start, start + KIND_WIDTH)
    return line


def row_text(
    entry,
    title: str,
    width: int = 96,
    peaks: tuple[float | None, float | None] | None = None,
    failed: bool = False,
    context: str = "-",
) -> str:
    """One row of plain columns, without the selection marker."""
    name = _name_width(width)
    if peaks is None:
        prefill, decode = log_peaks(entry.path)
    else:
        prefill, decode = peaks
    kind = "run"
    if entry.name.endswith(".engine.log"):
        kind = "engine"
    elif entry.name.endswith(".previous.log"):
        kind = "previous"
    elif entry.name.startswith("build-"):
        kind = "build"
    if failed and kind == "run":
        kind = "failed"
    when = entry.stamp_text()
    try:
        from datetime import datetime

        when = datetime.fromtimestamp(entry.modified).strftime("%d %b %H:%M")
    except (OSError, ValueError):
        pass
    return (
        f"{catalog.shorten_middle(title, name):<{name}} {kind:<{KIND_WIDTH}} "
        f"{format_peak(prefill):>{PEAK_WIDTH}} {format_peak(decode):>{PEAK_WIDTH}}"
        f"  {when:<{WHEN_WIDTH}} {str(context or '-'):<{CONTEXT_WIDTH}}"
    )


class LogListLog(RichLog):
    """The rows.  A click picks the row under the pointer; it never takes focus."""

    can_focus = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.panel: "LogListPanel | None" = None

    def on_click(self, event: events.Click) -> None:
        panel = self.panel
        if panel is None:
            return
        event.stop()
        row = int(self.scroll_offset.y) + int(event.y)
        panel.row_clicked(row, int(getattr(event, "chain", 1) or 1))


class LogListPanel(Vertical):
    DEFAULT_CSS = """
    LogListPanel {
        height: 1fr;
        width: 1fr;
        min-width: 0;
        overflow-x: hidden;
        background: transparent;
    }
    LogListPanel #log-list-count {
        height: 1;
        width: 1fr;
        min-width: 0;
        color: $on-surface-variant;
    }
    LogListPanel #log-list-head {
        height: 1;
        width: 1fr;
        min-width: 0;
        color: $on-surface-variant;
    }
    LogListPanel #logs-list {
        height: 1fr;
        width: 1fr;
        min-width: 0;
        background: transparent;
        padding: 0;
    }
    LogListPanel #logs-empty,
    LogListPanel #logs-empty-note {
        height: auto;
        width: 1fr;
        min-width: 0;
        text-wrap: wrap;
        overflow-x: hidden;
    }
    LogListPanel #logs-empty-note {
        color: $on-surface-variant;
    }
    LogListPanel #log-list-note {
        height: auto;
        width: 1fr;
        min-width: 0;
        text-wrap: wrap;
        overflow-x: hidden;
        color: $on-surface-variant;
    }
    """

    def __init__(self, follower: LogFollower) -> None:
        super().__init__()
        self.follower = follower
        self.rows: list[str] = []
        self.titles: dict[str, str] = {}
        self.on_open = None
        self.failed_ids = None  # a callable returning the failed run's ids
        self._signature: tuple | None = None
        self._last_width = 96

    def compose(self) -> ComposeResult:
        yield Static("", id="log-list-count")
        yield Static(list_header(), id="log-list-head")
        body = LogListLog(
            id="logs-list",
            highlight=False,
            markup=False,
            wrap=False,
            max_lines=500,
        )
        body.panel = self
        yield body
        yield Static("No log yet.", id="logs-empty")
        yield Static(
            "Start a model from Launchers; a run writes <id>.log.",
            id="logs-empty-note",
        )
        yield Static("", id="log-list-note")

    def _width(self) -> int:
        width = self.content_size.width or self.size.width
        if width <= 0:
            # A hidden panel has no size; keep the width it last painted at,
            # so showing it again never repaints every row at the fallback.
            width = self._last_width
        else:
            self._last_width = width
        return max(40, width)

    def _visible_rows(self) -> int:
        try:
            height = int(self.query_one("#logs-list", RichLog).size.height)
        except Exception:  # noqa: BLE001 - not mounted yet
            height = 0
        return max(1, height or FALLBACK_ROWS)

    def row_clicked(self, row: int, chain: int = 1) -> None:
        entries = self.follower.files(refresh=False)
        if not (0 <= row < len(entries)):
            return
        self.follower.select_at(row)
        if chain >= 2 and callable(self.on_open):
            self.on_open()
            return
        self.reload()

    def _failed_set(self) -> set[str]:
        if self.failed_ids is None:
            return set()
        try:
            return set(self.failed_ids() or ())
        except Exception:  # noqa: BLE001 - a missing service is not a failure
            return set()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual resize event
        """A narrower window repaints the columns at the new width.

        The header width was read once at load, so a resize left the old
        PREFILL/DECODE/WHEN columns past the right edge.  A shorter window
        also needs the selection scrolled back into view.
        """
        if self.display:
            self.call_after_refresh(self._after_resize)

    def _after_resize(self) -> None:
        self.reload()
        try:
            body = self.query_one("#logs-list", RichLog)
        except Exception:  # noqa: BLE001 - not mounted yet
            return
        entries = self.follower.files(refresh=False)
        self._scroll_to_selected(body, self.follower.index(), len(entries))

    def reload(self) -> None:
        if not self.display:
            return
        entries = self.follower.files()
        selected = self.follower.index()
        width = self._width()
        failed = self._failed_set()
        # What a row shows, not what the file does: the size is not a column
        # and WHEN is minute-resolution.  Keying on the live size and mtime
        # rebuilt every row each tick while a run grew; a row only changes
        # when its minute, kind, peaks, context or the selection changes.
        signature = (
            width,
            selected,
            tuple(sorted(failed)),
            tuple(
                (entry.path, entry.kind, entry.log_id, int(entry.modified // 60))
                for entry in entries
            ),
        )
        if signature == self._signature:
            # Nothing moved: repaint nothing, so the page never blinks.
            return
        self._signature = signature
        self.titles = model_titles()
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        bar = (
            f"{palette.colour(theme, 'on-primary-container')} on "
            f"{palette.colour(theme, 'primary-container')}"
        )
        head = self.query_one("#log-list-head", Static)
        count = self.query_one("#log-list-count", Static)
        body = self.query_one("#logs-list", RichLog)
        empty = self.query_one("#logs-empty", Static)
        empty_note = self.query_one("#logs-empty-note", Static)
        note = self.query_one("#log-list-note", Static)
        if not entries:
            count.display = False
            head.display = False
            body.display = False
            note.display = False
            empty.display = True
            empty_note.display = True
            empty_note.update(self._empty_note_text())
            self.rows = []
            body.clear()
            return
        count.display = True
        head.display = True
        body.display = True
        empty.display = False
        empty_note.display = False
        word = "log" if len(entries) == 1 else "logs"
        count.update(f"{len(entries)} {word}, newest first")
        head.update(list_header(width))
        self.rows = []
        body.clear()
        name = _name_width(width)
        for position, entry in enumerate(entries):
            title, _kind = title_for(entry, self.titles)
            peaks = cached_peaks(entry.path)
            is_failed = entry.kind == "server" and entry.log_id in failed
            context = run_context_text(self.follower.logs_dir, entry.log_id)
            text = row_text(
                entry,
                title,
                width,
                peaks=peaks or (None, None),
                failed=is_failed,
                context=context,
            )
            self.rows.append(text)
            line = f"{'  > ' if position == selected else '    '}{text}"
            if position == selected:
                body.write(Text(line.ljust(width), style=bar, no_wrap=True))
            else:
                body.write(
                    coloured_row(
                        line,
                        theme,
                        name,
                        kind_role(entry, is_failed),
                    )
                )
        self._scroll_to_selected(body, selected, len(entries))
        self._paint_note(note)
        self._request_peaks(entries, selected)

    def _scroll_to_selected(self, body: RichLog, selected: int, count: int) -> None:
        if selected < 0:
            return
        rows = self._visible_rows()
        top = max(0, min(count - rows, selected - rows // 2))
        try:
            body.scroll_to(y=top, animate=False)
        except Exception:  # noqa: BLE001 - the first frame has no size yet
            pass

    def _empty_note_text(self) -> str:
        """What the lab writes here and how a log appears."""
        folder = getattr(self.follower, "logs_dir", None)
        where = f" in {folder}" if folder else ""
        return (
            "Start a model from Launchers; a run writes <id>.log"
            f"{where}. A build writes build.log."
        )

    def _paint_note(self, note: Static | None = None) -> None:
        if note is None:
            try:
                note = self.query_one("#log-list-note", Static)
            except Exception:  # noqa: BLE001 - not mounted yet
                return
        parts: list[str] = []
        entry = None
        try:
            entry = self.follower.current_file()
        except Exception:  # noqa: BLE001 - a missing folder is not a crash
            entry = None
        if entry is not None:
            facts = "   ".join(
                part for part in (entry.size_text(), entry.stamp_text()) if part
            )
            parts.append(f"selected {entry.name}   {facts}".rstrip())
        viewer = getattr(self.follower, "level", "all")
        if viewer != "all":
            parts.append(f"level {viewer}  (v cycles)")
        search = getattr(self.follower, "search", "")
        if search:
            parts.append(f'search "{search}"  (/ changes it)')
        if not getattr(self.follower, "follow", True):
            parts.append("follow off  (f turns it on)")
        shown = bool(parts)
        note.display = shown
        note.update("   ".join(parts) if shown else "")

    def _request_peaks(self, entries, selected: int) -> None:
        """Read the peaks of the rows on screen, on a worker, once."""
        rows = self._visible_rows()
        top = max(0, (selected if selected >= 0 else 0) - rows // 2)
        window = entries[top: top + rows]
        missing = [entry for entry in window if cached_peaks(entry.path) is None]
        if not missing:
            return
        try:
            self.run_worker(
                lambda: self._read_peaks(missing),
                thread=True,
                name="log-peaks",
                group="log-peaks",
                exclusive=True,
            )
        except Exception:  # noqa: BLE001 - a hidden panel still opens fine
            pass

    def _read_peaks(self, entries) -> None:  # noqa: ANN001 - LogFile rows
        for entry in entries:
            try:
                log_peaks(entry.path)
            except Exception:  # noqa: BLE001 - one bad file never stops the list
                pass
        try:
            self.app.call_from_thread(self._peaks_done)
        except Exception:  # noqa: BLE001 - the app may be closing
            pass

    def _peaks_done(self) -> None:
        try:
            self._signature = None  # new peaks are new cells: paint again
            self.reload()
        except Exception:  # noqa: BLE001 - the page may be gone
            pass


__all__ = [
    "LogListLog",
    "LogListPanel",
    "coloured_row",
    "kind_role",
    "list_header",
    "model_titles",
    "row_text",
    "title_for",
]
