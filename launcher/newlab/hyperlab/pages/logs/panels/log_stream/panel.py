"""The one log viewer, as the old page prints it.

A single header line names the position, the file, its size, the time, the
level and the search; every row under it is the file, wrapped at word
boundaries and coloured by kind.

The follow tick appends only the lines that are new, and a paused view is not
touched at all, so a wheel scroll and a ``w`` step stay where the user put
them.
"""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import RichLog, Static

from hyperlab.tokens import palette

from ...line_view import clip, line_text, newest_note, traceback_rows
from ...tail import LogFollower

MAX_LINES = 4000
WHEEL_ROWS = 3


class ViewLog(RichLog):
    """The viewer's log; the wheel moves the follower's one offset."""

    can_focus = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.panel: "LogStreamPanel | None" = None

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        if self.panel is not None:
            self.panel.scroll_rows(WHEEL_ROWS)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        if self.panel is not None:
            self.panel.scroll_rows(-WHEEL_ROWS)


class LogStreamPanel(Vertical):
    DEFAULT_CSS = """
    LogStreamPanel {
        height: 1fr;
        width: 1fr;
        background: transparent;
    }
    LogStreamPanel #log-file-line {
        height: auto;
        width: 1fr;
    }
    LogStreamPanel #logs-view {
        height: 1fr;
        width: 1fr;
        background: transparent;
        padding: 0;
    }
    LogStreamPanel #log-status {
        height: auto;
        width: 1fr;
        color: $on-surface-variant;
    }
    """

    def __init__(self, follower: LogFollower) -> None:
        super().__init__()
        self.follower = follower
        self.status_line = ""
        self.view = None
        self.enabled = False
        # Wrapping is the default: a log line is evidence, not a headline cut
        # to the window.  W still turns it off.
        self.wrap = True
        self.cut = False
        self._painted: list[str] | None = None
        self._total = -1
        self._key: tuple[str, str, str, bool] | None = None
        self._head = ""
        self._status_line = ""
        self._source_last = ""
        self._empty_key: tuple | None = None
        self._traceback_open = False

    def compose(self) -> ComposeResult:
        yield Static("", id="log-file-line")
        body = ViewLog(
            id="logs-view",
            highlight=False,
            markup=False,
            wrap=False,
            max_lines=MAX_LINES,
        )
        body.panel = self
        yield body
        yield Static("", id="log-status")

    # --- scroll ---------------------------------------------------------
    def scroll_rows(self, delta: int) -> None:
        self.follower.scroll(int(delta))
        self.poll(force=True)

    def page_rows(self) -> int:
        try:
            height = int(self.query_one("#logs-view", RichLog).size.height)
        except Exception:  # noqa: BLE001 - not mounted yet
            height = 0
        return max(1, height or 20)

    # --- paint ----------------------------------------------------------
    def poll(self, force: bool = False) -> None:
        if not self.enabled:
            # Hidden: never rewrite a RichLog nobody can see.
            return
        view = self.follower.load()
        self.view = view
        status = self._status_text(view)
        head = self._head_text(view)
        if head != self._head or status != self._status_line:
            self._head = head
            self._status_line = status
            self.status_line = status
            self._paint_static(head, status, view)
        if view.path is None:
            self._repaint_once([self._empty_note(view)], None, 0)
            return
        if view.search and not view.matches:
            self._repaint_once([self._empty_note(view)], None, 0)
            return
        if not view.lines:
            self._repaint_once([self._empty_note(view)], None, 0)
            return
        lines = list(view.lines)
        key = (str(view.path), view.level, view.search, self.wrap)
        following = view.follow and view.rows_back == 0
        if not force and self._painted is not None and key == self._key and following:
            fresh = self._delta(lines)
            if fresh is not None:
                if fresh:
                    self._write(fresh)
                self._total = len(lines)
                self._source_last = lines[-1] if lines else ""
                return
        self._repaint(list(view.window), key, len(lines), lines[-1] if lines else "")

    def _delta(self, lines: list[str]) -> list[str] | None:
        """The lines appended since the last paint, or None for a full repaint.

        The window slides once it is full: the old last line is still in the
        new window, so everything after it is the delta.  If it is gone the
        file moved more than a window and the honest answer is a repaint.
        """
        total = len(lines)
        if total == self._total:
            if not lines or lines[-1] == self._source_last:
                return []
            if not self._source_last:
                return None
            try:
                at = lines.index(self._source_last)
            except ValueError:
                return None
            return lines[at + 1:]
        if total > self._total:
            return lines[self._total:]
        return None

    def _head_text(self, view) -> str:  # noqa: ANN001 - a LogView
        files = self.follower.files(refresh=False)
        if not files or view.path is None:
            # No list to take a position from: "1 of 0" would invent one.
            head = view.header()
        else:
            position = self.follower.index() + 1
            head = f"{position} of {len(files)}   {view.header()}"
        room = self._room()
        return clip(head, room) if room is not None else head

    def _gone(self, view) -> bool:  # noqa: ANN001 - a LogView
        if view.path is None:
            return False
        try:
            return not view.path.exists()
        except OSError:
            return True

    def _paint_static(self, head: str, status: str, view=None) -> None:  # noqa: ANN001
        try:
            theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
            self.query_one("#log-file-line", Static).update(head)
            if view is None or self._gone(view) or view.path is None or view.error:
                # One of the four states: no file, gone, unreadable, or no view.
                # The status text already names it; never overwrite it with
                # the line count of a file that was not read.
                self.query_one("#log-status", Static).update(status)
            else:
                detail = f"{len(view.window)} of {len(view.lines)} lines"
                if self.cut and not self.wrap:
                    detail += "   W wraps"
                note = newest_note(
                    view.follow and view.rows_back == 0,
                    view.paused_text,
                    theme,
                    detail,
                )
                self.query_one("#log-status", Static).update(note)
        except Exception:  # noqa: BLE001 - first mount may precede the widgets
            pass

    def _status_text(self, view) -> str:  # noqa: ANN001 - a LogView
        if view.path is None:
            return "no log file in the log folder"
        if self._gone(view):
            return "the log is gone; it was removed or rotated"
        if view.error:
            return f"the log cannot be read: {view.error}"
        hint = "   W wraps" if self.cut and not self.wrap else ""
        return f"{len(view.window)} of {len(view.lines)} lines   {view.paused_text}{hint}"

    def _repaint_once(self, lines, key, total: int) -> None:  # noqa: ANN001
        """Paint an empty or missing log once, not on every tick."""
        body_key = (tuple(lines), key, total)
        if body_key == self._empty_key:
            return
        self._empty_key = body_key
        self._repaint(lines, key, total, lines[-1] if lines else "")

    def _empty_note(self, view) -> str:  # noqa: ANN001 - a LogView
        path = view.path
        if path is None:
            return (
                "No log file in the log folder.  "
                "Start a model from Launchers; a run writes <id>.log."
            )
        try:
            gone = not path.exists()
        except OSError:
            gone = False
        if gone:
            return "the log is gone; it was removed or rotated"
        if view.error:
            return (
                f"The log cannot be read: {view.error}.  "
                "Close the program that holds it, then press r."
            )
        if view.search:
            return (
                f'no line matches "{view.search}" in {len(view.lines)} lines.  '
                "/ changes the search."
            )
        if view.level != "all":
            hidden = max(0, view.total_lines - len(view.lines))
            return (
                f"no line at this level ({view.level}); {hidden} lines hidden.  "
                "v cycles the filter."
            )
        return "The file is empty."

    def _body(self) -> RichLog | None:
        try:
            return self.query_one("#logs-view", RichLog)
        except Exception:  # noqa: BLE001 - first mount may precede the widgets
            return None

    def _write(self, lines) -> None:  # noqa: ANN001 - plain strings
        body = self._body()
        if body is None:
            return
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        room = None if self.wrap else self._room()
        mask, self._traceback_open = traceback_rows(lines, self._traceback_open)
        self._set_wrap(body)
        for line, continuation in zip(lines[-MAX_LINES:], mask[-MAX_LINES:]):
            body.write(
                line_text(
                    line,
                    theme,
                    width=room,
                    kind="error" if continuation else None,
                )
            )
        self._painted = ((self._painted or []) + list(lines))[-MAX_LINES:]

    def _set_wrap(self, body: RichLog) -> None:
        try:
            body.wrap = self.wrap
        except Exception:  # noqa: BLE001 - an old RichLog may not take it
            pass

    def _room(self) -> int | None:
        """The log's own width, or None before the first layout."""
        try:
            width = int(self.query_one("#logs-view", RichLog).size.width)
        except Exception:  # noqa: BLE001 - not mounted yet
            return None
        return width if width > 0 else None

    def _repaint(
        self, lines, key, total: int, source_last: str = ""
    ) -> None:  # noqa: ANN001
        body = self._body()
        if body is None:
            return
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        room = None if self.wrap else self._room()
        self._set_wrap(body)
        body.clear()
        shown = list(lines)[-MAX_LINES:]
        mask, self._traceback_open = traceback_rows(shown, False)
        cut = False
        for line, continuation in zip(shown, mask):
            body.write(
                line_text(
                    line,
                    theme,
                    width=room,
                    kind="error" if continuation else None,
                )
            )
            if not self.wrap and room is not None and len(line) > room:
                cut = True
        self.cut = cut
        self._painted = shown
        self._total = total
        self._key = key
        self._source_last = source_last
        self._empty_key = None

    def toggle_wrap(self) -> bool:
        self.wrap = not self.wrap
        if self.enabled:
            self.poll(force=True)
        return self.wrap

    def reload(self) -> None:
        self.poll()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        """Re-cut every row once at the new width; resize is not a tick."""
        if self.enabled:
            self.poll(force=True)


__all__ = ["LogStreamPanel", "MAX_LINES", "ViewLog", "WHEEL_ROWS"]
