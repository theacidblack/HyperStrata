"""The run log: the run's own lines, cleaned and wrapped inside the width.

No section header: the old Server page is one state line and then the log.  The
log follows the end until the user scrolls up; that position is printed on the
state line, so nothing sits above the log.

The panel reads the raw lines, then ``run_lines.clean_lines`` turns them into
short rows: the tag is not written twice, a progress run is one row, and the
engine's option list is one row instead of a hundred and thirty.

The tick appends only the rows that are new.  A full clear-and-rewrite of the
4000-row window took about a second on a full run, so the panel keeps the end
it painted and writes from there; a paused view is not repainted at all until
the user moves it.
"""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import RichLog, Static

from hyperlab.pages.server.line_view import RunRow, clip, kind_of, line_text, newest_note
from hyperlab.pages.server.run_lines import clean_lines
from hyperlab.tokens import palette

WINDOW = 4000
PAGE_ROWS = 12
WHEEL_ROWS = 3
WAITING = "waiting for the model to write its first line ..."


class FeedLog(RichLog):
    """The feed's log.  The wheel moves the one scroll model: ``rows_back``."""

    can_focus = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self._feed().scroll(WHEEL_ROWS)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self._feed().scroll(-WHEEL_ROWS)

    def _feed(self) -> "FeedPanel":
        return self.parent  # type: ignore[return-value]


class FeedPanel(Vertical):
    DEFAULT_CSS = """
    FeedPanel {
        height: 1fr;
        width: 1fr;
    }
    FeedPanel #server-feed {
        height: 1fr;
        min-height: 3;
        width: 1fr;
        background: transparent;
        padding: 0;
    }
    FeedPanel #server-feed-note {
        height: auto;
        width: 1fr;
    }
    """

    def __init__(self, service: str | None = None) -> None:
        super().__init__()
        self.service = service
        self.rows_back = 0
        # Log lines wrap by default: a stack trace cut at the right edge is
        # worse than a taller page.  W turns it off.
        self.wrap = True
        # A stopped run keeps its log on screen; the strip then says the end
        # is the end of the recording, never "following".
        self.frozen = False
        self._rendered: list[RunRow] | None = None
        self._seen: list[RunRow] | None = None
        self._error = ""
        self._clean_key: tuple[int, str, str] | None = None
        self._clean_rows: list[RunRow] = []

    def compose(self) -> ComposeResult:
        yield FeedLog(
            id="server-feed",
            highlight=False,
            markup=False,
            wrap=True,
            max_lines=WINDOW,
        )
        yield Static("", id="server-feed-note")

    # --- window ---------------------------------------------------------
    def lines(self) -> list[str]:
        return self.service.feed_lines(max_lines=WINDOW)

    def rows(self, lines: list[str] | None = None) -> list[RunRow]:
        """The raw lines as short rows; cleaned once per new tail."""
        raw = self.lines() if lines is None else list(lines)
        key = (len(raw), raw[0] if raw else "", raw[-1] if raw else "")
        if key != self._clean_key:
            self._clean_key = key
            self._clean_rows = clean_lines(raw)
        return self._clean_rows

    def window(self, rows: list[RunRow] | None = None) -> list[RunRow]:
        source = self.rows() if rows is None else list(rows)
        if self.rows_back <= 0:
            return source[-WINDOW:]
        end = max(0, len(source) - self.rows_back)
        return source[max(0, end - WINDOW):end]

    def paused_text(self) -> str:
        if self.rows_back <= 0:
            return ""
        return f"paused {self.rows_back} from the end   f follows the newest line"

    def at_first_row(self) -> bool:
        """True at the oldest page; False while newer rows can be reached."""
        total = len(self.rows())
        if total <= 0:
            return True
        return self.rows_back >= max(0, total - PAGE_ROWS)

    def error_line(self, rows: list[RunRow] | None = None) -> str:
        """The newest error in the current run, or "" when there is none.

        The engine log keeps every run, so an error from a run that has since
        stopped must not sit under a healthy one.  The newest ``engine started``
        row starts the current run.
        """
        source = list(self._seen if rows is None else rows)
        for index in range(len(source) - 1, -1, -1):
            if str(source[index]).startswith("engine started"):
                source = source[index:]
                break
        for row in reversed(source):
            kind = getattr(row, "kind", "") or kind_of(row)
            if kind == "error":
                return str(row)
        return ""

    def _note_error(self, new_rows: list[RunRow]) -> None:
        """Fold new tail rows into the pinned error; a new run clears it."""
        for row in new_rows:
            if str(row).startswith("engine started"):
                self._error = ""
            kind = getattr(row, "kind", "") or kind_of(row)
            if kind == "error":
                self._error = str(row)

    # --- controls -------------------------------------------------------
    def scroll(self, delta: int) -> bool:
        """Move the view; True only when ``rows_back`` actually changed."""
        rows = self.rows()
        before = self.rows_back
        self.rows_back = max(0, min(len(rows), self.rows_back + delta))
        if self.rows_back == before:
            return False
        self.render_feed(force=True)
        return True

    def page(self, direction: int) -> bool:
        return self.scroll(direction * PAGE_ROWS)

    def home(self) -> bool:
        total = len(self.rows())
        before = self.rows_back
        self.rows_back = max(0, total - PAGE_ROWS)
        if self.rows_back == before:
            return False
        self.render_feed(force=True)
        return True

    def end(self) -> bool:
        before = self.rows_back
        self.rows_back = 0
        if self.rows_back == before:
            return False
        self.render_feed(force=True)
        return True

    def toggle_follow(self) -> bool:
        if self.rows_back:
            self.rows_back = 0
        else:
            self.rows_back = max(1, len(self.rows()) - PAGE_ROWS)
        return self.rows_back == 0

    def set_live(self, live: bool) -> None:
        """A stopped run freezes the log; the strip must not claim to follow."""
        self.frozen = not bool(live)

    def toggle_wrap(self) -> bool:
        """Wrap is on by default; W flips it and repaints once."""
        self.wrap = not self.wrap
        self.render_feed(force=True)
        return self.wrap

    def _text_width(self) -> int | None:
        """The clip width, or None when the log wraps at the widget edge."""
        return None if self.wrap else self._room()

    # --- render ---------------------------------------------------------
    def reload(self) -> None:
        self.render_feed()

    def render_feed(self, force: bool = False, lines: list[str] | None = None) -> None:
        try:
            body = self.query_one("#server-feed", RichLog)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            return
        try:
            body.wrap = self.wrap
        except Exception:  # noqa: BLE001 - an old RichLog may not take it
            pass
        rows = self.rows(lines)
        total = len(rows)
        if self.rows_back > total:
            self.rows_back = max(0, total - PAGE_ROWS)
        following = self.rows_back <= 0
        appended = None if force else self._appended(rows)
        if appended is not None:
            if following:
                if appended:
                    theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
                    room = self._text_width()
                    for row in rows[total - appended:]:
                        body.write(line_text(row, theme, width=room))
                    self._rendered = ((self._rendered or []) + rows[total - appended:])[-WINDOW:]
                    self._note_error(rows[total - appended:])
            else:
                # The user is reading an older page; new rows never move it.
                self.rows_back = min(total, self.rows_back + appended)
                if appended:
                    self._note_error(rows[total - appended:])
            self._seen = rows
            self._paint_note()
            return
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        if total == 0:
            if self._rendered == [WAITING] and not force:
                self._paint_note()
                return
            body.clear()
            body.write(line_text(WAITING, theme, width=self._text_width()))
            self._rendered = [WAITING]
            self._seen = []
            self._error = ""
            self._paint_note()
            return
        self._paint(body, self.window(rows), theme, rows)

    def _appended(self, rows: list[RunRow]) -> int | None:
        """How many rows at the end are new, or None when the frame moved.

        ``feed_lines`` caps its answer at ``WINDOW``, so a full log shifts one
        row out of the front for every row added to the end.  The overlap is
        matched rather than assumed, and a rewritten log returns None so the
        window is painted again.
        """
        old = self._seen
        if not old or old == [WAITING]:
            return None
        if len(rows) < len(old):
            return None
        if len(rows) == len(old):
            if rows == old:
                return 0
            if len(old) < WINDOW:
                return None
            return self._overlap(old, rows)
        if len(old) < WINDOW:
            return len(rows) - len(old) if rows[: len(old)] == old else None
        return self._overlap(old, rows)

    @staticmethod
    def _overlap(old: list[RunRow], rows: list[RunRow]) -> int | None:
        """How many rows the tail gained; None when the head moved too."""
        count = len(rows)
        for new in range(1, count):
            if rows[count - new - 1] != old[-1]:
                continue
            shift = count - new
            if shift <= 0 or new >= len(old):
                continue
            if rows[0] != old[new]:
                continue
            # Append-only: the ends and a spread of samples prove the shift.
            ok = True
            for probe in (shift // 4, shift // 2, shift - 1):
                if probe < 0 or new + probe >= len(old):
                    continue
                if rows[probe] != old[new + probe]:
                    ok = False
                    break
            if ok:
                return new
        return None

    def _paint(
        self, body: RichLog, view: list[RunRow], theme: str, rows: list[RunRow]
    ) -> None:
        room = self._text_width()
        body.clear()
        if not view:
            body.write(line_text(WAITING, theme, width=room))
        for row in view:
            body.write(line_text(row, theme, width=room))
        self._rendered = list(view)[-WINDOW:]
        self._seen = list(rows)
        self._error = self.error_line(rows)
        self._paint_note()

    def _room(self) -> int | None:
        """The feed's own width, or None before the first layout."""
        try:
            width = int(self.query_one("#server-feed", RichLog).size.width)
        except Exception:  # noqa: BLE001 - not mounted yet
            return None
        return width if width > 0 else None

    def _paint_note(self) -> None:
        try:
            theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
            error = self._error
            room = self._room()
            detail = clip(error, room) if (error and room) else error
            note = newest_note(
                self.rows_back <= 0 and not self.frozen,
                "end of the recorded run" if self.frozen else self.paused_text(),
                theme,
                detail=detail,
            )
            self.query_one("#server-feed-note", Static).update(note)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        """Re-cut every row once at the new width; resize is not a tick."""
        if self.display:
            self.render_feed(force=True)


__all__ = ["FeedPanel", "PAGE_ROWS", "WAITING", "WHEEL_ROWS", "WINDOW"]
