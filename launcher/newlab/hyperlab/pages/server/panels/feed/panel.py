"""The run log: the run's own lines, wrapped inside the width.

No section header: the old Server page is one state line and then the log.  The
log follows the end until the user scrolls up; that position is printed on the
state line, so nothing sits above the log.

The tick appends only the lines that are new.  A full clear-and-rewrite of the
4000-line window took about a second on a full run, so the panel keeps the end
it painted and writes from there; a paused view is not repainted at all until
the user moves it.
"""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import RichLog, Static

from hyperlab.pages.server.line_view import clip, kind_of, line_text, newest_note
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
        self._rendered: list[str] | None = None
        self._seen: list[str] | None = None
        self._error = ""

    def compose(self) -> ComposeResult:
        yield FeedLog(
            id="server-feed",
            highlight=False,
            markup=False,
            wrap=False,
            max_lines=WINDOW,
        )
        yield Static("", id="server-feed-note")

    # --- window ---------------------------------------------------------
    def lines(self) -> list[str]:
        return self.service.feed_lines(max_lines=WINDOW)

    def window(self, lines: list[str] | None = None) -> list[str]:
        source = self.lines() if lines is None else lines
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
        total = len(self.lines())
        if total <= 0:
            return True
        return self.rows_back >= max(0, total - PAGE_ROWS)

    def error_line(self, lines: list[str] | None = None) -> str:
        """The newest error line still in the tail, or "" when there is none."""
        source = self._seen if lines is None else lines
        for line in reversed(source or []):
            if kind_of(line) == "error":
                return line
        return ""

    def _note_error(self, new_lines: list[str]) -> None:
        """Fold new tail lines into the pinned error; an old error stays."""
        for line in reversed(new_lines):
            if kind_of(line) == "error":
                self._error = line
                return

    # --- controls -------------------------------------------------------
    def scroll(self, delta: int) -> bool:
        """Move the view; True only when ``rows_back`` actually changed."""
        lines = self.lines()
        before = self.rows_back
        self.rows_back = max(0, min(len(lines), self.rows_back + delta))
        if self.rows_back == before:
            return False
        self.render_feed(force=True)
        return True

    def page(self, direction: int) -> bool:
        return self.scroll(direction * PAGE_ROWS)

    def home(self) -> bool:
        total = len(self.lines())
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
            self.rows_back = max(1, len(self.lines()) - PAGE_ROWS)
        return self.rows_back == 0

    # --- render ---------------------------------------------------------
    def reload(self) -> None:
        self.render_feed()

    def render_feed(self, force: bool = False, lines: list[str] | None = None) -> None:
        try:
            body = self.query_one("#server-feed", RichLog)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            return
        lines = self.lines() if lines is None else list(lines)
        total = len(lines)
        if self.rows_back > total:
            self.rows_back = max(0, total - PAGE_ROWS)
        following = self.rows_back <= 0
        appended = None if force else self._appended(lines)
        if appended is not None:
            if following:
                if appended:
                    theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
                    room = self._room()
                    for line in lines[total - appended:]:
                        body.write(line_text(line, theme, width=room))
                    self._rendered = ((self._rendered or []) + lines[total - appended:])[-WINDOW:]
                    self._note_error(lines[total - appended:])
            else:
                # The user is reading an older page; new lines never move it.
                self.rows_back = min(total, self.rows_back + appended)
                if appended:
                    self._note_error(lines[total - appended:])
            self._seen = lines
            self._paint_note()
            return
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        if total == 0:
            if self._rendered == [WAITING] and not force:
                self._paint_note()
                return
            body.clear()
            body.write(line_text(WAITING, theme, width=self._room()))
            self._rendered = [WAITING]
            self._seen = []
            self._error = ""
            self._paint_note()
            return
        self._paint(body, self.window(lines), theme, lines)

    def _appended(self, lines: list[str]) -> int | None:
        """How many lines at the end are new, or None when the frame moved.

        ``feed_lines`` caps its answer at ``WINDOW``, so a full log shifts one
        line out of the front for every line added to the end.  The overlap is
        matched rather than assumed, and a rewritten log returns None so the
        window is painted again.
        """
        old = self._seen
        if not old or old == [WAITING]:
            return None
        if len(lines) < len(old):
            return None
        if len(lines) == len(old):
            if lines == old:
                return 0
            if len(old) < WINDOW:
                return None
            return self._overlap(old, lines)
        if len(old) < WINDOW:
            return len(lines) - len(old) if lines[: len(old)] == old else None
        return self._overlap(old, lines)

    @staticmethod
    def _overlap(old: list[str], lines: list[str]) -> int | None:
        """How many lines the tail gained; None when the head moved too."""
        count = len(lines)
        for new in range(1, count):
            if lines[count - new - 1] != old[-1]:
                continue
            shift = count - new
            if shift <= 0 or new >= len(old):
                continue
            if lines[0] != old[new]:
                continue
            # Append-only: the ends and a spread of samples prove the shift.
            ok = True
            for probe in (shift // 4, shift // 2, shift - 1):
                if probe < 0 or new + probe >= len(old):
                    continue
                if lines[probe] != old[new + probe]:
                    ok = False
                    break
            if ok:
                return new
        return None

    def _paint(
        self, body: RichLog, view: list[str], theme: str, lines: list[str]
    ) -> None:
        room = self._room()
        body.clear()
        if not view:
            body.write(line_text(WAITING, theme, width=room))
        for line in view:
            body.write(line_text(line, theme, width=room))
        self._rendered = list(view)[-WINDOW:]
        self._seen = list(lines)
        self._error = self.error_line(lines)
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
                self.rows_back <= 0, self.paused_text(), theme, detail=detail
            )
            self.query_one("#server-feed-note", Static).update(note)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            pass

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        """Re-cut every row once at the new width; resize is not a tick."""
        if self.display:
            self.render_feed(force=True)


__all__ = ["FeedPanel", "PAGE_ROWS", "WAITING", "WHEEL_ROWS", "WINDOW"]
