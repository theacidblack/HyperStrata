"""The inference stream: one row per finished request, never a log wall.

This panel is the Server page's product surface.  It reads the run's raw lines
through the service, hands them to ``inference.scan`` and paints one record per
request: the prompt, its prefill rate, the answer, its decode rate, the total
time, the cache reuse and the drafts.  Engine and build text never lands here;
the file log is one key away in the same tab (``l``).

Two things keep it cheap on a long run:

* the parse is incremental.  The old window is matched against the new one by
  its tail anchor, so only the lines that were appended are scanned.  A full
  scan happens only when the log is rewritten or rotated;
* the paint is incremental.  While the view follows the end, only the appended
  records are written.  A repaint happens on a resize, a page move, a trim, or
  when the log was rewritten, and then only the visible window is written.

The buffer is bounded twice: the service returns at most ``WINDOW`` raw lines
and the panel keeps at most ``inference.MAX_RECORDS`` records.  A thousand
requests cost a thousand small rows, not a second-long rebuild.

Cursor navigation is the page's: ``rows_back`` counts records from the end, so
Up/PgUp/Home move in requests, not in terminal lines.  Nothing in a frame reads
a file twice or invents a number.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import replace

from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import RichLog, Static

from rich.text import Text

from hyperlab.pages.server.inference import (
    MAX_RECORDS,
    Current,
    Event,
    Request,
    Summary,
    SummaryAccumulator,
    newest_summary,
    requests_of,
    scan,
)
from hyperlab.pages.server.line_view import (
    WIDE_MIN,
    clip,
    event_text,
    footer_note,
    request_header,
    request_text,
)
from hyperlab.tokens import palette

WINDOW = 4000
PAGE_ROWS = 8
WHEEL_ROWS = 3
WAITING = "no requests yet; each finished request appears here"


class StreamLog(RichLog):
    """The stream's log.  The wheel moves the one scroll model: ``rows_back``."""

    can_focus = False

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self._stream().scroll(WHEEL_ROWS)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self._stream().scroll(-WHEEL_ROWS)

    def _stream(self) -> "InferencePanel":
        return self.parent  # type: ignore[return-value]


class InferencePanel(Vertical):
    DEFAULT_CSS = """
    InferencePanel {
        height: 1fr;
        width: 1fr;
    }
    InferencePanel #server-stream-head {
        height: 1;
        width: 1fr;
        color: $muted;
    }
    InferencePanel #server-stream {
        height: 1fr;
        min-height: 3;
        width: 1fr;
        background: transparent;
        padding: 0;
    }
    InferencePanel #server-stream-note {
        height: 1;
        width: 1fr;
    }
    """

    def __init__(self, service=None) -> None:
        super().__init__()
        self.service = service
        self.rows_back = 0
        self.wrap = True
        self.frozen = False
        self.current: Current | None = None
        self._raw: list[str] | None = None
        # A bounded ring, not an unbounded list: a long agent session must not
        # grow the panel's memory or its per-tick cost (V-SRV-12).
        self._rows: deque = deque(maxlen=MAX_RECORDS)
        self._totals = SummaryAccumulator()
        self._kind = ""
        self._summary = Summary()
        self._painted = 0
        self._error = ""

    def compose(self) -> ComposeResult:
        yield Static("", id="server-stream-head")
        yield StreamLog(
            id="server-stream",
            highlight=False,
            markup=False,
            wrap=True,
            max_lines=MAX_RECORDS,
        )
        yield Static("", id="server-stream-note")

    # --- window ---------------------------------------------------------
    def lines(self) -> list[str]:
        return self.service.feed_lines(max_lines=WINDOW)

    def rows(self) -> list:
        """The records of the current feed; the first read scans what is there."""
        if not self._rows:
            self.advance(self.lines())
        return list(self._rows)

    def cached_rows(self) -> list:
        """The rows already parsed, with no read of the log.

        The page's reload already paints a fresh feed before it reads rows; a
        fallback read here would open the log on the UI thread (12.2/12.6).
        """
        return list(self._rows)

    def window(self) -> list:
        # The first read scans the feed; later ticks reuse the parsed ring.
        rows = self.rows()
        if not rows:
            return []
        if self.rows_back <= 0:
            return rows[-MAX_RECORDS:]
        end = max(0, len(rows) - self.rows_back)
        return rows[max(0, end - MAX_RECORDS):end]

    def requests(self) -> list[Request]:
        return requests_of(self._rows)

    def summary(self) -> Summary:
        return self._summary

    def paused_text(self) -> str:
        if self.rows_back <= 0:
            return ""
        return f"paused {self.rows_back} from the end   f follows the newest request"

    def at_first_row(self) -> bool:
        if not self._rows:
            return True
        return self.rows_back >= max(0, len(self._rows) - PAGE_ROWS)

    def newest(self) -> str:
        """The last record in plain words, for the page's hint line."""
        if not self._rows:
            return ""
        row = self._rows[-1]
        if isinstance(row, Request):
            return newest_summary([row])
        return str(row)

    def error_line(self) -> str:
        for row in reversed(self._rows):
            if isinstance(row, Event) and row.word.upper() in ("FAILED", "ERROR"):
                return row.text
        return ""

    # --- parse ----------------------------------------------------------
    def advance(self, raw: list[str]) -> tuple[int, bool]:
        """Fold a new raw window in; (records added, a full repaint is due)."""
        raw = [str(line) for line in raw]
        if self._raw == raw:
            return 0, False
        rebuilt = False
        if self._raw is None:
            start = 0
            rebuilt = True
        else:
            start = self._overlap(self._raw, raw)
            if start is None:
                start = 0
                rebuilt = True
        fresh = raw[start:]
        if rebuilt:
            self._rows.clear()
            self._totals.reset()
            self.current = None
            self._kind = ""
            self._error = ""
            self._painted = 0
        result = scan(fresh, self._kind) if fresh else None
        added = 0
        if result is not None:
            self._kind = result.kind
            if result.current is not None:
                self.current = result.current
            observed = time.strftime("%H:%M:%S")
            for record in result.records:
                if isinstance(record, Request) and not record.at:
                    # The engine summary carries no clock; the lab stamps the
                    # row when it first reads it, which is what a log clock is.
                    record = replace(record, at=observed)
                # The row ring is display-only (deque maxlen).  The totals keep
                # counting every parsed record, so a long run's summary is the
                # whole run, not the last MAX_RECORDS rows.
                self._rows.append(record)
                self._totals.add(record)
                if isinstance(record, Event) and record.word.upper() in (
                    "FAILED",
                    "ERROR",
                ):
                    self._error = record.text
                if isinstance(record, Event) and record.word.upper() == "READY":
                    self._error = ""
            added = len(result.records)
            self._summary = self._totals.summary()
        self._raw = raw
        return added, rebuilt

    @staticmethod
    def _overlap(old: list[str], new: list[str]) -> int | None:
        """Index in ``new`` where the unseen lines start, or None if rewritten.

        The run log is append-only, so its old last line appears in the new
        window.  Matching backwards from that anchor proves the shift even when
        the window's head has already slid off the service's line cap.
        """
        if not old:
            return 0
        if len(new) >= len(old) and new[: len(old)] == old:
            return len(old)
        anchor = old[-1]
        for index in range(len(new) - 1, -1, -1):
            if new[index] != anchor:
                continue
            matched = 0
            while (
                matched < len(old)
                and index - matched >= 0
                and new[index - matched] == old[-1 - matched]
            ):
                matched += 1
            if matched >= min(len(old), 3):
                return index + 1
            return None
        return None

    # --- controls -------------------------------------------------------
    def scroll(self, delta: int) -> bool:
        before = self.rows_back
        self.rows_back = max(0, min(len(self._rows), self.rows_back + delta))
        if self.rows_back == before:
            return False
        self.render_stream(force=True)
        return True

    def page(self, direction: int) -> bool:
        return self.scroll(direction * PAGE_ROWS)

    def home(self) -> bool:
        before = self.rows_back
        self.rows_back = max(0, len(self._rows) - PAGE_ROWS)
        if self.rows_back == before:
            return False
        self.render_stream(force=True)
        return True

    def end(self) -> bool:
        before = self.rows_back
        self.rows_back = 0
        if self.rows_back == before:
            return False
        self.render_stream(force=True)
        return True

    def toggle_follow(self) -> bool:
        if self.rows_back:
            self.rows_back = 0
        else:
            self.rows_back = max(1, len(self._rows) - PAGE_ROWS)
        return self.rows_back == 0

    def set_live(self, live: bool) -> None:
        self.frozen = not bool(live)

    def toggle_wrap(self) -> bool:
        self.wrap = not self.wrap
        self.render_stream(force=True)
        return self.wrap

    # --- render ---------------------------------------------------------
    def reload(self) -> None:
        self.render_stream()

    # The page's old call sites say render_feed; the name is the surface's.
    def render_feed(self, force: bool = False, lines: list[str] | None = None) -> None:
        self.render_stream(force=force, lines=lines)

    def render_stream(
        self, force: bool = False, lines: list[str] | None = None
    ) -> None:
        try:
            body = self.query_one("#server-stream", RichLog)
        except Exception:  # noqa: BLE001 - the first frame may precede the widgets
            return
        try:
            body.wrap = self.wrap
        except Exception:  # noqa: BLE001 - an old RichLog may not take it
            pass
        raw = self.lines() if lines is None else list(lines)
        added, reset = self.advance(raw)
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        total = len(self._rows)
        if self.rows_back > total:
            self.rows_back = max(0, total - PAGE_ROWS)
        following = self.rows_back <= 0
        room = self._room()
        self._paint_head(room)

        if force or reset:
            self._paint(body, self.window(), theme, room)
        elif following:
            if added:
                rows = list(self._rows)
                if added >= len(rows):
                    # More arrived than the bounded ring holds (its first
                    # window): the tail slice would miss the head, so repaint.
                    self._paint(body, rows, theme, room)
                else:
                    for row in rows[-added:]:
                        self._write(body, row, theme, room)
                    self._painted += added
            elif self._painted == 0 and total:
                self._paint(body, self.window(), theme, room)
        else:
            if added:
                self.rows_back = min(total, self.rows_back + added)
        self._paint_note(theme, room)

    def _paint(self, body: RichLog, view: list, theme: str, room: int | None) -> None:
        body.clear()
        if not view:
            text = request_text_waiting(theme, room)
            body.write(text)
            self._painted = 0
            self._paint_note(theme, room)
            return
        for row in view:
            self._write(body, row, theme, room)
        self._painted = len(view)
        self._paint_note(theme, room)

    def _write(self, body: RichLog, row, theme: str, room: int | None) -> None:
        if isinstance(row, Request):
            slow = self._summary.slow(row.decode)
            for text in request_text(row, theme, room, slow=slow):
                body.write(text)
            return
        if isinstance(row, Event):
            body.write(event_text(row, theme, room))
            return
        body.write(row)

    def _paint_head(self, room: int | None) -> None:
        try:
            head = self.query_one("#server-stream-head", Static)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            return
        if room is None or room < WIDE_MIN:
            head.display = False
            head.update("")
            return
        theme = getattr(self.app, "theme", palette.DEFAULT_THEME)
        head.display = True
        head.update(request_header(theme, room))

    def _paint_note(self, theme: str, room: int | None) -> None:
        try:
            note = self.query_one("#server-stream-note", Static)
        except Exception:  # noqa: BLE001 - first frame may precede the widgets
            return
        detail = self._error
        if detail and room:
            detail = clip(detail, max(4, room - 24))
        note.update(
            footer_note(
                self.rows_back <= 0 and not self.frozen,
                self.paused_text() if not self.frozen else "",
                theme,
                detail=detail,
                frozen=self.frozen,
            )
        )

    def _room(self) -> int | None:
        try:
            width = int(self.query_one("#server-stream", RichLog).size.width)
        except Exception:  # noqa: BLE001 - not laid out yet
            return None
        return width if width > 0 else None

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        """Re-cut every row once at the new width; a resize is a render.

        It repaints the raw window already parsed, never re-reads the log: the
        read belongs to the worker (12.2 rule 7, 12.6).
        """
        if self.display and self._raw is not None:
            self.render_stream(force=True, lines=self._raw)


def request_text_waiting(theme: str, room: int | None):
    """The empty stream's one sentence, in the same shape as a row."""
    text = Text()
    text.append(clip(WAITING, room) if room else WAITING,
                style=palette.colour(theme, "dim"))
    return text


__all__ = ["InferencePanel", "PAGE_ROWS", "StreamLog", "WAITING", "WHEEL_ROWS", "WINDOW"]
