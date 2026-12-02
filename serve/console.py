"""Human-facing rendering of the server's progress lines.

One design for every line, in every mode. A line is two cells in, a five-cell tag, one cell,
then a body of fixed-width fields: the tag says what happened, and no sentence has to. Numbers
carry the accent colour, words and units stay quiet, so the eye reads the columns and not the
prose. The same text goes to a terminal, to a redirected log and to the lab.

    STRATA_CONSOLE=rich   colour, and a progress line that changes in place
    STRATA_CONSOLE=plain  the same lines without escapes
    unset                 rich only when stdout is a terminal and NO_COLOR is unset

The helpers take numbers, not sentences, so the columns line up whatever the values. Colour is
added around already-padded text, so an escape code never shifts a column.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
import threading

_RESET = "\x1b[0m"
_DIM = "\x1b[2m"
_BOLD = "\x1b[1m"
_CYAN = "\x1b[36m"
_GREEN = "\x1b[32m"
_YELLOW = "\x1b[33m"
_RED = "\x1b[31m"
# The lab's own palette: steel for a tag, amber for every number.
_STEEL = "\x1b[38;2;150;158;166m"
_AMBER = "\x1b[38;2;226;171;90m"
_CLEAR_LINE = "\r\x1b[K"


def _enable_windows_vt() -> None:
    """Windows consoles print the escape codes literally until VT processing is turned on."""
    if os.name != "nt":
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        handle = k32.GetStdHandle(-11)          # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            k32.SetConsoleMode(handle, mode.value | 0x0004)   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


class Console:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open = False
        self._vt = False
        self._last_note = None

    def stream(self):
        """The real stream: the unified wrapper's raw side when it is installed, else stdout."""
        out = sys.stdout
        return out.raw if isinstance(out, UnifiedOut) else out

    # -- mode -------------------------------------------------------------------------------

    def rich(self) -> bool:
        mode = (os.environ.get("STRATA_CONSOLE") or "auto").strip().lower()
        if mode in ("plain", "0", "off", "false", "no"):
            return False
        if mode in ("rich", "1", "on", "true", "yes"):
            on = True
        else:
            if os.environ.get("NO_COLOR"):
                return False
            try:
                on = bool(sys.stdout.isatty())
            except Exception:
                on = False
        if on and not self._vt:
            _enable_windows_vt()
            self._vt = True
        return on

    # -- low level --------------------------------------------------------------------------

    def _clear_locked(self) -> None:
        if self._open:
            self.stream().write(_CLEAR_LINE)
            self._open = False

    def clear(self) -> None:
        """Drop the in-place line, if one is open, before anything else is printed."""
        with self._lock:
            self._clear_locked()
            self.stream().flush()

    def live(self, text: str) -> None:
        """One line that may be overwritten by the next call with the same session."""
        with self._lock:
            self.stream().write(_CLEAR_LINE + text)
            self.stream().flush()
            self._open = True

    def event(self, text: str) -> None:
        """A line that stays: clears the live line first."""
        with self._lock:
            self._clear_locked()
            self.stream().write(text + "\n")
            self.stream().flush()

    def note(self, text: str) -> None:
        """A dim note, printed once while it stays the same."""
        with self._lock:
            if text == getattr(self, "_last_note", None):
                return
            self._last_note = text
            self._clear_locked()
            self.stream().write(text + "\n")
            self.stream().flush()

    def plain(self, text: str) -> None:
        with self._lock:
            self._clear_locked()
            self.stream().write(text + "\n")
            self.stream().flush()


console = Console()


# -- formatting -------------------------------------------------------------------------------
#
# Every line is built plain first:
#
#     "  " + tag (6 cells) + " " + body
#
# then _paint() gives the tag its colour and every number the accent. Plain and coloured output
# are therefore the same text, and a column is a column in either.

_TAG_W = 6
_LABEL = {"thinking": "think", "answering": "answer", "tool call complete": "tool"}
# A number, not a digit inside a word or an address: 14,259 and 50.9% yes, q4_0 and
# 127.0.0.1 and v1 no.
_NUMBER = re.compile(r"(?<![\w.:/-])(\d[\d,]*(?:\.\d+)?%?)(?![\w.:/-])")


def _c(text: str, code: str, on: bool) -> str:
    return f"{code}{text}{_RESET}" if on else text


def _grid(tag: str, body: str) -> str:
    return f"  {tag:<{_TAG_W}} {body}"


def _numbers(text: str, on: bool = True) -> str:
    return _NUMBER.sub(lambda m: _c(m.group(1), _AMBER, on), text)


def _paint(line: str, on: bool, tag_color: str = _STEEL) -> str:
    """The tag in steel, every number in amber, the words left alone."""
    if not on or len(line) < _TAG_W + 3:
        return line
    tag, rest = line[2:2 + _TAG_W], line[2 + _TAG_W:]
    head = _c(tag, tag_color, True) if tag.strip() else tag
    return line[:2] + head + _numbers(rest)


def _rate(v: float | None) -> str:
    if v is None or v <= 0:
        return "-"
    if v >= 1000:
        return f"{v:,.0f}"
    return f"{v:.1f}"


def _time(v: float) -> str:
    """A duration in seconds, one decimal: one unit on every line, so the column stays a column."""
    return f"{v:.1f} s"


# The one grid. Five numeric cells, every line, in this order:
#
#     C1  how many so far        C2  its total (blank when it has none)
#     C3  time                   C4  its rate              C5  a second rate
#
# Read down the log and the digits stack in the same five columns whatever the line is. A cell
# that does not apply is left empty, so a line never shifts its neighbours.
_C = (8, 9, 8, 11, 11)


def _row(tag: str, c1: str = "", c2: str = "", c3: str = "", c4: str = "", c5: str = "",
         note: str = "", pair: bool = False) -> str:
    """One line on the grid: C2 gets a two-cell prefix, "/ " when it pairs with C1."""
    c2cell = f"{'/ ' if pair else '  '}{c2:>7}"
    line = (f"  {tag:<{_TAG_W}} {c1:>{_C[0]}} {c2cell}  {c3:>{_C[2]}}  "
            f"{c4:>{_C[3]}}  {c5:>{_C[4]}}").rstrip()
    return line + ("   " + note if note else "")


def read_line(pos: int, total: int, rate: float | None, elapsed: float, on: bool) -> str:
    return _paint(_row("read", f"{pos:,}", f"{total:,}" if total > 0 else "",
                       _time(elapsed), f"{_rate(rate)} tok/s", pair=total > 0), on)


def phase_line(phase: str, done: int, limit: int, rate: float | None, elapsed: float,
               on: bool, note: str = "", suffix: str = "") -> str:
    label = ("write" if phase.startswith("writing") else
             "read" if phase.startswith("reading") else
             _LABEL.get(phase) or phase[:6])
    extra = "  ".join(part for part in (note, suffix) if part)
    return _paint(_row(label, f"{done:,}", f"{limit:,}", _time(elapsed),
                       f"{_rate(rate)} tok/s", note=extra, pair=limit > 0), on)


def done_line(tokens: int, rate: float, elapsed: float, finish: str, cancelled: bool,
              hit: float | None, pcie: float | None, draft_accepted: int, draft_offered: int,
              on: bool) -> str:
    notes = []
    if draft_offered:
        notes.append(f"drafts {100.0 * draft_accepted / draft_offered:.0f}%")
    if hit is not None:
        notes.append(f"cache {hit * 100:.1f}%" + (f" +{pcie * 100:.1f}% pcie" if pcie else ""))
    if cancelled or finish != "stop":
        notes.append(finish + (" cancelled" if cancelled else ""))
    color = _RED if cancelled or finish == "length" else _GREEN
    return _paint(_row("done", f"{tokens:,}", "", _time(elapsed), f"{_rate(rate)} tok/s",
                       note="  ".join(notes)), on, color)


def request_line(prompt: int, cached: int, fresh: int, read_ms: float, total_ms: float,
                 read_rate: float | None, decode: float | None,
                 draft_accepted: int, draft_offered: int, on: bool) -> str:
    note = f"drafts {draft_accepted}/{draft_offered}" if draft_offered else ""
    return _paint(_row("req", f"{prompt:,}", f"{cached:,}", f"{read_ms:,.0f} ms",
                       f"{_rate(read_rate)} tok/s", f"{_rate(decode)} tok/s", note=note), on)


def summary_line(prompt: int, cached: int, read_ms: float, prefill: float | None,
                 decode: float | None, on: bool) -> str:
    """The engine's own clock for one request: what was read, how fast, and what came back."""
    return _paint(_row("req", f"{prompt:,}", f"{cached:,}", f"{read_ms:,.0f} ms",
                       f"{_rate(prefill)} tok/s", f"{_rate(decode)} tok/s"), on)


def note_line(text: str, on: bool) -> str:
    return _paint(_grid("note", text), on, _YELLOW)


_TAG_COLOR = {"ready": _GREEN, "warn": _YELLOW, "err": _RED}


def status_line(tag: str, text: str, on: bool) -> str:
    """A load, ready, info or warning line: the tag says what it is, the text says the rest."""
    return _paint(_grid(tag, text), on, _TAG_COLOR.get(tag, _STEEL))


# -- the unified view -------------------------------------------------------------------------
#
# A message the server still prints as a sentence (a warning, a config note) gets the same gutter
# and the same tag column, so it does not break the table the designed lines make.

_LEGACY_TAG_COLOR = {"load": _CYAN, "ready": _GREEN, "info": _DIM, "warn": _YELLOW, "err": _RED}
_INDENT = " " * (2 + _TAG_W + 1)


def _term_width() -> int:
    try:
        cols = shutil.get_terminal_size((100, 24)).columns
    except Exception:
        cols = 100
    return max(80, min(120, cols)) - 1


def _classify(body: str) -> str:
    low = body.lower()
    if any(w in low for w in ("error", "failed", "cannot", "refused", "crash", "traceback")):
        return "err"
    if any(w in low for w in ("warning", "warn", "ignored", "skipped", "fallback", "not installed",
                              "reached max tokens", "has no answer", "out of context")):
        return "warn"
    if low.startswith(("server ready", "listening", "ready")) or "model loaded" in low:
        return "ready"
    if low.startswith(("load", "loading", "experts", "weights", "kv cache", "warm start")):
        return "load"
    return "info"


def format_external(line: str) -> str:
    """One tag column, one wrap width, for a line the server printed as it always has."""
    if not line.strip() or line.startswith(("\x1b", "Traceback")):
        return line
    body = line
    if body.startswith("[hyper] "):
        body = body[8:]
    elif body.startswith("[hyper]"):
        body = body[7:].lstrip()
    body = body.strip()
    tag = _classify(body)
    if tag == "ready":
        for prefix in ("server ready on ", "ready: ", "ready "):
            if body.startswith(prefix):
                body = body[len(prefix):]
                break
    wrapped = textwrap.wrap(body, width=_term_width() - len(_INDENT), break_long_words=False,
                            break_on_hyphens=False) or [""]
    head = f"  {_c(f'{tag:<{_TAG_W}}', _LEGACY_TAG_COLOR[tag], True)} {_numbers(wrapped[0])}"
    return head + "".join("\n" + _INDENT + _numbers(part) for part in wrapped[1:])


class UnifiedOut:
    """Every print goes through one tag column and one wrap width; a plain log never sees it."""

    def __init__(self, inner) -> None:
        self.raw = inner
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line)
        return len(s)

    def _emit(self, line: str) -> None:
        text = format_external(line)
        if text:
            self.raw.write(text + "\n")

    def flush(self) -> None:
        if self._buf:
            self._emit(self._buf)
            self._buf = ""
        self.raw.flush()

    def __getattr__(self, name):
        return getattr(self.raw, name)


def install() -> None:
    try:                                     # a redirected stdout on Windows would drop a line a non-ASCII name is in
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass
    if isinstance(sys.stdout, UnifiedOut) or not console.rich():
        return
    sys.stdout = UnifiedOut(sys.stdout)

