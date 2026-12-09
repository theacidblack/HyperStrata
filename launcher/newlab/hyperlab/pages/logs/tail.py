"""Log files, levels, search and a follow window. No widget knowledge.

A log name is ``<id>.log`` (the server), ``<id>.engine.log`` (the engine's own
output) or ``<id>.previous.log`` (the run before).  Files are listed newest
first.  The window is 400 lines; follow keeps its end, and scrolling turns
follow off and prints how many rows back the view sits.  Legacy ``[hyper]``
lines carry no tag, so a line is classified by keyword at read time.

Every cache here is bounded and least-recently-used (V-SRV-14): the tail read
cache holds 32 files, the peak cache 64 file versions, and the context cache 64
run configs.  A hot file therefore stays cached while a stale one ages out.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from hyperlab import catalog

WINDOW_LINES = 400
FOLLOW_SECONDS = 0.2
PEAK_BYTES = 8 * 1024 * 1024
# One documented size per bounded cache.  Keys include the file's stat, so a
# version is evicted by use order, never by a growing file.
READ_CACHE_SIZE = 32
PEAK_CACHE_SIZE = 64
CONTEXT_CACHE_SIZE = 64
# Rows shown either side of a search hit when the view is filtered.
SEARCH_CONTEXT = 2

_PEAK_REQ = re.compile(
    r"^\s*req\s+[\d,]+\s+[\d,]+\s+[\d,]+ ms\s+([\d.,]+|-)\s+tok/s\s+([\d.,]+|-)\s+tok/s"
)
_PEAK_PAIR = re.compile(r"prefill ([\d.]+) tok/s decode ([\d.]+) tok/s")
_PEAK_READ = re.compile(
    r"^\s*read\s+[\d,]+\s+/\s+[\d,]+\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_PEAK_DECODE = re.compile(
    r"^\s*(?:think|answer|write)\s+[\d,]+\s+/\s+[\d,]+\s+[\d.]+ s\s+([\d.,]+|-)\s+tok/s"
)
_PEAK_CACHE: OrderedDict[
    tuple[str, int, float], tuple[float | None, float | None]
] = OrderedDict()
_CONTEXT_CACHE: OrderedDict[tuple[str, int, float], tuple[str, str]] = OrderedDict()


def _lru_get(cache: OrderedDict, key):
    """A cache hit moves its entry to the newest end; a miss is None."""
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _lru_put(cache: OrderedDict, key, value, size: int) -> None:
    """Store one entry and evict the least recently used past ``size``."""
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max(1, int(size)):
        cache.popitem(last=False)

LEVELS = ("all", "warn+err", "load+ready", "request")
LEVEL_LABELS = {
    "all": "all",
    "warn+err": "warn+err",
    "load+ready": "load+ready",
    "request": "request",
}

_ERROR_WORDS = (
    "error",
    "failed",
    "failure",
    "critical",
    "traceback",
    "rejected",
    "refused",
    "did not",
    "cannot",
    " err ",
)
_WARN_WORDS = ("warn", "warning", "stall", "slow", "timeout", "timed out")
_LOAD_WORDS = (" load ", " ready ", " chat ", " engine ", "load   ", "ready  ")
_REQUEST_WORDS = (" read ", " think ", " answer ", " done ", " req ")


@dataclass(frozen=True)
class LogFile:
    path: Path
    name: str
    log_id: str
    kind: str  # server | engine | previous
    size: int
    modified: float

    def size_text(self) -> str:
        size = float(self.size)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
            size /= 1024
        return f"{self.size} B"

    def stamp_text(self) -> str:
        try:
            return datetime.fromtimestamp(self.modified).strftime("%d %b %H:%M:%S")
        except (OSError, ValueError):
            return "--"


@dataclass(frozen=True)
class LogView:
    path: Path | None
    lines: tuple[str, ...]
    window: tuple[str, ...]
    level: str
    search: str
    matches: tuple[int, ...]
    match_index: int
    follow: bool
    rows_back: int
    file: LogFile | None
    total_lines: int = 0
    #: Why the file could not be read, or "" when it was read (even if empty).
    error: str = ""

    @property
    def match_count(self) -> int:
        return len(self.matches)

    @property
    def paused_text(self) -> str:
        if self.follow:
            return "end follows"
        return f"paused {self.rows_back} rows back; f resumes"

    def header(self) -> str:
        if self.file is not None:
            name = f"{self.file.name}   {self.file.size_text()}   {self.file.stamp_text()}"
        elif self.path is not None:
            name = self.path.name
        else:
            name = "no log file"
        level = f"level {self.level} (v)"
        search = ""
        if self.search:
            if not self.matches:
                search = f'   SEARCH "{self.search}" NO MATCH'
            else:
                line = self.matches[self.match_index] if self.match_index < len(self.matches) else self.matches[0]
                word = "match" if self.match_count == 1 else "matches"
                search = f'   SEARCH "{self.search}" ({self.match_count} {word}, line {line})'
        return f"{name}   {level}{search}"


def classify(line: str) -> set[str]:
    """The level buckets one line belongs to; keyword-based, tag-aware."""
    text = f" {line.strip().lower()} "
    buckets: set[str] = set()
    if any(word in text for word in _ERROR_WORDS) or any(
        word in text for word in _WARN_WORDS
    ):
        buckets.add("warn+err")
    if any(word in text for word in _LOAD_WORDS):
        buckets.add("load+ready")
    if any(word in text for word in _REQUEST_WORDS):
        buckets.add("request")
    return buckets


def matches_level(line: str, level: str) -> bool:
    if level == "all":
        return True
    return level in classify(line)


def _log_files(folders: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for folder in folders:
        try:
            items = list(folder.iterdir())
        except OSError:
            continue
        for item in items:
            if item.is_file() and item.name.endswith(".log") and item not in seen:
                seen.add(item)
                files.append(item)
    return files


def list_logs(logs_dir: Path, extra_dirs: tuple[Path, ...] = ()) -> list[LogFile]:
    folders = [Path(logs_dir), *(Path(folder) for folder in extra_dirs)]
    files = _log_files(folders)
    found: list[LogFile] = []
    for item in files:
        try:
            stat = item.stat()
        except OSError:
            continue
        name = item.name
        if name.endswith(".engine.log"):
            log_id, kind = name[: -len(".engine.log")], "engine"
        elif name.endswith(".previous.log"):
            log_id, kind = name[: -len(".previous.log")], "previous"
        else:
            log_id, kind = name[: -len(".log")], "server"
        found.append(LogFile(item, name, log_id, kind, stat.st_size, stat.st_mtime))
    return sorted(found, key=lambda entry: entry.modified, reverse=True)


def _peak_number(text: str) -> float | None:
    if not text or text == "-":
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def format_peak(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{round(value):,}"
    return f"{value:.1f}"


def _peak_text(path: Path) -> str:
    """The head and the tail of a file, never the whole of a big one."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        if size <= PEAK_BYTES * 2:
            data = handle.read()
        else:
            head = handle.read(PEAK_BYTES)
            handle.seek(size - PEAK_BYTES)
            data = head + b"\n" + handle.read(PEAK_BYTES)
    return data.decode("utf-8", errors="replace")


def log_peaks(path: Path | None) -> tuple[float | None, float | None]:
    """Best prefill and decode a file wrote, read from the same lines as legacy."""
    if path is None:
        return None, None
    try:
        stat = path.stat()
    except OSError:
        return None, None
    key = (str(path), stat.st_size, stat.st_mtime)
    cached = _lru_get(_PEAK_CACHE, key)
    if cached is not None:
        return cached
    prefill: float | None = None
    decode: float | None = None
    try:
        text = _peak_text(path)
    except OSError:
        return None, None
    for line in text.splitlines():
        p: float | None = None
        d: float | None = None
        match = _PEAK_REQ.match(line)
        if match:
            p, d = _peak_number(match.group(1)), _peak_number(match.group(2))
        else:
            match = _PEAK_PAIR.search(line)
            if match:
                p, d = _peak_number(match.group(1)), _peak_number(match.group(2))
            else:
                match = _PEAK_READ.match(line)
                if match:
                    p = _peak_number(match.group(1))
                else:
                    match = _PEAK_DECODE.match(line)
                    if match:
                        d = _peak_number(match.group(1))
        if p is not None and (prefill is None or p > prefill):
            prefill = p
        if d is not None and (decode is None or d > decode):
            decode = d
    _lru_put(_PEAK_CACHE, key, (prefill, decode), PEAK_CACHE_SIZE)
    return prefill, decode


def cached_peaks(path: Path | None) -> tuple[float | None, float | None] | None:
    """The peaks already read for this exact file, or None. Never reads bytes."""
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return _lru_get(_PEAK_CACHE, (str(path), stat.st_size, stat.st_mtime))


def _context_key(config: Path, stat, lab) -> tuple:  # noqa: ANN001 - os.stat_result
    """One cache key: the file, its stamp, and the lab the note was judged against.

    The list reads the context with no lab (only the number), then the viewer
    reads it again with the lab to judge a foreign root.  Without the lab in
    the key the second read reused the first, lab-less answer and the note
    never appeared.
    """
    roots = (
        str(getattr(lab, "dev_root", "") or ""),
        str(getattr(lab, "lab_home", "") or ""),
    )
    return (str(config), stat.st_size, stat.st_mtime_ns, *roots)


def run_context_text(logs_dir: Path, log_id: str, lab=None) -> str:
    """The context this run was given, from its run config, or ``-``.

    The run config sits beside the log folder as ``run/<id>.json`` and carries
    ``--max-context`` in its args.  A file with no config, or a config that
    cannot be read, is a dash, never an invented number.  ``lab`` is optional:
    when it is given, a config from another PC is also detected (V-OS-02).
    """
    if not log_id:
        return "-"
    config = Path(logs_dir).parent / "run" / f"{log_id}.json"
    try:
        stat = config.stat()
    except OSError:
        return "-"
    key = _context_key(config, stat, lab)
    cached = _lru_get(_CONTEXT_CACHE, key)
    if cached is not None:
        return cached[0]
    value = "-"
    note = ""
    try:
        payload = json.loads(config.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        payload = None
    if isinstance(payload, dict) and lab is not None:
        from hyperlab.services import runconfig

        note = runconfig.foreign_root_sentence(payload, lab)
    args = payload.get("args") if isinstance(payload, dict) else None
    if isinstance(args, list):
        for index, item in enumerate(args):
            if str(item) == "--max-context" and index + 1 < len(args):
                try:
                    value = f"{int(float(str(args[index + 1]))):,}"
                except (TypeError, ValueError):
                    value = "-"
                break
    _lru_put(_CONTEXT_CACHE, key, (value, note), CONTEXT_CACHE_SIZE)
    return value


def run_config_note(logs_dir: Path, log_id: str, lab=None) -> str:
    """One sentence when this run's config came from another PC, else ""."""
    run_context_text(logs_dir, log_id, lab=lab)
    config = Path(logs_dir).parent / "run" / f"{log_id}.json"
    try:
        stat = config.stat()
    except OSError:
        return ""
    cached = _lru_get(_CONTEXT_CACHE, _context_key(config, stat, lab))
    return cached[1] if cached is not None else ""


def _os_reason(exc: OSError) -> str:
    """The system's one-line reason for a failed read, never a traceback."""
    return str(getattr(exc, "strerror", "") or exc or "the file cannot be read")


class LogFollower:
    """The selected file plus follow, level, search and a 400-line window."""

    def __init__(
        self,
        logs_dir: Path,
        *,
        extra_dirs: tuple[Path, ...] = (),
        window: int = WINDOW_LINES,
        reader=catalog.tail_text,
    ) -> None:
        self.logs_dir = logs_dir
        # More folders to read, such as the run-log folder the server writes to
        # even when Settings' logs_dir points elsewhere.
        self.extra_dirs = tuple(Path(folder) for folder in extra_dirs)
        self.window = window
        self._reader = reader
        self.path: Path | None = None
        self.follow = True
        self.rows_back = 0
        self.level = "all"
        self.search = ""
        self._match_index = 0
        self._files: list[LogFile] = []
        self._auto = True
        # One entry per file: going back to an earlier file is a hit too.
        self._read_cache: OrderedDict[str, tuple[tuple, tuple[str, str]]] = (
            OrderedDict()
        )
        # The filtered window and its search matches, for one exact input.
        # ``load`` runs on every tick; re-splitting and re-scanning 400 lines
        # each time was the viewer's cost.  The key names everything that can
        # change the answer, so a hit is always the same view.
        self._view_cache: tuple[tuple, tuple[tuple[str, ...], tuple[int, ...]]] | None = None
        self._files_mtime: int | None = None

    # --- files ---------------------------------------------------------
    def files(self, refresh: bool = True) -> list[LogFile]:
        """The log files, listed again only when the folder changed.

        The page asks several times a tick.  A new or removed log moves the
        folder's mtime; a log that grows does not, and its content is read by
        path anyway, so re-listing for it would only refresh a size label.
        """
        if refresh or not self._files:
            try:
                mtime: int | None = self.logs_dir.stat().st_mtime_ns
            except OSError:
                mtime = None
            for folder in self.extra_dirs:
                try:
                    mtime = (mtime or 0) ^ folder.stat().st_mtime_ns
                except OSError:
                    continue
            if not self._files or mtime != self._files_mtime:
                self._files = list_logs(self.logs_dir, extra_dirs=self.extra_dirs)
                self._files_mtime = mtime
        return self._files

    def current_file(self) -> LogFile | None:
        if self.path is None:
            return None
        for entry in self.files(refresh=False):
            if entry.path == self.path:
                return entry
        return None

    def current_index(self) -> int:
        """The position of the selected file, or 0 when none is selected."""
        if self.path is None:
            return 0
        for index, entry in enumerate(self.files(refresh=False)):
            if entry.path == self.path:
                return index
        return 0

    def select(self, name: str | Path | None = None, *, auto_newest: bool = False) -> None:
        self._auto = auto_newest or name is None
        if name is None:
            entries = self.files()
            self.path = entries[0].path if entries else None
        else:
            self.path = Path(name) if Path(name).is_absolute() else self.logs_dir / str(name)
        self.follow = True
        self.rows_back = 0
        # A search and a level belong to the file they were typed on; opening
        # another one starts clean instead of showing "(0)" or "0 of 0 lines".
        self._clear_filters()

    def _clear_filters(self) -> None:
        self.search = ""
        self.level = "all"
        self._match_index = 0

    def step(self, delta: int) -> None:
        entries = self.files()
        if not entries:
            self.path = None
            return
        names = [entry.path for entry in entries]
        if self.path in names:
            index = names.index(self.path) + delta
        else:
            index = 0
        index = max(0, min(len(names) - 1, index))
        self.select(names[index])
        self._auto = False

    def index(self) -> int:
        entries = self.files(refresh=False)
        if self.path is None and entries:
            # The list asks for the cursor before anything was opened: the
            # newest file is what follow would show, so it is the selection.
            self.path = entries[0].path
            return 0
        for position, entry in enumerate(entries):
            if entry.path == self.path:
                return position
        return -1

    def select_at(self, position: int) -> None:
        entries = self.files()
        if not entries:
            self.path = None
            return
        position = max(0, min(len(entries) - 1, position))
        self.select(entries[position].path)
        self._auto = False

    # --- controls ------------------------------------------------------
    def set_follow(self, on: bool) -> None:
        self.follow = bool(on)
        if self.follow:
            self.rows_back = 0

    def toggle_follow(self) -> bool:
        self.set_follow(not self.follow)
        return self.follow

    def scroll(self, delta: int) -> None:
        """Positive rows_back means older lines; scrolling stops follow."""
        if delta == 0:
            return
        self.follow = False
        self.rows_back = max(0, min(self.window, self.rows_back + delta))

    def scroll_to_top(self) -> None:
        """Put the view on the first line of the window, follow off."""
        self.follow = False
        self.rows_back = max(0, len(self.load().lines) - 1)

    def scroll_to_end(self) -> None:
        self.set_follow(True)
        self.rows_back = 0

    def cycle_level(self) -> str:
        index = LEVELS.index(self.level) if self.level in LEVELS else 0
        self.level = LEVELS[(index + 1) % len(LEVELS)]
        self._match_index = 0
        return self.level

    def set_level(self, level: str) -> str:
        self.level = level if level in LEVELS else "all"
        self._match_index = 0
        return self.level

    def set_search(self, text: str) -> None:
        self.search = text.strip()
        self._match_index = 0
        if self.search:
            self._jump_to_match()

    def next_match(self, delta: int = 1) -> int:
        view = self.load()
        if not view.matches:
            return -1
        self._match_index = (self._match_index + delta) % len(view.matches)
        self._jump_to_match()
        return view.matches[self._match_index]

    def _search_rows(
        self,
        lines: tuple[str, ...],
        matches: tuple[int, ...],
        index: int = 0,
    ) -> tuple[list[int], tuple[str, ...]]:
        """The rows the filtered view shows: the current hit plus its context."""
        if not self.search:
            return list(range(len(lines))), lines
        if not matches:
            return [], ()
        line = matches[index % len(matches)]
        start = max(0, line - 1 - SEARCH_CONTEXT)
        stop = min(len(lines), line + SEARCH_CONTEXT)
        indices = list(range(start, stop))
        return indices, tuple(lines[position] for position in indices)

    def _jump_to_match(self) -> None:
        """Put the current hit in view; a search never follows the end."""
        view = self.load()
        if not view.matches:
            self.follow = False
            self.rows_back = 0
            return
        indices, visible = self._search_rows(
            view.lines, view.matches, self._match_index
        )
        target = view.matches[self._match_index % len(view.matches)]
        try:
            position = indices.index(target - 1)
        except ValueError:
            position = 0
        self.follow = False
        self.rows_back = max(0, len(visible) - (position + 1 + SEARCH_CONTEXT))

    # --- read ----------------------------------------------------------
    def _read(self, path: Path) -> tuple[str, str]:
        """The tail text and its error, read from disk only when the file changed.

        The page calls this several times a tick; an unchanged file is one
        stat, not another read of the whole window.
        """
        try:
            stat = path.stat()
            key: tuple | None = (stat.st_size, stat.st_mtime_ns, self.window)
        except OSError:
            key = None
        name = str(path)
        if key is not None:
            cached = _lru_get(self._read_cache, name)
            if cached is not None and cached[0] == key:
                return cached[1]
        result = self._read_uncached(path)
        if key is not None:
            _lru_put(self._read_cache, name, (key, result), READ_CACHE_SIZE)
        return result

    def _read_uncached(self, path: Path) -> tuple[str, str]:
        """The tail text and the read error, as a word, or ("", "").

        ``catalog.tail_text`` reports an unreadable file as an empty one, so
        an empty result is checked against the file itself: an empty file
        opens, a locked or unreadable one says why.
        """
        try:
            text = self._reader(path, max_lines=self.window)
        except OSError as exc:
            return "", _os_reason(exc)
        if text:
            return text, ""
        try:
            with path.open("rb"):
                pass
        except OSError as exc:
            return "", _os_reason(exc)
        return text, ""

    def _filter(
        self, window: tuple[str, ...], key: tuple
    ) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """The window at the level, and the search matches, for one input.

        Cached on ``key`` because the follow tick calls ``load`` five times a
        second and the file rarely changes between two ticks; an unchanged
        input returns the previous tuples with no split and no scan.
        """
        if self._view_cache is not None and self._view_cache[0] == key:
            return self._view_cache[1]
        lines = tuple(line for line in window if matches_level(line, self.level))
        needle = self.search.lower()
        matches = tuple(
            index + 1
            for index, line in enumerate(lines)
            if needle and needle in line.lower()
        )
        result = (lines, matches)
        self._view_cache = (key, result)
        return result

    def load(self) -> LogView:
        entries = self.files()
        if self._auto:
            newest = entries[0].path if entries else None
            if newest != self.path:
                self.path = newest
                self.rows_back = 0
                # A new run is a new file: its log is not the old one's filter.
                self._clear_filters()
        elif self.path is None and entries:
            self.path = entries[0].path
        text, error = self._read(self.path) if self.path else ("", "")
        window = tuple(text.splitlines()[-self.window:])
        key = (str(self.path), text, self.level, self.search, self.window)
        lines, matches = self._filter(window, key)
        if matches:
            self._match_index %= len(matches)
        else:
            self._match_index = 0
        _indices, visible = self._search_rows(lines, matches, self._match_index)
        if self.rows_back and visible:
            end = max(0, len(visible) - self.rows_back)
            shown = visible[:end] if end else visible[:1]
        else:
            shown = visible
        return LogView(
            path=self.path,
            lines=lines,
            window=shown,
            level=self.level,
            search=self.search,
            matches=matches,
            match_index=self._match_index,
            follow=self.follow,
            rows_back=self.rows_back,
            file=self.current_file(),
            total_lines=len(window),
            error=error,
        )


__all__ = [
    "CONTEXT_CACHE_SIZE",
    "FOLLOW_SECONDS",
    "LEVELS",
    "LEVEL_LABELS",
    "PEAK_BYTES",
    "PEAK_CACHE_SIZE",
    "READ_CACHE_SIZE",
    "SEARCH_CONTEXT",
    "WINDOW_LINES",
    "LogFile",
    "LogFollower",
    "LogView",
    "classify",
    "cached_peaks",
    "format_peak",
    "list_logs",
    "log_peaks",
    "matches_level",
    "run_config_note",
    "run_context_text",
]
