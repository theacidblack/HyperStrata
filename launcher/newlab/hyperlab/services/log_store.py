"""Bounded log files for long-running lab servers.

A server may stay up for months and eight runs may write at once.  An
unbounded stdout redirect would eventually fill the disk, so live output goes
through :class:`BoundedLogWriter` and the folder is pruned to a byte budget.

The writer owns the file it rotates.  It never deletes a file another process
is writing; it only rotates its own stream.  Rotation is rename-first and
copy-truncate second, because Windows refuses a rename while a reader holds
the file open.
"""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

#: One live log file.  Two chunks (current + one previous) stay per stream.
LOG_FILE_MAX_BYTES = 32 * 1024 * 1024
#: The whole logs folder.  Keeps months of eight-run use inside half a GiB.
LOG_TOTAL_MAX_BYTES = 512 * 1024 * 1024
#: A hard count bound even when the files are small.
LOG_KEEP_FILES = 48
#: A file touched this recently is never pruned: it is probably live.
LOG_MIN_AGE_S = 600.0


def _env_mb(name: str, default_mb: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default_mb * 1024 * 1024
    try:
        value = int(float(raw))
    except ValueError:
        return default_mb * 1024 * 1024
    return max(1, value) * 1024 * 1024


class BoundedLogWriter:
    """Append bytes to one log, rotating it before it passes ``max_bytes``."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int | None = None,
        backups: int = 1,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(1, int(max_bytes or _env_mb("HYPERLAB_LOG_FILE_MB", 32)))
        self.backups = max(0, int(backups))
        self._lock = threading.Lock()
        self._handle = None
        self._size = 0
        self._open(truncate=False)

    def _open(self, *, truncate: bool) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if truncate else "ab"
        self._handle = self.path.open(mode, buffering=0)
        try:
            self._size = self.path.stat().st_size
        except OSError:
            self._size = 0

    def write(self, data: bytes) -> None:
        if not data:
            return
        if len(data) > self.max_bytes:
            data = data[-self.max_bytes :]
        with self._lock:
            if self._handle is None:
                try:
                    self._open(truncate=False)
                except OSError:
                    return
            if self._size + len(data) > self.max_bytes:
                self._rotate()
            if self._handle is None:
                return
            try:
                self._handle.write(data)
                self._size += len(data)
            except OSError:
                # A transient Windows sharing error must not kill the pump.
                pass

    def _rotate(self) -> None:
        try:
            if self._handle is not None:
                self._handle.close()
        except OSError:
            pass
        self._handle = None

        if self.backups <= 0:
            try:
                self._open(truncate=True)
            except OSError:
                self._handle = None
            return

        rotated = self.path.with_name(self.path.name + ".1")
        try:
            os.replace(self.path, rotated)
        except OSError:
            # copy-truncate: safe while a reader has the old file open
            try:
                shutil.copyfile(self.path, rotated)
            except OSError:
                pass
        try:
            self._open(truncate=True)
        except OSError:
            self._handle = None

    def flush(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.flush()
                except OSError:
                    pass

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.close()
                except OSError:
                    pass
                self._handle = None


def _log_files(folder: Path) -> list[Path]:
    try:
        items = list(folder.iterdir())
    except OSError:
        return []
    files: list[Path] = []
    for item in items:
        if not item.is_file():
            continue
        name = item.name
        if name.endswith(".log") or ".log." in name:
            files.append(item)
    return files


def prune_log_folder(
    folder: str | Path,
    *,
    current: tuple[str | Path | None, ...] = (),
    keep_files: int | None = None,
    max_total_bytes: int | None = None,
    min_age_s: float = LOG_MIN_AGE_S,
    now: float | None = None,
) -> list[Path]:
    """Delete old logs until the folder fits its byte and count budgets.

    ``current`` names files that must survive this pass.  Files modified within
    ``min_age_s`` are also kept, which protects an active engine log whose path
    the caller does not know.  The caller runs this at a start boundary; the
    live server log is separately bounded by :class:`BoundedLogWriter`.
    """

    folder = Path(folder)
    keep = LOG_KEEP_FILES if keep_files is None else max(1, int(keep_files))
    budget = (
        _env_mb("HYPERLAB_LOG_TOTAL_MB", 512)
        if max_total_bytes is None
        else max(0, int(max_total_bytes))
    )
    at = float(now) if now is not None else _now()
    protected = {
        _resolved(Path(path))
        for path in current
        if path is not None
    }

    rows: list[tuple[float, int, Path]] = []
    for path in _log_files(folder):
        key = _resolved(path)
        if key in protected:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append((stat.st_mtime, stat.st_size, path))
    rows.sort(key=lambda row: row[0], reverse=True)

    keep_rows: list[tuple[float, int, Path]] = []
    removed: list[Path] = []
    total = sum(size for _mtime, size, _path in rows)
    for mtime, size, path in rows:
        too_many = len(keep_rows) >= keep
        too_big = total > budget
        too_old = at - mtime >= min_age_s
        if (too_many or too_big) and too_old:
            try:
                path.unlink()
            except OSError:
                keep_rows.append((mtime, size, path))
                continue
            removed.append(path)
            total -= size
            continue
        keep_rows.append((mtime, size, path))
    return removed


def _resolved(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def _now() -> float:
    import time

    return time.time()


__all__ = [
    "BoundedLogWriter",
    "LOG_FILE_MAX_BYTES",
    "LOG_KEEP_FILES",
    "LOG_MIN_AGE_S",
    "LOG_TOTAL_MAX_BYTES",
    "prune_log_folder",
]
