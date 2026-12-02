"""Console window niceties (X09): title, one centring pass, and a clean exit.

Textual owns the alternate screen, the cursor and the colours while it runs, so
nothing here fights it.  The only job of this module is the things Textual does
not do: put the product name in the window title, try once to centre and size a
Windows console window, and, on the way out, ask for a visible cursor and the
default colours again.

Every call is best effort.  A host that refuses a console call (a redirect, a
terminal multiplexer, a locked-down Windows console, a test) changes nothing and
no exception escapes.  The real console object is built lazily; a test injects
its own through :func:`install_console`.
"""

from __future__ import annotations

import sys
from typing import Protocol

from . import platform

_ESC = "\x1b"


class ConsoleLike(Protocol):
    """The three calls this module makes.  A test passes its own object."""

    def set_title(self, title: str) -> None: ...

    def centre(self) -> None: ...

    def restore(self) -> None: ...


class NullConsole:
    """A console that does nothing; used when there is no terminal."""

    def set_title(self, title: str) -> None:  # noqa: ARG002 - the shape matters
        return

    def centre(self) -> None:
        return

    def restore(self) -> None:
        return


class Console:
    """The real console: a title, a Windows centring pass, and a reset."""

    def __init__(self, out=None, *, windows: bool | None = None) -> None:
        self._out = out if out is not None else sys.stdout
        self._windows = platform.is_windows() if windows is None else bool(windows)

    # --- writing -------------------------------------------------------
    def _write(self, text: str) -> None:
        try:
            self._out.write(text)
            self._out.flush()
        except Exception:  # noqa: BLE001 - a closed stream is not fatal
            pass

    # --- title ---------------------------------------------------------
    def set_title(self, title: str) -> None:
        text = " ".join(str(title or "").split())
        if not text:
            return
        self._write(f"{_ESC}]0;{text}\x07")

    # --- centring ------------------------------------------------------
    def centre(self) -> None:
        if not self._windows:
            return
        try:
            self._centre_windows()
        except Exception:  # noqa: BLE001 - a refused window call changes nothing
            pass

    def _centre_windows(self) -> None:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = kernel32.GetConsoleWindow()
        if not hwnd:
            return

        resized = self._ensure_size(kernel32, ctypes, wintypes)
        if not resized:
            # One fallback only: a maximised window is usable even when the
            # console refuses an exact buffer and window size.
            try:
                user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE, once
            except Exception:  # noqa: BLE001 - the host may refuse this too
                pass
        self._place_window(user32, ctypes, wintypes, hwnd)

    def _ensure_size(self, kernel32, ctypes, wintypes) -> bool:  # noqa: ANN001 - ctypes shapes
        """Grow a console below 120x36, in the order buffer then window.

        Returns False when the console refused the size, so the caller can
        fall back once.  Every call is best effort and never raises.
        """

        class COORD(ctypes.Structure):
            _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]

        class SMALL_RECT(ctypes.Structure):
            _fields_ = [
                ("Left", wintypes.SHORT),
                ("Top", wintypes.SHORT),
                ("Right", wintypes.SHORT),
                ("Bottom", wintypes.SHORT),
            ]

        class CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):
            _fields_ = [
                ("dwSize", COORD),
                ("dwCursorPosition", COORD),
                ("wAttributes", wintypes.WORD),
                ("srWindow", SMALL_RECT),
                ("dwMaximumWindowSize", COORD),
            ]

        def window_info(out):
            info = CONSOLE_SCREEN_BUFFER_INFO()
            if not kernel32.GetConsoleScreenBufferInfo(out, ctypes.byref(info)):
                return None
            return info

        out = kernel32.GetStdHandle(-11)
        info = window_info(out)
        if info is None:
            return False
        win_w = int(info.srWindow.Right - info.srWindow.Left + 1)
        win_h = int(info.srWindow.Bottom - info.srWindow.Top + 1)
        if win_w >= 120 and win_h >= 36:
            return True
        largest = kernel32.GetLargestConsoleWindowSize(out)
        if not largest:
            return False
        target_w = win_w if win_w >= 120 else min(120, int(largest.X))
        target_h = win_h if win_h >= 36 else min(36, int(largest.Y))
        if target_w < 1 or target_h < 1:
            return False

        buf_w = max(int(info.dwSize.X), target_w)
        buf_h = max(int(info.dwSize.Y), target_h)
        if (buf_w, buf_h) != (int(info.dwSize.X), int(info.dwSize.Y)):
            if not kernel32.SetConsoleScreenBufferSize(out, COORD(buf_w, buf_h)):
                return False
        left = max(0, int(info.srWindow.Left))
        top = max(0, int(info.srWindow.Top))
        rect = SMALL_RECT(
            left,
            top,
            min(left + target_w - 1, buf_w - 1),
            min(top + target_h - 1, buf_h - 1),
        )
        if not kernel32.SetConsoleWindowInfo(out, True, ctypes.byref(rect)):
            return False

        # Read the window back once: Windows Terminal can accept the call and
        # still keep its own size, and that is a refusal for our purpose.
        after = window_info(out)
        if after is None:
            return False
        now_w = int(after.srWindow.Right - after.srWindow.Left + 1)
        now_h = int(after.srWindow.Bottom - after.srWindow.Top + 1)
        return now_w >= target_w and now_h >= target_h

    def _place_window(self, user32, ctypes, wintypes, hwnd) -> None:  # noqa: ANN001 - ctypes shapes
        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", wintypes.LONG),
                ("top", wintypes.LONG),
                ("right", wintypes.LONG),
                ("bottom", wintypes.LONG),
            ]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", RECT),
                ("rcWork", RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        rect = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width < 1 or height < 1:
            return
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        monitor = user32.MonitorFromWindow(hwnd, 2)  # nearest
        work = None
        if monitor and user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            work = info.rcWork
        if work is None:
            screen_w = user32.GetSystemMetrics(0)
            screen_h = user32.GetSystemMetrics(1)
            if screen_w < 1 or screen_h < 1:
                return
            x = max(0, (screen_w - width) // 2)
            y = max(0, (screen_h - height) // 2)
        else:
            work_w = int(work.right - work.left)
            work_h = int(work.bottom - work.top)
            x = int(work.left) + max(0, (work_w - width) // 2)
            y = int(work.top) + max(0, (work_h - height) // 2)
        user32.SetWindowPos(hwnd, None, x, y, 0, 0, 0x0015)  # no size, no z-order

    # --- leaving -------------------------------------------------------
    def restore(self) -> None:
        """A visible cursor and the default colours; never the alternate screen."""
        self._write(f"{_ESC}[?25h{_ESC}[0m")


_CONSOLE: ConsoleLike | None = None


def install_console(console: ConsoleLike | None) -> None:
    global _CONSOLE
    _CONSOLE = console


def get_console() -> ConsoleLike:
    global _CONSOLE
    if _CONSOLE is None:
        _CONSOLE = Console()
    return _CONSOLE


def prepare(title: str, *, console: ConsoleLike | None = None) -> bool:
    """Put the title on and centre once.  False when the console refused."""
    target = console or get_console()
    ok = True
    try:
        target.set_title(title)
    except Exception:  # noqa: BLE001 - this is the whole point of best effort
        ok = False
    try:
        target.centre()
    except Exception:  # noqa: BLE001 - a refused window call changes nothing
        ok = False
    return ok


def restore(*, console: ConsoleLike | None = None) -> bool:
    target = console or get_console()
    try:
        target.restore()
        return True
    except Exception:  # noqa: BLE001 - the terminal is going away anyway
        return False


__all__ = [
    "Console",
    "ConsoleLike",
    "NullConsole",
    "get_console",
    "install_console",
    "prepare",
    "restore",
]
