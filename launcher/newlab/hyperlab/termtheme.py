"""Read the terminal's own background once, at boot.

The lab is transparent: it paints the terminal's default colour, so an editor
theme shows through.  That only reads well while the terminal is dark.  On a
white or pale-grey host the light text ramp would vanish, so before the first
frame the app asks the terminal what its background is and picks the light
ramp when the answer is bright.

Three sources, strongest first:

* ``HYPERLAB_TERMINAL=light`` or ``dark`` forces the choice (a person who
  knows their host can settle it without a query).
* ``COLORFGBG`` carries the palette index on terminals that export it.
* An OSC 11 query: ask for the default background, read the reply with a short
  timeout.  Windows uses the console input mode and ``msvcrt``; Linux and the
  other POSIX systems use a raw tty and ``select``.

Every step is best effort.  A terminal that does not answer, a redirected
stream and a locked-down console all fall back to the dark ramp, which is the
shipped default, and no exception escapes.
"""

from __future__ import annotations

import os
import re
import sys
import time

#: 0.25 s is long enough for a local editor terminal and short enough that a
#: silent host costs a quarter second once, before the first frame.
QUERY_TIMEOUT = 0.25

#: A background brighter than this (0..1, on linear sRGB) is a light host.
#: At about 0.2 the two ramps cross over: a darker field keeps the light text
#: ramp, a lighter one (including mid grey) takes the dark text ramp.
LIGHT_THRESHOLD = 0.2

_REPLY = re.compile(
    r"rgb:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})"
)


def parse_reply(text: str) -> tuple[int, int, int] | None:
    """The RGB triple in one OSC 11 reply, or None when there is none."""
    match = _REPLY.search(str(text or ""))
    if match is None:
        return None
    out: list[int] = []
    for group in match.groups():
        value = int(group, 16)
        top = 16 ** len(group) - 1
        out.append(round(value * 255 / top) if top else 0)
    return (out[0], out[1], out[2])


def parse_colorfgbg(value: str) -> bool | None:
    """Light or dark from ``COLORFGBG`` (``fg;bg``); None when it cannot say."""
    parts = [part for part in str(value or "").split(";") if part.strip()]
    if not parts:
        return None
    try:
        background = int(parts[-1].strip())
    except ValueError:
        return None
    if 0 <= background <= 6 or background == 8:
        return False
    if 7 <= background <= 15:
        return True
    return None


def luminance(rgb: tuple[int, int, int]) -> float:
    """Relative luminance of one sRGB triple, 0 (black) to 1 (white)."""

    def linear(channel: int) -> float:
        value = max(0, min(255, int(channel))) / 255
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * linear(rgb[0])
        + 0.7152 * linear(rgb[1])
        + 0.0722 * linear(rgb[2])
    )


def _query_windows(timeout: float) -> str:
    """Ask a Windows console over its VT input mode; empty when it refuses."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
    mode = wintypes.DWORD()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return ""
    original = int(mode.value)
    # ENABLE_VIRTUAL_TERMINAL_INPUT (0x0200) delivers the reply as characters;
    # line input and echo (0x0002, 0x0004) would swallow it.
    wanted = (original & ~0x0002 & ~0x0004) | 0x0200
    if not kernel32.SetConsoleMode(handle, wanted):
        return ""
    try:
        sys.stdout.write("\x1b]11;?\x1b\\")
        sys.stdout.flush()
        reply = ""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                reply += msvcrt.getwch()
                if "\x07" in reply or "\x1b\\" in reply:
                    break
            else:
                time.sleep(0.005)
        return reply
    finally:
        kernel32.SetConsoleMode(handle, original)


def _query_posix(timeout: float) -> str:
    """Ask a POSIX tty for its background; empty when it refuses."""
    import select
    import termios
    import tty

    try:
        fd = sys.stdin.fileno()
    except Exception:  # noqa: BLE001 - no stream, no query
        return ""
    try:
        if not os.isatty(fd):
            return ""
    except Exception:  # noqa: BLE001 - an odd stream is not a tty
        return ""
    try:
        original = termios.tcgetattr(fd)
    except Exception:  # noqa: BLE001 - a host without termios
        return ""
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\x1b]11;?\x1b\\")
        sys.stdout.flush()
        reply = b""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                break
            reply += os.read(fd, 256)
            if b"\x07" in reply or b"\x1b\\" in reply:
                break
        return reply.decode("latin-1", "ignore")
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, original)
        except Exception:  # noqa: BLE001 - a dying tty needs no restore
            pass


def query_background(timeout: float = QUERY_TIMEOUT) -> str:
    """The terminal's raw reply to OSC 11, or an empty string."""
    if os.name == "nt":
        return _query_windows(timeout)
    return _query_posix(timeout)


def light_mode(
    env: dict[str, str] | None = None,
    *,
    timeout: float = QUERY_TIMEOUT,
    query=None,
) -> bool:
    """True when the terminal's background is light (white or pale grey).

    ``env``, ``timeout`` and ``query`` are injectable so a test never touches
    a real terminal.  ``query`` returns the raw reply.
    """
    values = os.environ if env is None else env
    forced = str(values.get("HYPERLAB_TERMINAL", "")).strip().lower()
    if forced in ("light", "l", "white"):
        return True
    if forced in ("dark", "d", "black"):
        return False
    from_fgbg = parse_colorfgbg(values.get("COLORFGBG", ""))
    if from_fgbg is not None:
        return from_fgbg
    reader = query if query is not None else query_background
    try:
        rgb = parse_reply(reader(timeout))
    except Exception:  # noqa: BLE001 - a probe never blocks the lab
        return False
    if rgb is None:
        return False
    return luminance(rgb) > LIGHT_THRESHOLD


__all__ = [
    "LIGHT_THRESHOLD",
    "QUERY_TIMEOUT",
    "light_mode",
    "luminance",
    "parse_colorfgbg",
    "parse_reply",
    "query_background",
]
